"""Fixed-budget ego score refinement with an exact disabled baseline path."""

from __future__ import annotations

import math
import time

import torch

from score_function.utils.normalizer import (
    _validate_trajectory,
    denormalize_ego_future,
    ego_statistics,
    heading_norm_deviation,
    project_heading,
)
from score_function.utils.progress_projection import validate_min_progress_ratio
from score_function.utils.speed_gate import (
    should_gate_speed,
    validate_speed_gate,
    validate_speed_gate_mode,
)
from score_function.utils.temporal_weights import (
    temporal_weight_values,
    validate_temporal_ramp,
)


def compute_planned_speed_mps(
    initial_norm: torch.Tensor,
    normalizer,
    speed_horizon_steps: int = 10,
    step_dt: float = 0.1,
) -> torch.Tensor:
    """Compute average planned path speed (m/s) from origin over first H steps [B]."""
    _, horizon, dt = validate_speed_gate(
        0.0,
        speed_horizon_steps,
        future_len=int(initial_norm.shape[1]),
        step_dt=step_dt,
    )
    physical_xy = denormalize_ego_future(initial_norm, normalizer)[:, :horizon, :2]
    origin = torch.zeros(
        (physical_xy.shape[0], 1, 2),
        device=physical_xy.device,
        dtype=physical_xy.dtype,
    )
    seq = torch.cat([origin, physical_xy], dim=1)
    seg_lengths = torch.linalg.vector_norm(seq[:, 1:] - seq[:, :-1], dim=-1)
    return seg_lengths.sum(dim=1) / (float(horizon) * dt)


def compute_planned_segment_speeds_mps(
    initial_norm: torch.Tensor,
    normalizer,
    speed_horizon_steps: int = 10,
    step_dt: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute average planned speeds (m/s) over [0, H) and [H, 2H) steps, each [B]."""
    future_len = int(initial_norm.shape[1])
    _, horizon, dt = validate_speed_gate(
        0.0,
        speed_horizon_steps,
        future_len=future_len,
        step_dt=step_dt,
    )
    validate_speed_gate_mode("launch_only", speed_horizon_steps=horizon, future_len=future_len)
    physical_xy = denormalize_ego_future(initial_norm, normalizer)[:, : 2 * horizon, :2]
    origin = torch.zeros(
        (physical_xy.shape[0], 1, 2),
        device=physical_xy.device,
        dtype=physical_xy.dtype,
    )
    seq = torch.cat([origin, physical_xy], dim=1)
    seg_lengths = torch.linalg.vector_norm(seq[:, 1:] - seq[:, :-1], dim=-1)
    denom = float(horizon) * dt
    near_speed = seg_lengths[:, :horizon].sum(dim=1) / denom
    next_speed = seg_lengths[:, horizon : 2 * horizon].sum(dim=1) / denom
    return near_speed, next_speed


def project_progress(
    trajectory_norm: torch.Tensor,
    initial_norm: torch.Tensor,
    normalizer,
    min_progress_ratio: float,
) -> tuple[torch.Tensor, bool]:
    """Exact Euclidean projection onto C_alpha(z_0) = {z: sum_t t*x_t >= alpha*sum_t t*x_{t,0}}.

    Only active when min_progress_ratio > 0 and sum_t t*x_{t,0} > 0.
    Modifies only normalized channel 0 (x); y and (cos, sin) stay bitwise unchanged.
    """
    alpha = validate_min_progress_ratio(min_progress_ratio)
    if alpha == 0.0:
        return trajectory_norm, False
    if trajectory_norm.shape != initial_norm.shape:
        raise ValueError("trajectory_norm and initial_norm must have identical shapes")
    mean, std = ego_statistics(trajectory_norm, normalizer)
    mu_x = mean[..., 0]  # [1, 1]
    d_x = std[..., 0]  # [1, 1]
    horizon = int(trajectory_norm.shape[1])
    t_weights = torch.arange(
        1, horizon + 1, device=trajectory_norm.device, dtype=trajectory_norm.dtype
    ).view(1, horizon)
    denom = float(horizon * (horizon + 1) * (2 * horizon + 1) // 6)
    x_init = initial_norm[..., 0] * d_x + mu_x
    x_curr = trajectory_norm[..., 0] * d_x + mu_x
    p_init = (x_init * t_weights).sum(dim=1, keepdim=True)
    p_curr = (x_curr * t_weights).sum(dim=1, keepdim=True)
    deficit = torch.where(
        p_init > 0.0,
        (alpha * p_init - p_curr).clamp_min(0.0),
        torch.zeros_like(p_curr),
    )
    applied = bool((deficit > 0.0).any().item())
    if not applied:
        return trajectory_norm, False
    result = trajectory_norm.clone()
    result[..., 0] = result[..., 0] + (deficit / (d_x * denom)) * t_weights
    if not torch.isfinite(result).all():
        raise ValueError("Progress projection produced nonfinite values")
    return result, True


def build_temporal_weights(
    future_len: int,
    ramp_steps: int = 0,
    ramp_mode: str = "linear",
    *,
    device=None,
    dtype=None,
) -> torch.Tensor | None:
    """Build [1, future_len, 1] temporal update weights, or None when ramp is disabled."""
    values = temporal_weight_values(future_len, ramp_steps, ramp_mode)
    if values is None:
        return None
    return torch.tensor(values, device=device, dtype=dtype).view(1, future_len, 1)


def _synchronize(tensor: torch.Tensor) -> None:
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


def _norm(trajectory: torch.Tensor) -> list[float]:
    return torch.linalg.vector_norm(trajectory.flatten(1), dim=1).cpu().tolist()


@torch.no_grad()
def refine_ego(
    score_branch,
    initial_norm: torch.Tensor,
    scene: torch.Tensor,
    route: torch.Tensor,
    normalizer,
    sigma: float,
    gamma: float,
    steps: int,
    heading_projection: bool = True,
    record_trace: bool = True,
    neighbor_future: torch.Tensor | None = None,
    neighbor_valid: torch.Tensor | None = None,
    near_horizon_ramp_steps: int = 0,
    near_horizon_ramp_mode: str = "linear",
    min_progress_ratio: float = 0.0,
    min_speed_mps: float = 0.0,
    speed_horizon_steps: int = 10,
    speed_gate_mode: str = "all",
) -> tuple[torch.Tensor, dict]:
    """Apply exactly K updates x += gamma*sigma^2*s(x,C,R), without adding noise.

    The branch must already be in evaluation mode.  The returned trace is JSON
    serializable; full per-step trajectories/scores are optional.  CUDA timing
    explicitly synchronizes.  No stopping/peak/density claim is inferred from K.
    """
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    _validate_trajectory(initial_norm, "initial_norm")
    validate_temporal_ramp(
        near_horizon_ramp_steps,
        near_horizon_ramp_mode,
        future_len=int(initial_norm.shape[1]),
    )
    min_progress_ratio = validate_min_progress_ratio(min_progress_ratio)
    min_speed_mps, speed_horizon_steps, _ = validate_speed_gate(
        min_speed_mps,
        speed_horizon_steps,
        future_len=int(initial_norm.shape[1]),
    )
    speed_gate_mode = validate_speed_gate_mode(
        speed_gate_mode,
        speed_horizon_steps=speed_horizon_steps,
        future_len=int(initial_norm.shape[1]),
    )
    disabled = gamma == 0 or steps == 0
    trace = {
        "sigma": float(sigma),
        "parameterization": getattr(score_branch, "parameterization", "score"),
        "gamma": float(gamma),
        "requested_steps": steps,
        "completed_steps": 0,
        "disabled": disabled,
        "heading_projection": bool(heading_projection),
        "near_horizon_ramp_steps": int(near_horizon_ramp_steps),
        "near_horizon_ramp_mode": str(near_horizon_ramp_mode),
        "min_progress_ratio": float(min_progress_ratio),
        "progress_projection_applied_steps": 0,
        "min_speed_mps": float(min_speed_mps),
        "speed_horizon_steps": int(speed_horizon_steps),
        "speed_gate_mode": str(speed_gate_mode),
        "initial_planned_speed_mps": None,
        "initial_next_speed_mps": None,
        "speed_gated": False,
        "speed_gated_mask": [False] * initial_norm.shape[0],
        # Counts applied updates. A mixed batch still shares each score forward.
        "completed_steps_per_sample": [0] * initial_norm.shape[0],
        "trajectories": [initial_norm.cpu().tolist()] if record_trace else [],
        "scores": [],
        "score_norm": [],
        "displacement_norm": [],
        "step_displacement_norm": [],
        "heading_norm_deviation_pre_projection": [],
        "heading_norm_max_deviation_pre_projection": [],
        "step_seconds": [],
        "total_seconds": 0.0,
        "coordinates": "normalized_ego_future",
        "timing_scope": "synchronized score and update, excluding trace serialization",
    }
    if disabled:
        # In particular, do not round-trip normalization or project headings.
        return initial_norm, trace
    active_mask = None
    if min_speed_mps > 0.0:
        if speed_gate_mode == "launch_only":
            near_speed, next_speed = compute_planned_segment_speeds_mps(
                initial_norm, normalizer, speed_horizon_steps=speed_horizon_steps
            )
            near_values = near_speed.tolist()
            next_values = next_speed.tolist()
            trace["initial_planned_speed_mps"] = near_values
            trace["initial_next_speed_mps"] = next_values
            # Use the exact saved scalars so the audit can reproduce a boundary decision.
            gated = [
                should_gate_speed(near, nxt, min_speed_mps, speed_gate_mode)
                for near, nxt in zip(near_values, next_values)
            ]
        else:
            planned_speed = compute_planned_speed_mps(
                initial_norm, normalizer, speed_horizon_steps=speed_horizon_steps
            )
            trace["initial_planned_speed_mps"] = [float(v) for v in planned_speed.cpu().tolist()]
            # Keep the original all-mode threshold comparison in the trajectory dtype.
            gated = (~(planned_speed >= min_speed_mps)).tolist()
        trace["speed_gated_mask"] = gated
        if all(gated):
            trace["speed_gated"] = True
            return initial_norm, trace
        if any(gated):
            active_mask = torch.tensor([not flag for flag in gated], device=initial_norm.device)
    if getattr(score_branch, "training", False):
        raise ValueError("score_branch must be in eval mode for deterministic refinement")
    if not torch.isfinite(scene).all() or not torch.isfinite(route).all():
        raise ValueError("Scene/route conditioning contains nonfinite values")
    _synchronize(initial_norm)
    started = time.perf_counter()
    current = initial_norm
    temporal_weights = build_temporal_weights(
        int(initial_norm.shape[1]),
        near_horizon_ramp_steps,
        near_horizon_ramp_mode,
        device=initial_norm.device,
        dtype=initial_norm.dtype,
    )
    for step in range(steps):
        _synchronize(current)
        step_started = time.perf_counter()
        kwargs = (
            {"neighbor_future": neighbor_future, "neighbor_valid": neighbor_valid}
            if neighbor_future is not None
            else {}
        )
        score = score_branch(current, scene, route, **kwargs)
        if score.shape != current.shape or not torch.isfinite(score).all():
            raise ValueError(f"Invalid/nonfinite score at refinement step {step + 1}")
        delta = gamma * sigma**2 * score
        if temporal_weights is not None:
            delta = delta * temporal_weights
        updated = current + delta
        _validate_trajectory(updated, f"update at step {step + 1}")
        if min_progress_ratio > 0.0:
            updated, proj_applied = project_progress(
                updated, initial_norm, normalizer, min_progress_ratio
            )
            if proj_applied:
                trace["progress_projection_applied_steps"] += 1
        deviation = heading_norm_deviation(updated, normalizer)
        if heading_projection:
            updated = project_heading(updated, normalizer, previous_norm=current)
        if active_mask is not None:
            updated = torch.where(active_mask[:, None, None], updated, initial_norm)
        _synchronize(updated)
        step_seconds = time.perf_counter() - step_started
        trace["score_norm"].append(_norm(score))
        trace["displacement_norm"].append(_norm(updated - initial_norm))
        trace["step_displacement_norm"].append(_norm(updated - current))
        trace["heading_norm_deviation_pre_projection"].append(deviation.mean(dim=1).cpu().tolist())
        trace["heading_norm_max_deviation_pre_projection"].append(
            deviation.amax(dim=1).cpu().tolist()
        )
        trace["step_seconds"].append(step_seconds)
        if record_trace:
            trace["scores"].append(score.cpu().tolist())
            trace["trajectories"].append(updated.cpu().tolist())
        trace["completed_steps"] = step + 1
        current = updated
    _synchronize(current)
    trace["completed_steps_per_sample"] = [0 if gated else steps for gated in trace["speed_gated_mask"]]
    trace["total_seconds"] = time.perf_counter() - started
    trace["total_seconds_scope"] = "refinement including trace serialization"
    return current, trace
