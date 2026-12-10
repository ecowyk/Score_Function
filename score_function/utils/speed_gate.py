"""Pure-Python standstill-basin speed gate helpers for MDI inference.

Stationary trajectories collapse onto a zero-variance point mass at (0, 0),
creating a degenerate high-density spike under fixed-scale Gaussian smoothing.
Gating local score ascent on the proposal's immediate planned speed over the
first H steps (default H=10 -> 1.0 s at 10 Hz) keeps unconstrained MDI intact
during normal driving while avoiding standstill-spike capture during slow launch.
"""

from __future__ import annotations

import math

VALID_SPEED_GATE_MODES = ("all", "launch_only")
# Tiny tolerance (m/s) so float32 normalization round-trip on constant-speed creep
# is not misclassified as braking in launch_only mode.
LAUNCH_DECEL_TOL_MPS = 1e-4


def validate_speed_gate_mode(
    speed_gate_mode: str = "all",
    *,
    speed_horizon_steps: int = 10,
    future_len: int = 80,
) -> str:
    """Validate speed-gate mode ('all' or 'launch_only') and horizon sufficiency."""
    if not isinstance(speed_gate_mode, str) or speed_gate_mode not in VALID_SPEED_GATE_MODES:
        raise ValueError(
            f"speed_gate_mode must be one of {VALID_SPEED_GATE_MODES}, got {speed_gate_mode!r}"
        )
    if speed_gate_mode == "launch_only" and 2 * speed_horizon_steps > future_len:
        raise ValueError(
            f"launch_only requires 2*speed_horizon_steps <= future_len "
            f"(got 2*{speed_horizon_steps} > {future_len})"
        )
    return speed_gate_mode


def validate_speed_gate(
    min_speed_mps: float = 0.0,
    speed_horizon_steps: int = 10,
    *,
    future_len: int = 80,
    step_dt: float = 0.1,
) -> tuple[float, int, float]:
    """Validate speed-gate threshold (m/s), horizon steps, and step interval (s)."""
    if isinstance(min_speed_mps, bool) or not isinstance(min_speed_mps, (int, float)):
        raise ValueError("min_speed_mps must be a finite nonnegative number")
    threshold = float(min_speed_mps)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"min_speed_mps must be finite and >= 0, got {min_speed_mps!r}")

    if isinstance(speed_horizon_steps, bool) or not isinstance(speed_horizon_steps, int):
        raise ValueError("speed_horizon_steps must be a positive integer")
    if speed_horizon_steps < 1 or speed_horizon_steps > future_len:
        raise ValueError(
            f"speed_horizon_steps must be in [1, {future_len}], got {speed_horizon_steps}"
        )

    if isinstance(step_dt, bool) or not isinstance(step_dt, (int, float)):
        raise ValueError("step_dt must be a finite positive number")
    dt = float(step_dt)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"step_dt must be finite and > 0, got {step_dt!r}")

    return threshold, speed_horizon_steps, dt


def planned_speed_mps_xy(
    xy_points: list[tuple[float, float]],
    speed_horizon_steps: int = 10,
    step_dt: float = 0.1,
) -> float:
    """Compute average planned path speed (m/s) from origin (0, 0) over first H steps."""
    if not xy_points:
        raise ValueError("xy_points must be non-empty")
    _, horizon, dt = validate_speed_gate(
        0.0, speed_horizon_steps, future_len=len(xy_points), step_dt=step_dt
    )
    prev_x, prev_y = 0.0, 0.0
    total_dist = 0.0
    for idx in range(horizon):
        x, y = float(xy_points[idx][0]), float(xy_points[idx][1])
        total_dist += math.hypot(x - prev_x, y - prev_y)
        prev_x, prev_y = x, y
    return total_dist / (horizon * dt)


def planned_segment_speeds_mps_xy(
    xy_points: list[tuple[float, float]],
    speed_horizon_steps: int = 10,
    step_dt: float = 0.1,
) -> tuple[float, float]:
    """Compute average planned speed over [0, H) and [H, 2H) steps (m/s)."""
    if not xy_points:
        raise ValueError("xy_points must be non-empty")
    _, horizon, dt = validate_speed_gate(
        0.0, speed_horizon_steps, future_len=len(xy_points), step_dt=step_dt
    )
    validate_speed_gate_mode("launch_only", speed_horizon_steps=horizon, future_len=len(xy_points))
    prev_x, prev_y = 0.0, 0.0
    near_dist = 0.0
    for idx in range(horizon):
        x, y = float(xy_points[idx][0]), float(xy_points[idx][1])
        near_dist += math.hypot(x - prev_x, y - prev_y)
        prev_x, prev_y = x, y
    next_dist = 0.0
    for idx in range(horizon, 2 * horizon):
        x, y = float(xy_points[idx][0]), float(xy_points[idx][1])
        next_dist += math.hypot(x - prev_x, y - prev_y)
        prev_x, prev_y = x, y
    denom = horizon * dt
    return near_dist / denom, next_dist / denom


def should_gate_speed(
    near_speed_mps: float,
    next_speed_mps: float,
    min_speed_mps: float,
    speed_gate_mode: str = "all",
) -> bool:
    """Return True if refinement should be skipped for this proposal."""
    if min_speed_mps <= 0.0:
        return False
    if speed_gate_mode == "all":
        return near_speed_mps < min_speed_mps
    if speed_gate_mode == "launch_only":
        return near_speed_mps < min_speed_mps and next_speed_mps >= near_speed_mps - LAUNCH_DECEL_TOL_MPS
    raise ValueError(f"Unsupported speed_gate_mode: {speed_gate_mode!r}")
