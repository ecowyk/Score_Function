"""Matched-scale native DP inference, downstream of one unchanged joint sample.

Only the 80 future points are diffusion variables. The decoder's first token
per actor is the observed, observation-normalized state; never scale it by
alpha or use the decoder's prediction of that token to update the state.
"""

from __future__ import annotations

import math

import torch

from score_function.model.refinement import compute_planned_speed_mps
from score_function.utils.normalizer import (
    denormalize_ego_future,
    normalize_ego_future,
    project_heading,
)
from score_function.utils.speed_gate import validate_speed_gate

FROZEN = "dp_native_frozen_nbr"
JOINT = "dp_native_joint"
VARIANTS = (FROZEN, JOINT)


def _coefficients(sde, t):
    # A unit clean future identifies alpha directly from the actual SDE's mean.
    probe = t.new_ones((t.numel(), 1, 1, 1))
    alpha, sigma = sde.marginal_prob(probe, t)
    return alpha.reshape_as(t), sigma.reshape_as(t)


@torch.no_grad()
def solve_schedule(sde):
    """Invert the frozen SDE's effective noise level in float64 on (0, 1)."""
    target = 0.1
    a, s = _coefficients(sde, torch.linspace(0.0, 1.0, 129, dtype=torch.float64))
    ratios = s / a
    if not ((a > 0).all() and (s >= 0).all() and torch.isfinite(ratios).all()
            and (ratios[1:] > ratios[:-1]).all() and ratios[0] < target < ratios[-1]):
        raise ValueError("Expected a monotone DP effective noise schedule bracketing 0.1")
    low, high = 0.0, 1.0
    for _ in range(60):
        t = (low + high) / 2
        a, s = _coefficients(sde, torch.tensor([t], dtype=torch.float64))
        ratio = (s / a).item()
        if abs(ratio - target) < 1e-14:
            break
        if ratio < target:
            low = t
        else:
            high = t
    if not (0 < t < 1 and abs(ratio - target) < 1e-6):
        raise ValueError("No matched effective noise scale for DP native inference")
    return dict(t0=t, alpha_t0=a.item(), sigma_t0=s.item(), sigma_tilde=ratio)


def _decoder(base_model):
    decoder = base_model.decoder.decoder
    if decoder.dit.model_type != "x_start":
        raise ValueError("DP native score ablation requires x_start prediction")
    if base_model.training or decoder.dit.training:
        raise ValueError("Frozen DP and DiT must be in evaluation mode")
    if getattr(decoder.dit, "_sde", decoder.sde) is not decoder.sde:
        raise ValueError("DP decoder and DiT do not share the same SDE")
    return decoder


def get_schedule(base_model):
    """Call once per initialized frozen official Diffusion_Planner."""
    return solve_schedule(_decoder(base_model).sde)


def valid_neighbor_mask(inputs, prediction):
    """True = valid. The official decoder's key_padding_mask uses the opposite sign."""
    if prediction.ndim != 4 or prediction.shape[2:] != (80, 4):
        raise ValueError("Expected DP joint future [B,P,80,4]")
    current = inputs["neighbor_agents_past"][:, :prediction.size(1) - 1, -1, :4]
    valid = current.ne(0).any(dim=-1)
    if valid.shape != prediction[:, 1:].shape[:2]:
        raise ValueError("Neighbor observations and joint DP sample disagree")
    mask = inputs.get("neighbor_current_mask")
    if mask is not None and (mask.dtype != torch.bool or not torch.equal(mask, ~valid)):
        raise ValueError("DP neighbor_current_mask disagrees with current observations")
    return valid


@torch.no_grad()
def refine_native(base_model, normalizer, inputs, encoding, prediction, variant, schedule, *,
                  steps=20, gamma=0.1, min_speed_mps=1.5, return_first=False):
    """Apply fixed-t x_start MDI; return the original physical neighbors for execution.

    Optional first_ego_norm is a tensor for comparing arms on a shared input.
    Other diagnostic fields are plain JSON scalars/lists. The neighbor distance
    is measured *before* discarding optimized neighbors, excluding padded actors.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown native DP variant {variant!r}")
    if type(steps) is not int or steps < 0 or not 0 < gamma <= 1:
        raise ValueError("Expected nonnegative integer steps and 0 < gamma <= 1")
    validate_speed_gate(min_speed_mps, 10)
    valid = valid_neighbor_mask(inputs, prediction)
    count = int(valid.sum().item())
    trace = dict(speed_gated=False, completed_steps=0, valid_neighbors=count, ego_xy_m=0.0,
                 neighbor_xy_m=0.0 if count else None, initial_planned_speed_mps=None)
    if return_first:
        trace["first_ego_norm"] = None
    if not steps:
        return prediction, trace

    ego = normalize_ego_future(prediction[:, 0], normalizer)
    active = torch.ones(len(ego), dtype=torch.bool, device=ego.device)
    if min_speed_mps:
        speed = compute_planned_speed_mps(ego, normalizer, speed_horizon_steps=10)
        trace["initial_planned_speed_mps"] = speed.tolist()
        active = speed >= min_speed_mps
        if not active.any():
            trace["speed_gated"] = True
            return prediction, trace

    decoder = _decoder(base_model)
    batch, actors = prediction.shape[:2]
    if actors != 1 + decoder._predicted_neighbor_num or decoder._future_len != 80:
        raise ValueError("Mismatched joint sample and DP decoder dimensions")
    t0, alpha = schedule["t0"], schedule["alpha_t0"]
    a, s = _coefficients(decoder.sde, torch.tensor([t0], dtype=torch.float64))
    if not (0 < t0 < 1 and alpha > 0 and abs(a.item() - alpha) < 1e-12
            and abs(s.item() - schedule["sigma_t0"]) < 1e-12
            and abs(s.item() / alpha - schedule["sigma_tilde"]) < 1e-12
            and abs(s.item() / alpha - 0.1) < 1e-6):
        raise ValueError("Native schedule differs from this decoder's SDE")
    t = prediction.new_full((batch,), t0)
    current = torch.cat((inputs["ego_current_state"][:, None, :4],
                         inputs["neighbor_agents_past"][:, :actors - 1, -1, :4]), dim=1)
    mean = normalizer.mean.to(prediction).reshape(actors, 1, 4)[1:]
    std = normalizer.std.to(prediction).reshape(actors, 1, 4)[1:]
    if not (std > 0).all() or not torch.isfinite(std).all():
        raise ValueError("Invalid neighbor normalization scale")
    neighbors = ((prediction[:, 1:] - mean) / std).masked_fill(~valid[..., None, None], 0.0)
    if not torch.isfinite(neighbors).all():
        raise ValueError("Nonfinite valid neighbor proposal")
    initial_neighbors = neighbors
    moving = (active[:, None] & valid)[..., None, None]

    for k in range(steps):
        # Reuse encoding and observed states from the sampled frame. Calling
        # decoder.forward here would re-run the random DPM solver.
        z = torch.cat((ego[:, None], neighbors), dim=1)
        x = torch.cat((current[:, :, None], alpha * z), dim=2).flatten(2)
        x0 = decoder.dit(x, t, encoding["encoding"], inputs["route_lanes"], ~valid)
        if x0.shape != x.shape:
            raise ValueError("Unexpected DP DiT output shape")
        clean = x0.reshape(batch, actors, 81, 4)[:, :, 1:]
        # Both assignments use the SAME decoder call evaluated at z^(k).
        revised = project_heading((1 - gamma) * ego + gamma * clean[:, 0], normalizer,
                                  previous_norm=ego)
        ego = torch.where(active[:, None, None], revised, ego)
        if return_first and k == 0:
            trace["first_ego_norm"] = ego
        if variant == JOINT:
            proposal = (1 - gamma) * neighbors + gamma * clean[:, 1:]
            neighbors = torch.where(moving, proposal, neighbors)
            if not torch.isfinite(neighbors).all():
                raise ValueError(f"Nonfinite joint neighbor update at step {k + 1}")

    output = prediction.clone()
    output[active, 0] = denormalize_ego_future(ego[active], normalizer)
    trace["completed_steps"] = steps
    trace["ego_xy_m"] = torch.linalg.vector_norm(
        output[:, 0, :, :2] - prediction[:, 0, :, :2], dim=-1
    ).mean().item()
    if count and variant == JOINT:
        delta_xy = (neighbors - initial_neighbors)[..., :2] * std[..., :2]
        trace["neighbor_xy_m"] = torch.linalg.vector_norm(delta_xy[valid], dim=-1).mean().item()
    return output, trace


@torch.no_grad()
def check_step_one(base_model, normalizer, inputs, encoding, prediction, schedule):
    """On an identical proposal, compare actual z_e^(1), never a gated identity."""
    first = []
    for variant in VARIANTS:
        _, trace = refine_native(base_model, normalizer, inputs, encoding, prediction,
                                 variant, schedule, steps=1, min_speed_mps=0, return_first=True)
        first.append(trace["first_ego_norm"])
    error = (first[0] - first[1]).abs().max().item()
    if not math.isfinite(error) or error > 1e-6:
        raise ValueError(f"Native step-1 ego mismatch, maximum absolute error {error}")
    return error
