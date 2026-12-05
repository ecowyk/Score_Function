"""Pure-Python near-horizon temporal ramp weights for fixed-scale score refinement.

Keeping the scalar math and validation torch-free allows both lightweight unit
tests and reuse across config validation, DP refinement, and Flow/external wrappers.
"""

from __future__ import annotations

import math

VALID_RAMP_MODES = ("linear", "cosine")


def validate_temporal_ramp(
    ramp_steps: int,
    ramp_mode: str = "linear",
    *,
    future_len: int = 80,
) -> tuple[int, str]:
    """Validate near-horizon ramp parameters."""
    if isinstance(ramp_steps, bool) or not isinstance(ramp_steps, int):
        raise ValueError("near_horizon_ramp_steps must be an integer")
    if ramp_steps < 0 or ramp_steps > future_len:
        raise ValueError(
            f"near_horizon_ramp_steps must be in [0, {future_len}], got {ramp_steps}"
        )
    if ramp_mode not in VALID_RAMP_MODES:
        raise ValueError(
            f"near_horizon_ramp_mode must be one of {VALID_RAMP_MODES}, got {ramp_mode!r}"
        )
    return ramp_steps, ramp_mode


def temporal_weight_values(
    future_len: int,
    ramp_steps: int = 0,
    ramp_mode: str = "linear",
) -> list[float] | None:
    """Return per-timestep update multipliers w_t in [0, 1], or None when disabled.

    For 0-based index t = 0, ..., future_len - 1 (corresponding to 0.1s..8.0s):
      - ramp_steps == 0: disabled (returns None -> exact uniform weight 1.0).
      - ramp_steps > 0: u_t = min(1.0, t / ramp_steps):
          * 'linear': w_t = u_t           (w_0 = 0, reaches 1.0 at t = ramp_steps)
          * 'cosine': w_t = 0.5*(1 - cos(pi * u_t))
    """
    if isinstance(future_len, bool) or not isinstance(future_len, int) or future_len < 1:
        raise ValueError("future_len must be a positive integer")
    ramp_steps, ramp_mode = validate_temporal_ramp(
        ramp_steps, ramp_mode, future_len=future_len
    )
    if ramp_steps == 0:
        return None
    weights: list[float] = []
    for t in range(future_len):
        u = min(1.0, t / float(ramp_steps))
        if ramp_mode == "linear":
            w = u
        else:
            w = 0.5 * (1.0 - math.cos(math.pi * u))
        weights.append(float(w))
    return weights
