"""Convex half-space progress-preserving projection for Projected MDI.

Given a future ego trajectory tau = [(x_t, y_t, cos(theta_t), sin(theta_t))]_{t=1}^T
in ego-local coordinates, the L2-optimal constant forward velocity from the origin is
proportional to p(tau) = sum_{t=1}^T t * x_t.

When the initial proposal intends forward motion (p(tau_0) > 0) and
min_progress_ratio alpha in (0, 1], we define the closed convex half-space

    C_alpha(z_0) = { z in R^{T x 4} : p(N^{-1}(z)) >= alpha * p(N^{-1}(z_0)) }.

Because x_t = mu_x + d_x * z_{t,0} with constant scalar d_x > 0 across t, this set
is an exact closed convex half-space in normalized coordinates z, and its exact
Euclidean orthogonal projection updates only channel 0 by a linear ramp proportional
to t (equivalent to adding a constant velocity offset with zero jump at t=0), leaving
y_t and (cos, sin) bitwise unchanged and commuting with per-step heading projection.
"""

from __future__ import annotations

import math


def validate_min_progress_ratio(min_progress_ratio: float) -> float:
    """Validate min_progress_ratio alpha in [0.0, 1.0]."""
    if isinstance(min_progress_ratio, bool) or not isinstance(min_progress_ratio, (int, float)):
        raise ValueError("min_progress_ratio must be a finite number in [0, 1]")
    value = float(min_progress_ratio)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"min_progress_ratio must be in [0, 1], got {min_progress_ratio!r}")
    return value


def project_progress_1d(
    x_curr: list[float],
    x_init: list[float],
    min_progress_ratio: float,
) -> tuple[list[float], float]:
    """Pure-Python exact Euclidean projection of 1D longitudinal positions x_1..x_T.

    Returns (projected_x, physical_deficit) where physical_deficit is
    max(0, alpha * p(x_init) - p(x_curr)) when p(x_init) > 0, else 0.0.
    """
    alpha = validate_min_progress_ratio(min_progress_ratio)
    if len(x_curr) != len(x_init) or len(x_curr) < 1:
        raise ValueError("x_curr and x_init must be non-empty sequences of equal length")
    if alpha == 0.0:
        return list(x_curr), 0.0
    horizon = len(x_curr)
    p_init = sum((t + 1) * float(v) for t, v in enumerate(x_init))
    if p_init <= 0.0:
        return list(x_curr), 0.0
    p_curr = sum((t + 1) * float(v) for t, v in enumerate(x_curr))
    deficit = alpha * p_init - p_curr
    if deficit <= 0.0:
        return list(x_curr), 0.0
    denom = float(horizon * (horizon + 1) * (2 * horizon + 1) // 6)
    slope = deficit / denom
    projected = [float(v) + slope * (t + 1) for t, v in enumerate(x_curr)]
    return projected, float(deficit)
