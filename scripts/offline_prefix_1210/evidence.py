"""Historical expert positions for interpreting fixed-proposal replay outputs."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _expert_series(scenario):
    # nuPlan's generator reads one recorded EgoState per scenario iteration.
    # Materialize it once for the multiple planning frames sampled from this case.
    times, points = [], []
    for state in scenario.get_expert_ego_trajectory():
        pose = state.rear_axle
        times.append(int(state.time_point.time_us))
        points.append((pose.x, pose.y))
    times = np.asarray(times, dtype=np.int64)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if np.any(np.diff(times) <= 0) or not np.isfinite(points).all():
        raise ValueError("Invalid timestamps or coordinates in logged expert trajectory")
    return times, points


def expert_at_near_times(scenario, sample, near_times_s):
    """Return recorded expert XY in the simulated ego's rear-axle frame.

    Offsets are relative to this planning tick. Points outside the recorded
    scenario return NaN. A reference is for offline comparison only: expert
    and reactive simulations can have different traffic histories.
    """
    offsets = np.asarray(near_times_s, dtype=np.float64)
    if offsets.ndim != 1 or not np.isfinite(offsets).all() or np.any(offsets < 0):
        raise ValueError("Expected a vector of nonnegative finite offsets in seconds")
    result = np.full((len(offsets), 2), np.nan, dtype=np.float64)
    times, xy = _expert_series(scenario)
    if times.size == 0 or offsets.size == 0:
        return result
    ego = sample.ego_state
    pose = ego.rear_axle
    if not np.isfinite((pose.x, pose.y, pose.heading)).all():
        raise ValueError("Nonfinite simulated rear-axle anchor")
    targets = int(ego.time_point.time_us) + np.rint(offsets * 1e6).astype(np.int64)
    valid = (targets >= times[0]) & (targets <= times[-1])
    if valid.any():
        # Use relative microseconds, keeping the actual log sampling intervals.
        x = targets[valid] - times[0]
        xp = times - times[0]
        dx = np.interp(x, xp, xy[:, 0]) - pose.x
        dy = np.interp(x, xp, xy[:, 1]) - pose.y
        c, s = np.cos(pose.heading), np.sin(pose.heading)
        result[valid] = np.column_stack((c * dx + s * dy, -s * dx + c * dy))
    return result
