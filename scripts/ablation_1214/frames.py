"""Per-planning-call audits. Only the controller reads these files after simulation."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from uuid import uuid4

# Avoid full per-step tensors and Python/NumPy/Torch random draws in the planner.
_FIELDS = (
    "speed_gated", "completed_steps", "ego_xy_m", "neighbor_xy_m", "valid_neighbors",
    "sample_sha256", "mask_sha256", "step1_error", "schedule",
)


class FrameLog:
    """Buffer one scenario, then publish once to avoid per-frame NFS writes."""

    def __init__(self, frame_dir):
        self.path = Path(frame_dir) / (uuid4().hex + ".jsonl")
        self._rows = []

    def record(self, current_input, trace):
        entry = {k: trace[k] for k in _FIELDS if k in trace}
        entry.update(iteration=int(current_input.iteration.index),
                     timestamp_us=int(current_input.history.ego_states[-1].time_point.time_us))
        self._rows.append(json.dumps(entry, allow_nan=False, separators=(",", ":")))

    def finish(self, count):
        if not count or count != len(self._rows):
            raise ValueError(f"Frame audit coverage {len(self._rows)}/{count} at {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("x", encoding="utf-8") as f:
            f.write(json.dumps({"planner_calls": count}) + "\n")
            f.write("\n".join(self._rows) + "\n")
        tmp.replace(self.path)


class FrameReporter:
    """Mixin for nuPlan's SimulationRunner end-of-scenario planner report hook."""

    def generate_planner_report(self, clear_stats=True):
        report = super().generate_planner_report(clear_stats=clear_stats)
        self._frame_log.finish(len(report.compute_trajectory_runtimes))
        return report


def _check(flag, path, reason):
    if not flag:
        raise ValueError(f"{path}: {reason}")


def _valid_distance(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _first_flow(run, n):
    paths = sorted((Path(run) / "refinement_audit").glob("*.json"))
    _check(len(paths) == n > 0, run, f"expected {n} Flow first-frame audits")
    first = []
    for path in paths:
        item = json.loads(path.read_text(encoding="utf-8"))
        skip = item["speed_gated"]
        _check(type(skip) is bool and item["completed_steps"] == (0 if skip else 20),
               path, "bad Flow first-frame audit")
        first.append((item["timestamp_us"], skip))
    return sorted(first)


def archived_flow(run, n):
    """The historical wrapper emitted precisely one audit per scenario."""
    first = _first_flow(run, n)
    skipped = sum(flag for _, flag in first)
    return dict(scope="first_frame", frames=n, skipped=skipped, skip_rate=skipped / n,
                ego_xy_m=None, neighbor_xy_m=None, valid_neighbors=None)


def aggregate(run, n, variant, vmin, paired_check=False):
    """Compute frame-weighted skip/ego means and valid-agent-weighted neighbor means."""
    run = Path(run)
    files = sorted((run / "frames").glob("*.jsonl"))
    _check(len(files) == n > 0, run, f"expected {n} frame logs, got {len(files)}")
    frames = skipped = neighbors = checks = 0
    max_error = ego_sum = nbr_sum = 0.0
    first_samples, first_gates = [], []
    schedule = None
    digests = []
    for path in files:
        data = path.read_bytes()
        digests.append(hashlib.sha256(data).digest())
        lines = data.splitlines()
        _check(len(lines) > 1 and json.loads(lines[0])["planner_calls"] == len(lines) - 1,
               path, "missing or truncated scenario")
        previous = None
        for i, line in enumerate(lines[1:]):
            row = json.loads(line)
            ts, skip, steps = row["timestamp_us"], row["speed_gated"], row["completed_steps"]
            _check(row["iteration"] == i and type(ts) is int and (previous is None or ts > previous),
                   path, "duplicate, missing or unordered planning call")
            previous = ts
            _check(type(skip) is bool and (not skip or (variant != "k0" and vmin > 0)),
                   path, "unexpected gating decision")
            _check(type(steps) is int and steps == (0 if skip or variant == "k0" else 20),
                   path, "completed steps disagree with gate")
            frames += 1
            skipped += int(skip)
            if i == 0:
                first_gates.append((ts, skip))
            if not paired_check:
                continue

            sample, mask = row["sample_sha256"], row["mask_sha256"]
            _check(all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in (sample, mask)),
                   path, "invalid initial proposal or mask hash")
            if i == 0:
                first_samples.append((ts, sample, mask))
            if schedule is None:
                schedule = row["schedule"]
                _check(isinstance(schedule, dict) and 0 < schedule["t0"] < 1
                       and 0 < schedule["alpha_t0"] <= 1 and schedule["sigma_t0"] > 0
                       and abs(schedule["sigma_t0"] / schedule["alpha_t0"] - .1) < 1e-6
                       and abs(schedule["sigma_tilde"] - .1) < 1e-6, path, "unmatched SDE schedule")
            _check(row["schedule"] == schedule, path, "SDE schedule drift")
            error = row.get("step1_error")
            if not skip or error is not None:
                _check(_valid_distance(error) and error <= 1e-6, path, "missing or failed step-1 check")
                checks += 1
                max_error = max(max_error, error)

            ego, nbr, count = row["ego_xy_m"], row["neighbor_xy_m"], row["valid_neighbors"]
            _check(type(count) is int and 0 <= count <= 10, path, "bad valid-neighbor count")
            _check(_valid_distance(ego) and (not (skip or variant == "k0") or ego == 0),
                   path, "invalid ego displacement")
            _check((_valid_distance(nbr) if count else nbr in (0, None))
                   and ((variant == "dp_native_joint" and not skip) or not nbr),
                   path, "invalid neighbor displacement")
            ego_sum += ego
            if count:
                neighbors += count
                nbr_sum += nbr * count

    if (run / "refinement_audit").is_dir():
        _check(sorted(first_gates) == _first_flow(run, n), run, "Flow first-frame gate disagreement")
    audit = dict(scope="all_frames", frames=frames, skipped=skipped, skip_rate=skipped / frames,
                 ego_xy_m=ego_sum / frames if paired_check else None,
                 neighbor_xy_m=nbr_sum / neighbors if neighbors else None,
                 valid_neighbors=neighbors if paired_check else None,
                 frames_sha256=hashlib.sha256(b"".join(sorted(digests))).hexdigest())
    if paired_check:
        # Paths and execution order differ across Ray jobs. Keep duplicate timestamps
        # and sample hashes. After the first executed action closed-loop states may diverge.
        first = json.dumps(sorted(first_samples), separators=(",", ":")).encode()
        audit.update(first_samples_sha256=hashlib.sha256(first).hexdigest(),
                     step1_checks=checks, max_step1_error=max_error if checks else None,
                     schedule=schedule)
    return audit
