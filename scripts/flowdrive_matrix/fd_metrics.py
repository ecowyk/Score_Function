"""Validate nuPlan FlowDrive reports and pair K20 with K0 on the 0–100 scale."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

CHALLENGE = {"NR": "closed_loop_nonreactive_agents", "R": "closed_loop_reactive_agents"}
METRICS = {
    "NC": "no_ego_at_fault_collisions",
    "DAC": "drivable_area_compliance",
    "Prog": "ego_is_making_progress",
    "TTC": "time_to_collision_within_bound",
    "Comfort": "ego_is_comfortable",
    "Route": "ego_progress_along_expert_route",
    "DDC": "driving_direction_compliance",
    "Speed": "speed_limit_compliance",
}
PLANNERS = ("flow_drive", "flow_drive_score")
EPS = 1e-6  # Score points, equivalent to 1e-8 on the raw scale.


def _rows(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _pairs(rows, field, expected):
    _require(len(rows) == len(expected), f"{field}: expected {len(expected)} rows, got {len(rows)}")
    pairs = []
    for row in rows:
        log, token = row.get("log_name"), row.get(field)
        _require(isinstance(log, str) and log.strip(), f"Invalid log for {field}={token!r}")
        _require(isinstance(token, str) and token in expected, f"Unexpected {field}={token!r}")
        pairs.append([log, token])
    _require({t for _, t in pairs} == expected, f"{field}: duplicate or missing token")
    return sorted(pairs, key=lambda pair: pair[1])


def _number(row, key, upper=100):
    value = row.get(key)
    _require(isinstance(value, (int, float)) and 0 <= value <= upper,
             f"{row.get('scenario', row.get('log_name'))}: missing or invalid {key}={value!r}")
    return float(value)


def _mean(details, key):
    return math.fsum(_number(row, key) for row in details.values()) / len(details)


def evaluate(run: Path, mode: str, tokens: list[str], planner: str, *, allowed=PLANNERS) -> dict:
    """Validate full runner, aggregate and requested cohort identities. Reject partial runs."""
    _require(mode in CHALLENGE, f"Invalid mode {mode!r}")
    _require(planner in allowed, f"Invalid planner {planner!r}")
    n = len(tokens)
    _require(n > 0 and all(isinstance(t, str) and t.strip() for t in tokens)
             and len(set(tokens)) == n, "Expected a nonempty collection of distinct scenario tokens")
    expected = set(tokens)
    files = list((run / "aggregator_metric").glob("*.parquet"))
    _require(len(files) == 1 and CHALLENGE[mode] in files[0].name,
             f"{run}: expected one {CHALLENGE[mode]} aggregate, found {files}")
    runner = _rows(run / "runner_report.parquet")
    aggregate = _rows(files[0])
    _require(all(row.get("succeeded") is True for row in runner), f"{run}: unsuccessful runner rows")
    _require(all(row.get("planner_name") == planner for row in runner + aggregate),
             f"{run}: expected planner {planner}")
    _require(all(row.get("aggregator_type") == "weighted_average" for row in aggregate),
             f"{run}: expected weighted_average")

    # nuPlan also emits per-type summaries, with null log_name.
    rows = [row for row in aggregate if row.get("log_name") is not None]
    final = [row for row in aggregate if row.get("scenario") == "final_score"]
    _require(len(final) == 1 and final[0].get("log_name") is None
             and final[0].get("num_scenarios") == n, f"{run}: invalid final_score or count")
    pairs = _pairs(runner, "scenario_name", expected)
    _require(pairs == _pairs(rows, "scenario", expected), f"{run}: runner/aggregate log or token mismatch")
    details = {
        row["scenario"]: {
            "log_name": row["log_name"],
            "score": 100 * _number(row, "score", 1),
            **{label: 100 * _number(row, field, 1) for label, field in METRICS.items()},
        } for row in rows
    }
    score = 100 * _number(final[0], "score", 1)
    _require(math.isclose(score, _mean(details, "score"), abs_tol=1e-5),
             f"{run}: final_score differs from scenario mean")
    return dict(mode=mode, planner=planner, score=score, matched_scenarios=n, failures=0,
                zero_count=sum(row["score"] <= EPS for row in details.values()),
                submetrics={k: _mean(details, k) for k in METRICS}, pairs=pairs, details=details)


def _check_result(result, planner):
    """Recheck serialized results before pairing so stale summaries cannot hide missing rows."""
    _require(result.get("planner") == planner and result.get("mode") in CHALLENGE,
             f"Expected a validated {planner} result")
    details = result.get("details")
    _require(isinstance(details, dict) and details and len(details) == result.get("matched_scenarios")
             and result.get("failures") == 0, f"Incomplete result for {planner}")
    keys = [[details[t].get("log_name"), t] for t in sorted(details)]
    _require(keys == result.get("pairs") and all(isinstance(log, str) and log.strip() for log, _ in keys),
             f"Inconsistent log/token identities for {planner}")
    _require(math.isclose(_number(result, "score"), _mean(details, "score"), abs_tol=1e-5),
             f"Inconsistent final score for {planner}")
    for key in METRICS:
        _require(math.isclose(_number(result["submetrics"], key), _mean(details, key), abs_tol=1e-5),
                 f"Inconsistent {key} for {planner}")
    return keys


def paired(k0: dict, k20: dict, csv_path: Path, *, planners=PLANNERS) -> dict:
    """Write one CSV row per matched log/token. All deltas are K20 minus K0 in points."""
    return _paired(k0, k20, csv_path, planners[0], "k0", "k20", planners[1])


def paired_gates(ungated, gated, csv_path):
    """The paired contrast is always gated minus ungated, both native K20."""
    return _paired(ungated, gated, csv_path, PLANNERS[1], "ungated", "gated")


def _paired(left, right, csv_path, left_planner, a_name, b_name, right_planner=PLANNERS[1]):
    keys = _check_result(left, left_planner)
    _require(keys == _check_result(right, right_planner) and left["mode"] == right["mode"],
             "Both runs must have identical modes and log/token pairs")
    summary = {a_name: left["score"], b_name: right["score"]}
    summary.update(delta=right["score"] - left["score"],
                   improved=0, worse=0, tied=0, new_zero=0, rescued_zero=0,
                   delta_submetrics={k: right["submetrics"][k] - left["submetrics"][k] for k in METRICS})
    header = ["log_name", "scenario_token", a_name, b_name, "delta"]
    for k in METRICS:
        header.extend([f"{k}_{a_name}", f"{k}_{b_name}", f"{k}_delta"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=csv_path.parent,
                                delete=False) as dest:
            temp = Path(dest.name)
            writer = csv.writer(dest)
            writer.writerow(header)
            for log, token in keys:
                a, b = left["details"][token], right["details"][token]
                x, y = a["score"], b["score"]
                delta = y - x
                summary["improved" if delta > EPS else "worse" if delta < -EPS else "tied"] += 1
                summary["new_zero"] += int(x > EPS >= y)
                summary["rescued_zero"] += int(y > EPS >= x)
                row = [log, token, x, y, delta]
                for k in METRICS:
                    row.extend([a[k], b[k], b[k] - a[k]])
                writer.writerow(row)
        temp.replace(csv_path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return summary
