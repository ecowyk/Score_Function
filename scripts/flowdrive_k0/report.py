"""Validate a single native FlowDrive test14-hard run and report on a 0–100 scale."""
from __future__ import annotations

import math
from pathlib import Path

# Table 1, https://arxiv.org/abs/2509.21961, unstarred FlowDrive row.
PAPER = {"NR": 77.86, "R": 73.09}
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


def _rows(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pairs(rows, field, tokens):
    _require(len(rows) == len(tokens), f"{field}: expected {len(tokens)} rows, got {len(rows)}")
    pairs = []
    for row in rows:
        log, token = row.get("log_name"), row.get(field)
        _require(isinstance(log, str) and log.strip(), f"Invalid log for {field}={token!r}")
        _require(isinstance(token, str) and token in tokens, f"Unexpected {field}={token!r}")
        pairs.append([log, token])
    _require({token for _, token in pairs} == tokens, f"{field}: duplicate or missing token")
    return sorted(pairs, key=lambda pair: pair[1])


def _value(row, key):
    value = row.get(key)
    _require(isinstance(value, (int, float)) and 0 <= value <= 1,
             f"{row.get('scenario')}: invalid or missing {key}={value!r}")
    return float(value)


def evaluate(run: Path, mode: str, tokens: list[str]) -> dict:
    """Reject incomplete, mismatched or corrupt runs before computing any paper delta."""
    _require(mode in CHALLENGE, f"Invalid test14-hard mode {mode!r}")
    n = len(tokens)
    _require(n in (1, 272) and all(isinstance(t, str) and t.strip() for t in tokens)
             and len(set(tokens)) == n, "Expected 1 or 272 unique test14-hard tokens")
    expected = set(tokens)
    files = list((run / "aggregator_metric").glob("*.parquet"))
    _require(len(files) == 1 and CHALLENGE[mode] in files[0].name,
             f"{run}: expected one {CHALLENGE[mode]} aggregate, found {files}")
    runner = _rows(run / "runner_report.parquet")
    aggregate = _rows(files[0])
    _require(all(row.get("succeeded") is True for row in runner), "Unsuccessful runner rows")
    _require(all(row.get("planner_name") == "flow_drive" for row in runner + aggregate),
             "Unexpected planner, expected flow_drive")
    _require(all(row.get("aggregator_type") == "weighted_average" for row in aggregate),
             "Unexpected aggregator type")

    # nuPlan also writes per-type summaries with a null log_name.
    details = [row for row in aggregate if row.get("log_name") is not None]
    final = [row for row in aggregate if row.get("scenario") == "final_score"]
    _require(len(final) == 1 and final[0].get("log_name") is None
             and final[0].get("num_scenarios") == n, "Invalid final_score row or count")
    pairs = _pairs(runner, "scenario_name", expected)
    _require(pairs == _pairs(details, "scenario", expected), "Runner and aggregate log/token mismatch")
    scores = [_value(row, "score") for row in details]
    final_score = _value(final[0], "score")
    _require(math.isclose(final_score, math.fsum(scores) / n, abs_tol=1e-7),
             "final_score differs from the scenario mean")
    score = 100 * final_score
    paper = PAPER[mode] if n == 272 else None
    return {
        "score": score,
        "paper_score": paper,
        "delta_vs_paper": score - paper if paper is not None else None,
        "matched_scenarios": n,
        "failures": 0,
        "zero_count": sum(s <= 1e-8 for s in scores),
        "submetrics": {
            label: 100 * (math.fsum(_value(row, field) for row in details) / n)
            for label, field in METRICS.items()
        },
        "pairs": pairs,
    }
