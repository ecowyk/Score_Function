"""Check one GameFormer w/o refine. test14-hard NR run and print result.json.

    python report.py --run-dir RUN --expected RUN/expected.json

The manifest must contain one (smoke) or 272 (full) objects with keys
log_name and scenario_token. A null log_name means that the split provides
only a token. In both modes runner and aggregate must agree on complete pairs.
read_expected(reference) extracts the full cohort from an earlier run.
"""
import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from gf_checkpoint import BLOB

FULL = 272
PAPER = 7.08
PLANNER = "GameFormerRawPlanner"
CHALLENGE = "closed_loop_nonreactive_agents"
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


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _keys(rows, token_field, n, label, allow_null=False):
    keys = []
    for row in rows:
        log, token = row["log_name"], row[token_field]
        _require((allow_null and log is None) or (isinstance(log, str) and log.strip()),
                 f"{label}: bad log_name {log!r}")
        _require(isinstance(token, str) and token.strip(), f"{label}: bad token {token!r}")
        keys.append((log, token))
    _require(len(keys) == len(set(keys)) == n, f"{label}: need {n} unique (log, token) pairs")
    return set(keys)


def _read_run(run, n, gameformer):
    import pandas as pd

    folder = run / "aggregator_metric"
    choices = list(folder.glob("*.parquet"))
    _require(len(choices) == 1, f"{folder}: expected one aggregate, found {len(choices)}")
    path = choices[0]
    _require(CHALLENGE in path.name, f"{path}: not a closed-loop nonreactive aggregate")
    runner = pd.read_parquet(run / "runner_report.parquet")
    _require(len(runner) == n and runner.succeeded.eq(True).fillna(False).all(),
             f"{run}: need {n} successful runner rows and no failed rows")
    keys = _keys(runner.to_dict("records"), "scenario_name", n, "runner")
    frame = pd.read_parquet(path)
    detail = frame.loc[frame.log_name.notna()]
    final = frame.loc[frame.scenario.eq("final_score")]
    _require(len(final) == 1 and final.log_name.isna().all()
             and final.iloc[0].num_scenarios == n, f"{path}: missing or invalid final_score")
    actual = _keys(detail.to_dict("records"), "scenario", n, "aggregate")
    _require(actual == keys, f"{run}: runner and aggregate scenario identities differ")
    if gameformer:
        for table in (runner, detail, final):
            _require(table.planner_name.eq(PLANNER).fillna(False).all(),
                     f"{run}: mismatched planner, expected {PLANNER}")
        _require(frame.aggregator_type.eq("weighted_average").fillna(False).all(),
                 f"{path}: expected the weighted_average aggregator")
    fields = ["score"] + (list(METRICS.values()) if gameformer else [])
    data = detail[fields].astype(float)
    _require(((data >= 0) & (data <= 1)).all().all(),
             f"{path}: missing, nonfinite or invalid per-scenario metric")
    score = float(final.iloc[0].score)
    _require(0 <= score <= 1 and math.isclose(score, float(data.score.mean()), abs_tol=1e-7),
             f"{path}: invalid final_score or inconsistent scenario mean")
    return keys, 100.0 * score, data * 100.0, path


def read_expected(reference):
    """Read validated (log_name, token) pairs from a K0 run or its aggregate."""
    ref = Path(reference)
    run = ref.parent.parent if ref.is_file() else ref
    keys, _, _, path = _read_run(run, FULL, gameformer=False)
    _require(not ref.is_file() or path.resolve() == ref.resolve(), f"Wrong reference: {ref}")
    return keys


def _audit(run, n):
    files = list((run / "audit").glob("*.json"))
    _require(len(files) == n, f"Expected {n} first-frame audits, got {len(files)}")
    for path in files:
        row = json.loads(path.read_text(encoding="utf-8"))
        _require(row["planner_name"] == PLANNER and row["checkpoint_blob"] == BLOB
                 and row["rule_refinement"] is False and row["finite"] is True
                 and row["native_pose_count"] == 80 and row["state_count"] == 81,
                 f"{path}: invalid raw GameFormer audit")


def evaluate(run_dir, expected_file):
    """Return verified metrics on the 0–100 scale. Incomplete runs raise errors."""
    run = Path(run_dir)
    raw = Path(expected_file).read_bytes()
    expected = json.loads(raw)
    _require(isinstance(expected, list) and len(expected) in (1, FULL),
             "Expected a 1- or 272-scenario manifest")
    n = len(expected)
    wanted = _keys(expected, "scenario_token", n, "manifest", allow_null=True)
    actual, score, data, path = _read_run(run, n, gameformer=True)
    known = {(log, token) for log, token in wanted if log is not None}
    _require(known <= actual and Counter(t for _, t in actual - known) ==
             Counter(t for log, t in wanted if log is None),
             f"{run}: cohort does not match the expected manifest")
    _audit(run, n)
    zeros = data.score <= 1e-6
    return {
        "mode": "full" if n == FULL else "smoke",
        "split": "test14-hard", "challenge": CHALLENGE, "planner_name": PLANNER,
        "checkpoint_blob": BLOB, "aggregate": str(path), "failures": 0,
        "matched_scenarios": n, "first_frame_audits": n,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "manifest_log_token_pairs": len(known), "manifest_token_only": n - len(known),
        "score_scale": 100, "score": score,
        "paper_score": PAPER if n == FULL else None,
        "delta_vs_paper": score - PAPER if n == FULL else None,
        "submetrics": {k: float(data[v].mean()) for k, v in METRICS.items()},
        "zero_count": int(zeros.sum()),
        # Multiple factors can zero the same scenario.
        "zero_factors_overlapping": {
            k: int((zeros & (data[METRICS[k]] <= 1e-6)).sum())
            for k in ("NC", "DAC", "Prog", "DDC")
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--expected", type=Path, required=True)
    args = p.parse_args()
    result = evaluate(args.run_dir, args.expected)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.run_dir, delete=False) as out:
        out.write(payload)
    os.replace(out.name, args.run_dir / "result.json")
    print(payload, end="")
    if result["mode"] == "full":
        print(f"GameFormer w/o refine. | test14-hard NR | 272/272 | "
              f"{result['score']:.4f}/100 | paper {PAPER:.2f} | "
              f"delta {result['delta_vs_paper']:+.4f}")


if __name__ == "__main__":
    main()
