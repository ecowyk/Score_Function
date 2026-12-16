"""Native Plan-R1 IL adapter and read-only import of the completed 272-scenario pair."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

R1 = Path(__file__).resolve().parents[1] / "planr1_hard"
sys.path.insert(0, str(R1))

import r1_assets
import r1_metrics
import r1_protocol as proto
from r1_protocol import require, read

NAMES = r1_metrics.PLANNERS


def _source_digest():
    # Same relative order and exclusions as the original r1_run.preflight receipt.
    files = sorted(p for p in R1.rglob("*.py") if not p.name.startswith("test_"))
    return hashlib.sha256("".join(r1_assets.sha(p) for p in files).encode()).hexdigest()


def _yaml(path):
    import yaml
    try:
        return yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed launch config {path}") from exc


def _check_job(out, k, tokens, archived_assets):
    """Validate the actual Hydra job in addition to the launcher's JSON receipts."""
    job = _yaml(out / "launch/config.yaml")
    require(job["seed"] == proto.SEED and job["simulation_history_buffer_duration"] == 2.0
            and job["job_name"] == proto.CHALLENGE and job["run_metric"] is True
            and job["observation"]["_target_"].endswith(".TracksObservation")
            and [item["challenge_name"] for item in job["metric_aggregator"].values()] == [proto.CHALLENGE],
            f"{out}: expected original closed-loop NR protocol")
    require(sorted(job["scenario_filter"]["scenario_tokens"]) == sorted(tokens),
            f"{out}: wrong Hard tokens in launch config")
    expected = {"planr1_il": planner(out, k, archived_assets)}
    require(job["planner"] == expected, f"{out}: Plan-R1 branch, assets or K changed")


def _read_stage(folder, record, k, tokens, expected_pairs, archived_assets):
    label = f"hard_NR_K{k}"
    out = (folder / record["path"]).resolve(strict=True)
    require(out.parent == folder and out.name == record["path"] and out.name.startswith(label + "_"),
            f"Invalid archived {label} path")
    job = read(out / "protocol.json")
    require(job["label"] == label and job["seed"] == proto.SEED and job["k"] == k
            and job["assets"] == archived_assets, f"{out}: mismatched launch protocol")
    _check_job(out, k, tokens, archived_assets)
    row = r1_metrics.evaluate(out, "NR", tokens, r1_metrics.PLANNERS[int(k > 0)])
    require(row["pairs"] == expected_pairs, f"{out}: log/token pairs differ from requested cohort")
    native, counts = proto.read_audit(out / "audit", tokens, k, r1_assets.SHA256)
    checked = {name: value for name, value in row.items() if name not in ("details", "pairs")}
    checked.update(path=out.name, **counts)
    require(checked == record and read(out / "result.json") == row, f"{out}: stale result receipt")
    return out, row, native, counts


def _verified_pair(folder, tokens, expected_pairs, assets):
    """Recompute official scores and audits. Never update the source run, even on failure."""
    protocol = read(folder / "protocol.json")
    archived = protocol["assets"]
    require(protocol["seed"] == proto.SEED and protocol["challenge"] == proto.CHALLENGE
            and protocol["method"] == proto.METHOD and protocol["upstream"] == proto.UPSTREAM
            and protocol["filter_sha"] == r1_assets.sha(R1 / "r1_native/test14-hard.yaml")
            and protocol["code_sha"] == _source_digest(), f"{folder}: wrong Plan-R1 IL protocol")
    require(archived["ckpt_sha"] == assets["ckpt_sha"] == r1_assets.SHA256
            and archived["score_sha"] == assets["score_sha"], f"{folder}: wrong IL or WSD assets")
    state = read(folder / "state.json")
    require(state["state"] == "complete" and state["stage"] == "done" and not state.get("current"),
            f"{folder}: incomplete Plan-R1 run")
    jobs = {k: _read_stage(folder, state["done"][f"hard_NR_K{k}"], k, tokens, expected_pairs, archived)
            for k in (0, 20)}
    first = proto.compare_first(jobs[0][2], jobs[20][2])
    require(not first["mismatches"] and first == read(folder / "first_frame.json"),
            f"{folder}: native first-frame mismatch")
    # paired() writes a CSV, so recompute in scratch rather than touching the archive.
    with TemporaryDirectory() as tmp:
        comparison = r1_metrics.paired(jobs[0][1], jobs[20][1], Path(tmp) / "pair.csv")
    summary = dict(comparison, seed=proto.SEED, matched_scenarios=len(tokens), failures=0,
                   first_frame=first, k0_run=state["done"]["hard_NR_K0"], k20_run=state["done"]["hard_NR_K20"])
    require(comparison == state["comparison"] and summary == read(folder / "summary.json"),
            f"{folder}: stale Plan-R1 summary")
    # The user requested this specific historical pair, not any other completed seed/run.
    require(tuple(f"{comparison[key]:.4f}" for key in ("k0", "k20", "delta")) == ("72.1496", "74.6140", "2.4644")
            and (comparison["new_zero"], comparison["rescued_zero"]) == (9, 15)
            and jobs[0][3] == dict(frames=40562, skipped=0, active=0)
            and jobs[20][3] == dict(frames=40562, skipped=12564, active=27998),
            f"{folder}: different historical pair")
    return jobs


def prepare(root, score_dir):
    """Use the existing offline installation. Asset paths may change, digests may not."""
    root, score_dir = Path(root), Path(score_dir)
    candidates = [root / "PlanR1_Hard_NR/checkpoints" / r1_assets.FILENAME,
                  R1.parents[1] / "checkpoints" / r1_assets.FILENAME,
                  root / r1_assets.FILENAME, root / "Plan-R1/ckpts" / r1_assets.FILENAME]
    existing = next((p for p in candidates if p.is_file()), None)
    if existing is None:
        raise FileNotFoundError(f"Missing Plan-R1 IL pre-training.ckpt. Checked {candidates}")
    checkpoint = r1_assets.find_checkpoint(root, existing)
    require(r1_assets.sha(R1 / "r1_native/tokens_1024.pt") == proto.TOKEN_SHA,
            "Wrong Plan-R1 motion vocabulary")
    cfg = (score_dir / "config.json").resolve(strict=True)
    weights = (score_dir / "final_ema.pt").resolve(strict=True)
    return dict(checkpoint=str(checkpoint), ckpt_sha=r1_assets.SHA256, config=str(cfg), weights=str(weights),
                score_sha=[r1_assets.sha(cfg), r1_assets.sha(weights)])


def planner(out, k, assets):
    require(k in (0, 20), "Only Plan-R1 K0 and K20 are configured")
    return dict(_target_="r1_planner.PlanR1Hard", _convert_="all", assets=assets,
                steps=k, audit_dir=str(Path(out) / "audit"))


def audit(out, tokens, k):
    require(k in (0, 20), "Invalid Plan-R1 K")
    _, counts = proto.read_audit(Path(out) / "audit", tokens, k, r1_assets.SHA256)
    return counts


def compare(out0, out20, tokens):
    zero, _ = proto.read_audit(Path(out0) / "audit", tokens, 0, r1_assets.SHA256)
    twenty, _ = proto.read_audit(Path(out20) / "audit", tokens, 20, r1_assets.SHA256)
    first = proto.compare_first(zero, twenty)
    require(not first["mismatches"], f"Plan-R1 native first-frame mismatches: {first}")
    return first


def reuse(exp, cohort, assets, run=None):
    """Find both old full jobs in one verified run. Never mix attempts or launch a replacement."""
    tokens = proto.hard_tokens(cohort["filter"]["scenario_tokens"])
    parent = Path(exp) / "planr1_hard_nr"
    candidates = ([Path(run)] if run is not None else
                  sorted((p.parent for p in parent.glob("*/summary.json")), reverse=True))
    failures = []
    for path in candidates:
        try:
            folder = path.expanduser().resolve(strict=True)
            jobs = _verified_pair(folder, tokens, cohort["pairs"], assets)
            return {k: jobs[k][0] for k in (0, 20)}
        except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
            failures.append(f"{path}: {exc}")
    raise ValueError(f"Cannot verify the requested Hard NR pair 72.1496 / 74.6140 under {run or parent}. "
                     "Will not rerun it. " + " | ".join(failures))
