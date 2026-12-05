#!/usr/bin/env python3
"""Run Flow Planner + frozen S10-G K20 with near-horizon temporal ramp.

Reuses a completed Flow Planner K0 run directory (Reactive or Non-Reactive,
test14-hard or test14-random) as the exact matched reference for scenario_filter,
observation protocol, metric aggregator, and evaluation seed. Never modifies or
overwrites the reference directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Allow direct script execution without package installation.
SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
for entry in (str(CODE_ROOT), str(SCRIPT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import analyze_reactive_failures as failure_diag
import evaluate_flow_score_queue as flow_queue
import evaluate_native_score_queue as shared
from score_function.utils.temporal_weights import VALID_RAMP_MODES, validate_temporal_ramp


def make_ramp_config(
    base_cfg: dict,
    config_path: Path,
    checkpoint: Path,
    out: Path,
    keys: list[tuple[str, str]],
    score_config: Path,
    score_checkpoint: Path,
    *,
    cfg_weight: float,
    ramp_steps: int,
    ramp_mode: str,
    workers: int,
    seed: int,
) -> dict:
    validate_temporal_ramp(ramp_steps, ramp_mode, future_len=80)
    cfg = shared.execution_config(base_cfg, out, workers)
    cfg.pop("model", None)
    cfg["seed"] = int(seed)
    cfg["planner"] = {
        "flow_score": {
            "_target_": flow_queue.PLANNER_TARGET,
            "_recursive_": False,
            "_convert_": "all",
            "config_path": str(config_path),
            "checkpoint_path": str(checkpoint),
            "score_config": str(score_config),
            "score_checkpoint": str(score_checkpoint),
            "steps": 20,
            "gamma": 0.1,
            "sigma": 0.1,
            "heading_projection": True,
            "near_horizon_ramp_steps": int(ramp_steps),
            "near_horizon_ramp_mode": str(ramp_mode),
            "evaluation_seed": int(seed),
            "cfg_weight": float(cfg_weight),
            "device": "cuda",
            "native_device": "cuda",
            "audit_dir": str(out / "refinement_audit"),
        }
    }
    cfg["scenario_filter"].update(
        scenario_tokens=sorted({token for _, token in keys}),
        log_names=sorted({log for log, _ in keys}),
        num_scenarios_per_type=None,
        limit_total_scenarios=None,
        shuffle=False,
    )
    return cfg


def validate_ramp_stage(
    directory: Path,
    cfg: dict,
    keys: list[tuple[str, str]],
    expected_ramp_steps: int,
    expected_ramp_mode: str,
):
    result = flow_queue.validate_stage(directory, cfg, keys)
    for path in sorted((directory / "refinement_audit").glob("*.json")):
        audit = json.loads(path.read_text(encoding="utf-8"))
        if audit.get("near_horizon_ramp_steps") != expected_ramp_steps:
            raise ValueError(
                f"{path}: expected near_horizon_ramp_steps={expected_ramp_steps}, "
                f"found {audit.get('near_horizon_ramp_steps')}"
            )
        if audit.get("near_horizon_ramp_mode") != expected_ramp_mode:
            raise ValueError(
                f"{path}: expected near_horizon_ramp_mode={expected_ramp_mode!r}, "
                f"found {audit.get('near_horizon_ramp_mode')!r}"
            )
    return result


def infer_expected_count(reference_k0: Path) -> int:
    import pandas as pd

    cfg = shared.load_saved_config(reference_k0)
    report = pd.read_parquet(reference_k0 / cfg.get("runner_report_file", "runner_report.parquet"))
    if len(report) < 1:
        raise ValueError(f"{reference_k0}: runner_report has no rows")
    return int(len(report))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-k0",
        type=Path,
        required=True,
        help="Completed Flow Planner K0 simulation directory (exact cohort/challenge reference).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh output directory for this near-horizon ramp run.",
    )
    parser.add_argument("--ramp-steps", type=int, required=True, help="Ramp steps in [0, 80] (e.g. 5, 10, 15).")
    parser.add_argument("--ramp-mode", choices=VALID_RAMP_MODES, default="linear")
    parser.add_argument("--cfg-weight", type=float, choices=(1.0, 1.8), default=1.8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None, help="Optional override; defaults to reference K0 seed.")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    validate_temporal_ramp(args.ramp_steps, args.ramp_mode, future_len=80)
    reference_k0 = args.reference_k0.expanduser().resolve()
    out = args.output.expanduser().resolve()

    flow_code = Path(os.environ["FLOW_CODE"]).resolve()
    flow_checkpoint = Path(os.environ["FLOW_CHECKPOINT"]).resolve()
    config_path = Path(os.environ["FLOW_CONFIG"]).resolve()
    score_config = Path(os.environ["SCORE_CONFIG"]).resolve()
    score_checkpoint = Path(os.environ["SCORE_CHECKPOINT"]).resolve()
    entry = Path(os.environ["NUPLAN_DEVKIT_ROOT"]).resolve() / "nuplan/planning/script/run_simulation.py"

    expected_count = infer_expected_count(reference_k0)
    base_cfg, _, keys, k0_score = shared.read_result(reference_k0, expected_count)
    seed = int(base_cfg["seed"]) if args.seed is None else int(args.seed)
    observation_target = str(base_cfg.get("observation", {}).get("_target_", ""))
    print(
        f"REFERENCE K0: {reference_k0}\n"
        f"  scenarios={len(keys)}, K0={k0_score:.4f}, seed={seed}, observation={observation_target}\n"
        f"  ramp_steps={args.ramp_steps}, ramp_mode={args.ramp_mode}, cfg_weight={args.cfg_weight}",
        flush=True,
    )

    refined_dir = out / f"S10G_K20_ramp{args.ramp_steps}_{args.ramp_mode}"
    refined_cfg = make_ramp_config(
        base_cfg,
        config_path,
        flow_checkpoint,
        refined_dir,
        keys,
        score_config,
        score_checkpoint,
        cfg_weight=args.cfg_weight,
        ramp_steps=args.ramp_steps,
        ramp_mode=args.ramp_mode,
        workers=args.workers,
        seed=seed,
    )

    if args.dry_run:
        print(json.dumps({"output": str(refined_dir), "planner": refined_cfg["planner"]}, indent=2))
        return 0

    out.mkdir(parents=True, exist_ok=True)
    flow_queue.verify_flow_source(flow_code)
    flow_queue.load_flow_sampling(config_path, args.cfg_weight)
    flow_queue.native_preflight(config_path, flow_checkpoint, args.cfg_weight)

    # Confirm we are importing the new code root with near_horizon_ramp_steps support.
    import inspect
    from score_function.model.refinement import refine_ego

    if "near_horizon_ramp_steps" not in inspect.signature(refine_ego).parameters:
        raise RuntimeError(
            "Imported refine_ego lacks near_horizon_ramp_steps! "
            "Ensure CODE_ROOT precedes any legacy FROZEN_SCORE_CODE in PYTHONPATH."
        )

    environment = os.environ.copy()
    environment.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NODE_RANK="0",
        NUM_NODES="1",
    )
    environment.pop("NUPLAN_HYDRA_CONFIG_PATH", None)
    environment.pop("RAY_ADDRESS", None)

    if not args.skip_smoke:
        smoke_dir = out / f"K20_ramp{args.ramp_steps}_smoke"
        smoke_cfg = flow_queue.make_smoke_config(refined_cfg, smoke_dir, keys)
        smoke_env = environment.copy()
        smoke_env["CUDA_VISIBLE_DEVICES"] = environment.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        if not smoke_dir.exists():
            shared.run_simulation(smoke_cfg, smoke_dir, entry, smoke_env)
        validate_ramp_stage(smoke_dir, smoke_cfg, keys[:1], args.ramp_steps, args.ramp_mode)
        print(f"SMOKE PASS: {smoke_dir}", flush=True)

    if not refined_dir.exists():
        shared.run_simulation(refined_cfg, refined_dir, entry, environment)
    else:
        print(f"CHECK existing run: {refined_dir}", flush=True)
    _, _, _, k20_score = validate_ramp_stage(
        refined_dir, refined_cfg, keys, args.ramp_steps, args.ramp_mode
    )

    print(
        f"COMPLETE Flow S10-G K20 ramp={args.ramp_steps} ({args.ramp_mode}): "
        f"{k0_score:.4f} -> {k20_score:.4f} (Δ = {k20_score - k0_score:+.4f})",
        flush=True,
    )

    # Automatically run paired sub-metric and zero-score failure diagnosis against K0.
    base_records, base_final, base_pq = failure_diag.load_aggregator_records(reference_k0)
    ref_records, ref_final, ref_pq = failure_diag.load_aggregator_records(refined_dir)
    diag = failure_diag.analyze_paired_records(
        base_records,
        ref_records,
        label=f"Flow_ramp{args.ramp_steps}_{args.ramp_mode}",
        base_final_score_100=base_final,
        refined_final_score_100=ref_final,
    )
    diag["sources"] = {"k0_parquet": str(base_pq), "k20_parquet": str(ref_pq)}
    failure_diag.write_pair_outputs(diag, out / "diagnosis")
    print(failure_diag.render_markdown_report(diag), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
