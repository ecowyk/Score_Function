#!/usr/bin/env python3
"""Run Flow Planner + frozen S10-G / B4096 K20 with Projected MDI or ramp options.

Supports BOTH original S10-G (epoch 529) and S10-G-B4096 (epoch 1058) final EMA
checkpoints, convex half-space progress projection (--min-progress-ratio), and
optional near-horizon ramp (--ramp-steps). Reuses a completed Flow Planner K0
directory as the exact matched cohort/challenge/seed reference.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
for entry in (str(CODE_ROOT), str(SCRIPT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import analyze_reactive_failures as failure_diag
import evaluate_flow_score_queue as flow_queue
import evaluate_native_score_queue as shared
from score_function.utils.progress_projection import validate_min_progress_ratio
from score_function.utils.speed_gate import validate_speed_gate
from score_function.utils.temporal_weights import VALID_RAMP_MODES, validate_temporal_ramp


def make_projected_config(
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
    min_progress_ratio: float,
    min_speed_mps: float,
    speed_horizon_steps: int,
    workers: int,
    seed: int,
) -> dict:
    validate_temporal_ramp(ramp_steps, ramp_mode, future_len=80)
    alpha = validate_min_progress_ratio(min_progress_ratio)
    vmin, speed_h, _ = validate_speed_gate(min_speed_mps, speed_horizon_steps, future_len=80)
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
            "min_progress_ratio": float(alpha),
            "min_speed_mps": float(vmin),
            "speed_horizon_steps": int(speed_h),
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


def check_flexible_audits(
    directory: Path,
    expected_count: int,
    *,
    expected_epoch: int,
    expected_ramp_steps: int,
    expected_ramp_mode: str,
    expected_min_progress_ratio: float,
    expected_min_speed_mps: float,
    expected_speed_horizon_steps: int,
    expected_seed: int,
) -> None:
    paths = sorted((directory / "refinement_audit").glob("*.json"))
    if len(paths) != expected_count:
        raise ValueError(
            f"{directory}: expected {expected_count} refinement audits, found {len(paths)}"
        )
    for path in paths:
        audit = json.loads(path.read_text(encoding="utf-8"))
        speed_gated = bool(audit.get("speed_gated", False))
        expected_completed = 0 if (expected_min_speed_mps > 0.0 and speed_gated) else 20
        if (
            audit.get("completed_steps") != expected_completed
            or audit.get("K") != 20
            or audit.get("gamma") != 0.1
            or audit.get("sigma_score") != 0.1
            or audit.get("epoch") != expected_epoch
            or audit.get("weight_kind") != "ema"
            or audit.get("finite") is not True
        ):
            raise ValueError(
                f"{path}: invalid K20 execution audit (expected epoch {expected_epoch}, "
                f"completed_steps {expected_completed}, speed_gated={speed_gated})"
            )
        if audit.get("native_pose_count") != 80 or audit.get("score_pose_count") != 80:
            raise ValueError(f"{path}: require native80 -> score80 Flow Planner refinement")
        if (
            audit.get("evaluation_seed") != expected_seed
            or audit.get("seed_policy") != "once_per_scenario_before_native_initialization"
        ):
            raise ValueError(f"{path}: evaluation_seed/seed_policy mismatch")
        if audit.get("near_horizon_ramp_steps") != expected_ramp_steps:
            raise ValueError(f"{path}: near_horizon_ramp_steps mismatch")
        if audit.get("near_horizon_ramp_mode") != expected_ramp_mode:
            raise ValueError(f"{path}: near_horizon_ramp_mode mismatch")
        if abs(float(audit.get("min_progress_ratio", -1.0)) - expected_min_progress_ratio) > 1e-9:
            raise ValueError(f"{path}: min_progress_ratio mismatch")
        if abs(float(audit.get("min_speed_mps", -1.0)) - expected_min_speed_mps) > 1e-9:
            raise ValueError(f"{path}: min_speed_mps mismatch")
        if audit.get("speed_horizon_steps") != expected_speed_horizon_steps:
            raise ValueError(f"{path}: speed_horizon_steps mismatch")


def validate_stage(
    directory: Path,
    cfg: dict,
    keys: list[tuple[str, str]],
    *,
    expected_epoch: int,
    expected_ramp_steps: int,
    expected_ramp_mode: str,
    expected_min_progress_ratio: float,
    expected_min_speed_mps: float,
    expected_speed_horizon_steps: int,
):
    result = shared.validate_reuse(directory, cfg, keys)
    check_flexible_audits(
        directory,
        len(keys),
        expected_epoch=expected_epoch,
        expected_ramp_steps=expected_ramp_steps,
        expected_ramp_mode=expected_ramp_mode,
        expected_min_progress_ratio=expected_min_progress_ratio,
        expected_min_speed_mps=expected_min_speed_mps,
        expected_speed_horizon_steps=expected_speed_horizon_steps,
        expected_seed=int(cfg["planner"]["flow_score"]["evaluation_seed"]),
    )
    return result


def infer_expected_count(reference_k0: Path) -> int:
    import pandas as pd

    cfg = shared.load_saved_config(reference_k0)
    report = pd.read_parquet(reference_k0 / cfg.get("runner_report_file", "runner_report.parquet"))
    if len(report) < 1:
        raise ValueError(f"{reference_k0}: runner_report has no rows")
    return int(len(report))


def read_checkpoint_epoch(score_checkpoint: Path) -> int:
    from urban_driver_score.runtime import load_cpu

    state = load_cpu(score_checkpoint)
    epoch = int(state["epoch"])
    if epoch not in (529, 1058):
        raise ValueError(f"{score_checkpoint}: expected epoch 529 or 1058, got {epoch}")
    return epoch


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
        help="Fresh output directory for this evaluation run.",
    )
    parser.add_argument("--ramp-steps", type=int, default=0, help="Optional ramp steps in [0, 80] (default 0).")
    parser.add_argument("--ramp-mode", choices=VALID_RAMP_MODES, default="linear")
    parser.add_argument(
        "--min-progress-ratio",
        type=float,
        default=0.0,
        help="Convex half-space progress floor alpha in [0, 1] (e.g. 0.9).",
    )
    parser.add_argument(
        "--min-speed-mps",
        type=float,
        default=0.0,
        help="Standstill speed gate in m/s; skip score refinement below V (e.g. 1.5).",
    )
    parser.add_argument(
        "--speed-horizon-steps",
        type=int,
        default=10,
        help="Number of 0.1s future steps used to compute planned speed (default 10 = 1.0s).",
    )
    parser.add_argument("--cfg-weight", type=float, choices=(1.0, 1.8), default=1.8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None, help="Optional override; defaults to reference K0 seed.")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    validate_temporal_ramp(args.ramp_steps, args.ramp_mode, future_len=80)
    alpha = validate_min_progress_ratio(args.min_progress_ratio)
    vmin, speed_h, _ = validate_speed_gate(args.min_speed_mps, args.speed_horizon_steps, future_len=80)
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

    tag_parts = ["S10G_K20"]
    if args.ramp_steps > 0:
        tag_parts.append(f"ramp{args.ramp_steps}_{args.ramp_mode}")
    if alpha > 0.0:
        tag_parts.append("prog" + f"{alpha:g}".replace(".", ""))
    if vmin > 0.0:
        tag_parts.append("vmin" + f"{vmin:g}".replace(".", "") + f"_h{speed_h}")
    run_tag = "_".join(tag_parts)
    refined_dir = out / run_tag

    print(
        f"REFERENCE K0: {reference_k0}\n"
        f"  scenarios={len(keys)}, K0={k0_score:.4f}, seed={seed}, observation={observation_target}\n"
        f"  score_checkpoint={score_checkpoint}\n"
        f"  min_speed_mps={vmin} (horizon={speed_h}), min_progress_ratio={alpha}, "
        f"ramp_steps={args.ramp_steps} ({args.ramp_mode}), cfg_weight={args.cfg_weight}",
        flush=True,
    )

    refined_cfg = make_projected_config(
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
        min_progress_ratio=alpha,
        min_speed_mps=vmin,
        speed_horizon_steps=speed_h,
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
    expected_epoch = read_checkpoint_epoch(score_checkpoint)

    from score_function.model.refinement import refine_ego

    sig = inspect.signature(refine_ego).parameters
    if "min_speed_mps" not in sig:
        raise RuntimeError(
            "Imported refine_ego lacks min_speed_mps! "
            "Ensure CODE_ROOT precedes any legacy code in PYTHONPATH."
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
        smoke_dir = out / f"{run_tag}_smoke"
        smoke_cfg = flow_queue.make_smoke_config(refined_cfg, smoke_dir, keys)
        smoke_env = environment.copy()
        smoke_env["CUDA_VISIBLE_DEVICES"] = environment.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        if not smoke_dir.exists():
            shared.run_simulation(smoke_cfg, smoke_dir, entry, smoke_env)
        validate_stage(
            smoke_dir,
            smoke_cfg,
            keys[:1],
            expected_epoch=expected_epoch,
            expected_ramp_steps=args.ramp_steps,
            expected_ramp_mode=args.ramp_mode,
            expected_min_progress_ratio=alpha,
            expected_min_speed_mps=vmin,
            expected_speed_horizon_steps=speed_h,
        )
        print(f"SMOKE PASS: {smoke_dir}", flush=True)

    if not refined_dir.exists():
        shared.run_simulation(refined_cfg, refined_dir, entry, environment)
    else:
        print(f"CHECK existing run: {refined_dir}", flush=True)
    _, _, _, k20_score = validate_stage(
        refined_dir,
        refined_cfg,
        keys,
        expected_epoch=expected_epoch,
        expected_ramp_steps=args.ramp_steps,
        expected_ramp_mode=args.ramp_mode,
        expected_min_progress_ratio=alpha,
        expected_min_speed_mps=vmin,
        expected_speed_horizon_steps=speed_h,
    )

    print(
        f"COMPLETE Flow {run_tag} (epoch {expected_epoch}): "
        f"{k0_score:.4f} -> {k20_score:.4f} (Δ = {k20_score - k0_score:+.4f})",
        flush=True,
    )

    base_records, base_final, base_pq = failure_diag.load_aggregator_records(reference_k0)
    ref_records, ref_final, ref_pq = failure_diag.load_aggregator_records(refined_dir)
    diag = failure_diag.analyze_paired_records(
        base_records,
        ref_records,
        label=f"Flow_{run_tag}",
        base_final_score_100=base_final,
        refined_final_score_100=ref_final,
    )
    diag["sources"] = {"k0_parquet": str(base_pq), "k20_parquet": str(ref_pq)}
    failure_diag.write_pair_outputs(diag, out / "diagnosis")
    print(failure_diag.render_markdown_report(diag), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
