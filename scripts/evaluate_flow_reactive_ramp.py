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
import math
import os
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
for entry in (str(CODE_ROOT), str(SCRIPT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import analyze_reactive_failures as failure_diag
import evaluate_flow_score_queue as flow_queue
import evaluate_native_score_queue as shared
from score_function.utils.progress_projection import validate_min_progress_ratio
from score_function.utils.speed_gate import (
    VALID_SPEED_GATE_MODES,
    should_gate_speed,
    validate_speed_gate,
    validate_speed_gate_mode,
)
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
    steps: int,
    gamma: float,
    sigma: float,
    ramp_steps: int,
    ramp_mode: str,
    min_progress_ratio: float,
    min_speed_mps: float,
    speed_horizon_steps: int,
    speed_gate_mode: str = "all",
    workers: int,
    seed: int,
) -> dict:
    validate_temporal_ramp(ramp_steps, ramp_mode, future_len=80)
    alpha = validate_min_progress_ratio(min_progress_ratio)
    vmin, speed_h, _ = validate_speed_gate(min_speed_mps, speed_horizon_steps, future_len=80)
    gate_mode = validate_speed_gate_mode(
        speed_gate_mode, speed_horizon_steps=speed_h, future_len=80
    )
    if steps < 1 or not math.isfinite(gamma) or gamma <= 0.0 or not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"Invalid refinement params: steps={steps}, gamma={gamma}, sigma={sigma}")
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
            "steps": int(steps),
            "gamma": float(gamma),
            "sigma": float(sigma),
            "heading_projection": True,
            "near_horizon_ramp_steps": int(ramp_steps),
            "near_horizon_ramp_mode": str(ramp_mode),
            "min_progress_ratio": float(alpha),
            "min_speed_mps": float(vmin),
            "speed_horizon_steps": int(speed_h),
            "speed_gate_mode": str(gate_mode),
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


def reference_asset_hashes(reference_dir):
    """Read native asset hashes only from a queue receipt tied to this exact K0 output."""
    if reference_dir is None:
        return {}
    directory = Path(reference_dir).resolve()
    if directory.parent.name != flow_queue.VARIANT:
        return {}
    if directory.name == "raw":
        path = directory.parent.parent / "protocol.json"
        if path.is_file():
            receipt = json.loads(path.read_text())
            if receipt.get("variant") != flow_queue.VARIANT or receipt.get("flow_commit") != flow_queue.FLOW_COMMIT:
                raise ValueError(f"{path}: unexpected native Flow protocol")
            return receipt["hashes"]
    if directory.name == "native":
        path = directory.parent.parent.parent / "plan.json"
        if path.is_file():
            plan = json.loads(path.read_text())
            for job in plan.get("jobs", []):
                if (job.get("variant") == flow_queue.VARIANT and job.get("K") == 0
                        and job.get("output") == str(directory)):
                    return plan["inputs"]
    return {}


def validate_reference_k0(base_cfg, requested_seed, cfg_weight, config_path, checkpoint_path, reference_dir=None):
    """Require the same native Flow sampler, assets and per-scenario seed for both arms."""
    planners = base_cfg.get("planner")
    if not isinstance(planners, dict) or len(planners) != 1:
        raise ValueError("The paired reference must contain exactly one Flow K0 planner")
    planner = next(iter(planners.values()))
    targets = (flow_queue.PLANNER_TARGET, "flow_score_cfg18.planner.FlowScorePlanner")
    if not isinstance(planner, dict) or planner.get("_target_") not in targets:
        raise ValueError("The reference must use a verified Flow K0 wrapper with per-scenario seeding")
    # Constructor defaults apply to archived Hydra configs that omitted optional fields.
    steps = planner.get("steps", 0)
    if type(steps) is not int or steps != 0:
        raise ValueError("The reference Flow planner must have steps=0")
    seed = base_cfg.get("seed")
    native_seed = planner.get("evaluation_seed", 0)
    if (type(seed) is not int or type(native_seed) is not int or not 0 <= seed < 2**32
            or native_seed != seed or requested_seed not in (None, seed)):
        raise ValueError("The driver seed, native Flow evaluation_seed and requested seed must match")
    native_weight = planner.get("cfg_weight", 1.0)
    if type(native_weight) not in (int, float) or native_weight != cfg_weight:
        raise ValueError(f"Reference Flow cfg_weight={native_weight} differs from requested {cfg_weight}")
    if planner.get("native_device", "cuda") != "cuda":
        raise ValueError("The paired CUDA evaluation requires a CUDA native Flow reference")
    asset_hashes = reference_asset_hashes(reference_dir)
    for key, requested in (("config_path", config_path), ("checkpoint_path", checkpoint_path)):
        raw = planner.get(key)
        if not isinstance(raw, str) or not Path(raw).is_absolute():
            raise ValueError(f"Missing resolved reference Flow {key}")
        original = Path(raw).resolve()
        current = Path(requested).resolve()
        recorded_hash = asset_hashes.get(raw)
        if recorded_hash is None and original != current and original.is_file():
            recorded_hash = shared.file_hash(original)
        if not current.is_file() or (recorded_hash is None and original != current):
            raise ValueError(f"Cannot verify paired native Flow {key}: {original} / {current}")
        if recorded_hash is not None and shared.file_hash(current) != recorded_hash:
            raise ValueError(f"Reference and requested native Flow {key} differ: {original} / {current}")
    return seed


def audit_speed(audit, key, path):
    values = audit.get(key)
    if (not isinstance(values, list) or len(values) != 1 or type(values[0]) not in (float, int)
            or not math.isfinite(values[0]) or values[0] < 0):
        raise ValueError(f"{path}: expected one finite nonnegative speed in {key}")
    return float(values[0])


def check_flexible_audits(
    directory: Path,
    expected_count: int,
    *,
    expected_epoch: int,
    expected_steps: int,
    expected_gamma: float,
    expected_sigma: float,
    expected_ramp_steps: int,
    expected_ramp_mode: str,
    expected_min_progress_ratio: float,
    expected_min_speed_mps: float,
    expected_speed_horizon_steps: int,
    expected_speed_gate_mode: str = "all",
    expected_seed: int,
    expected_cfg_weight: float | None = None,
) -> None:
    paths = sorted((directory / "refinement_audit").glob("*.json"))
    if len(paths) != expected_count:
        raise ValueError(
            f"{directory}: expected {expected_count} refinement audits, found {len(paths)}"
        )
    for path in paths:
        audit = json.loads(path.read_text(encoding="utf-8"))
        if expected_cfg_weight is not None:
            weights = (audit.get("cfg_weight"), audit.get("effective_cfg_weight"))
            if audit.get("use_cfg") is not True or any(
                type(value) not in (int, float) or value != expected_cfg_weight for value in weights
            ):
                raise ValueError(f"{path}: Flow sampler CFG disagrees with requested weight {expected_cfg_weight}")
        speed_gated = False
        if expected_min_speed_mps > 0.0:
            near = audit_speed(audit, "initial_planned_speed_mps", path)
            if expected_speed_gate_mode == "launch_only":
                next_speed = audit_speed(audit, "initial_next_speed_mps", path)
                speed_gated = should_gate_speed(near, next_speed, expected_min_speed_mps, "launch_only")
            else:
                # Flow feeds float32 waypoints into the historical tensor comparison.
                speed_gated = near < float(np.float32(expected_min_speed_mps))
        if audit.get("speed_gated") is not speed_gated:
            raise ValueError(f"{path}: speed_gated disagrees with the planned speeds and gate mode")
        expected_completed = 0 if speed_gated else expected_steps
        if (
            audit.get("completed_steps") != expected_completed
            or audit.get("K") != expected_steps
            or not math.isclose(float(audit.get("gamma", -1.0)), expected_gamma, rel_tol=0, abs_tol=1e-9)
            or not math.isclose(float(audit.get("sigma_score", -1.0)), expected_sigma, rel_tol=0, abs_tol=1e-9)
            or audit.get("epoch") != expected_epoch
            or audit.get("weight_kind") != "ema"
            or audit.get("finite") is not True
        ):
            raise ValueError(
                f"{path}: invalid K{expected_steps} execution audit (expected epoch {expected_epoch}, "
                f"sigma {expected_sigma}, gamma {expected_gamma}, completed_steps {expected_completed}, "
                f"speed_gated={speed_gated})"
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
        if not math.isclose(float(audit.get("min_progress_ratio", -1.0)), expected_min_progress_ratio,
                            rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{path}: min_progress_ratio mismatch")
        if not math.isclose(float(audit.get("min_speed_mps", -1.0)), expected_min_speed_mps,
                            rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{path}: min_speed_mps mismatch")
        if audit.get("speed_horizon_steps") != expected_speed_horizon_steps:
            raise ValueError(f"{path}: speed_horizon_steps mismatch")
        if audit.get("speed_gate_mode", "all") != expected_speed_gate_mode:
            raise ValueError(f"{path}: speed_gate_mode mismatch")


def validate_stage(
    directory: Path,
    cfg: dict,
    keys: list[tuple[str, str]],
    *,
    expected_epoch: int,
    expected_steps: int,
    expected_gamma: float,
    expected_sigma: float,
    expected_ramp_steps: int,
    expected_ramp_mode: str,
    expected_min_progress_ratio: float,
    expected_min_speed_mps: float,
    expected_speed_horizon_steps: int,
    expected_speed_gate_mode: str = "all",
):
    result = shared.validate_reuse(directory, cfg, keys)
    check_flexible_audits(
        directory,
        len(keys),
        expected_epoch=expected_epoch,
        expected_steps=expected_steps,
        expected_gamma=expected_gamma,
        expected_sigma=expected_sigma,
        expected_ramp_steps=expected_ramp_steps,
        expected_ramp_mode=expected_ramp_mode,
        expected_min_progress_ratio=expected_min_progress_ratio,
        expected_min_speed_mps=expected_min_speed_mps,
        expected_speed_horizon_steps=expected_speed_horizon_steps,
        expected_speed_gate_mode=expected_speed_gate_mode,
        expected_seed=int(cfg["planner"]["flow_score"]["evaluation_seed"]),
        expected_cfg_weight=float(cfg["planner"]["flow_score"]["cfg_weight"]),
    )
    return result


def infer_expected_count(reference_k0: Path) -> int:
    import pandas as pd

    cfg = shared.load_saved_config(reference_k0)
    report = pd.read_parquet(reference_k0 / cfg.get("runner_report_file", "runner_report.parquet"))
    if len(report) < 1:
        raise ValueError(f"{reference_k0}: runner_report has no rows")
    return int(len(report))


def read_checkpoint_meta(score_checkpoint: Path, score_config: Path) -> tuple[int, float]:
    from score_function.utils.config import load_config
    from urban_driver_score.runtime import load_cpu

    cfg = load_config(score_config)
    state = load_cpu(score_checkpoint)
    epoch = int(state["epoch"])
    if epoch not in (529, 1058):
        raise ValueError(f"{score_checkpoint}: expected epoch 529 or 1058, got {epoch}")
    sigma_score = float(state["sigma_score"])
    sigma_cfg = float(cfg["training"]["sigma"])
    if not math.isfinite(sigma_score) or sigma_score <= 0.0 or abs(sigma_score - sigma_cfg) > 1e-12:
        raise ValueError(
            f"{score_checkpoint}: sigma mismatch/invalid (state={sigma_score}, cfg={sigma_cfg})"
        )
    return epoch, sigma_score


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
    parser.add_argument("--steps", type=int, default=20, help="Score refinement steps K (default 20).")
    parser.add_argument("--gamma", type=float, default=0.1, help="Refinement step factor gamma (default 0.1).")
    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="Optional explicit sigma override check; defaults to reading sigma_score from checkpoint/config.",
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
    parser.add_argument(
        "--speed-gate-mode",
        choices=VALID_SPEED_GATE_MODES,
        default="all",
        help="Speed gate mode: 'all' (gate any v_near < vmin) or 'launch_only' (skip only non-braking low-speed launch: v_near < vmin and v_next >= v_near).",
    )
    parser.add_argument("--cfg-weight", type=float, choices=(1.0, 1.8), default=1.8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None, help="Optional check that the paired K0 uses this seed.")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    validate_temporal_ramp(args.ramp_steps, args.ramp_mode, future_len=80)
    alpha = validate_min_progress_ratio(args.min_progress_ratio)
    vmin, speed_h, _ = validate_speed_gate(args.min_speed_mps, args.speed_horizon_steps, future_len=80)
    gate_mode = validate_speed_gate_mode(
        args.speed_gate_mode, speed_horizon_steps=speed_h, future_len=80
    )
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
    seed = validate_reference_k0(base_cfg, args.seed, args.cfg_weight, config_path, flow_checkpoint, reference_k0)
    observation_target = str(base_cfg.get("observation", {}).get("_target_", ""))

    score_cfg_json = json.loads(score_config.read_text(encoding="utf-8"))
    sigma_val = float(score_cfg_json["training"]["sigma"])
    if args.sigma is not None and abs(float(args.sigma) - sigma_val) > 1e-12:
        raise ValueError(f"--sigma={args.sigma} disagrees with score_config training.sigma={sigma_val}")

    sigma_prefix = (
        "S10G"
        if abs(sigma_val - 0.1) <= 1e-9
        else "S05G"
        if abs(sigma_val - 0.05) <= 1e-9
        else f"S{sigma_val:g}G".replace(".", "")
    )
    tag_parts = [f"{sigma_prefix}_K{args.steps}"]
    if abs(args.gamma - 0.1) > 1e-9:
        tag_parts.append("g" + f"{args.gamma:g}".replace(".", ""))
    if args.ramp_steps > 0:
        tag_parts.append(f"ramp{args.ramp_steps}_{args.ramp_mode}")
    if alpha > 0.0:
        tag_parts.append("prog" + f"{alpha:g}".replace(".", ""))
    if vmin > 0.0:
        tag_parts.append("vmin" + f"{vmin:g}".replace(".", "") + f"_h{speed_h}")
        if gate_mode == "launch_only":
            tag_parts.append("launch")
    run_tag = "_".join(tag_parts)
    refined_dir = out / run_tag

    print(
        f"REFERENCE K0: {reference_k0}\n"
        f"  scenarios={len(keys)}, K0={k0_score:.4f}, seed={seed}, observation={observation_target}\n"
        f"  score_checkpoint={score_checkpoint}\n"
        f"  steps={args.steps}, gamma={args.gamma}, sigma={sigma_val}, "
        f"min_speed_mps={vmin} (horizon={speed_h}, mode={gate_mode}), min_progress_ratio={alpha}, "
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
        steps=args.steps,
        gamma=args.gamma,
        sigma=sigma_val,
        ramp_steps=args.ramp_steps,
        ramp_mode=args.ramp_mode,
        min_progress_ratio=alpha,
        min_speed_mps=vmin,
        speed_horizon_steps=speed_h,
        speed_gate_mode=gate_mode,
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
    expected_epoch, ckpt_sigma = read_checkpoint_meta(score_checkpoint, score_config)
    if abs(ckpt_sigma - sigma_val) > 1e-12:
        raise ValueError(f"Checkpoint sigma {ckpt_sigma} != config sigma {sigma_val}")

    from score_function.model.refinement import refine_ego

    sig = inspect.signature(refine_ego).parameters
    if "speed_gate_mode" not in sig:
        raise RuntimeError(
            "Imported refine_ego lacks speed_gate_mode! "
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
            expected_steps=args.steps,
            expected_gamma=args.gamma,
            expected_sigma=sigma_val,
            expected_ramp_steps=args.ramp_steps,
            expected_ramp_mode=args.ramp_mode,
            expected_min_progress_ratio=alpha,
            expected_min_speed_mps=vmin,
            expected_speed_horizon_steps=speed_h,
            expected_speed_gate_mode=gate_mode,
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
        expected_steps=args.steps,
        expected_gamma=args.gamma,
        expected_sigma=sigma_val,
        expected_ramp_steps=args.ramp_steps,
        expected_ramp_mode=args.ramp_mode,
        expected_min_progress_ratio=alpha,
        expected_min_speed_mps=vmin,
        expected_speed_horizon_steps=speed_h,
        expected_speed_gate_mode=gate_mode,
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
