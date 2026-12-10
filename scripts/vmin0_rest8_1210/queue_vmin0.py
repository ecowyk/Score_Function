#!/usr/bin/env python3
"""Run the remaining 8 S10-G-B4096 (vmin=0.0) nuPlan cells to complete the 12/12 decoupled matrix."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAUNCH1210_DIR = REPO / "scripts" / "launch_gate_1210"
for entry in (str(REPO), str(REPO / "scripts"), str(LAUNCH1210_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

PHASE_1 = ("flow_random_NR", "dp_random_NR", "dp_hard_NR", "flow_hard_NR")
PHASE_2 = ("dp_val_NR", "flow_val_NR", "dp_val_R", "flow_val_R")
ORDER = PHASE_1 + PHASE_2
SEED = 20260922
DP_TARGET = "score_function.planner.planner.ScoreFunctionPlanner"
FLOW_RUN = "S10G_K20"
PARAMS = dict(
    steps=20,
    gamma=0.1,
    heading_projection=True,
    min_progress_ratio=0.0,
    near_horizon_ramp_steps=0,
    near_horizon_ramp_mode="linear",
    min_speed_mps=0.0,
    speed_horizon_steps=10,
    speed_gate_mode="all",
)
ROOT = Path("/home/data/wyk").resolve()
EXP = (ROOT / "dataset/nuplan/exp").resolve()
OUT = (EXP / "b4096_vmin0_rest8_1210").resolve()
LAUNCH_INPUTS = EXP / "b4096_launch_gate_1210" / "inputs.json"
WEIGHTS = ROOT / "outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score"
CFG = (WEIGHTS / "config.json").resolve()
CKPT = (WEIGHTS / "final_ema.pt").resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, data):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_gpus(value):
    ids = value.split(",")
    if not all(re.fullmatch(r"0|[1-9][0-9]*", item) for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("--gpus needs distinct numeric physical GPU indices, e.g. 0,1,2,3,4,5,6,7")
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader"],
        text=True,
    )
    print("nvidia-smi (index, name, used MiB, utilization)\n" + listing, flush=True)
    seen = {row.split(",", 1)[0].strip() for row in listing.splitlines()}
    if set(ids) - seen:
        raise ValueError(f"Requested GPU indices unavailable: {sorted(set(ids) - seen)}")
    return ids


def runtime(key, ids):
    flow = key.startswith("flow_")
    devkit = Path(os.environ.get("NUPLAN_DEVKIT_ROOT", ROOT / "nuplan-devkit")).resolve()
    flow_code = Path(os.environ.get("FLOW_CODE", ROOT / "Flow-Planner")).resolve()
    dp_code = Path(os.environ.get("DP_DIR", ROOT / "Diffusion-Planner")).resolve()
    data = Path(os.environ.get("NUPLAN_DATA_ROOT", ROOT / "dataset/nuplan")).resolve()
    maps = Path(os.environ.get("NUPLAN_MAPS_ROOT", data / "maps")).resolve()
    env = os.environ.copy()
    env.update(
        UD_ROOT=str(ROOT),
        FLOW_CODE=str(flow_code),
        DP_DIR=str(dp_code),
        NUPLAN_DEVKIT_ROOT=str(devkit),
        NUPLAN_DATA_ROOT=str(data),
        NUPLAN_MAPS_ROOT=str(maps),
        NUPLAN_EXP_ROOT=str(EXP),
        SCORE_CONFIG=str(CFG),
        SCORE_CHECKPOINT=str(CKPT),
        CUDA_VISIBLE_DEVICES=",".join(ids),
        HYDRA_FULL_ERROR="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NODE_RANK="0",
        NUM_NODES="1",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        str(p) for p in (REPO, REPO / "scripts", LAUNCH1210_DIR, flow_code, dp_code, devkit, ROOT / "tuplan_garage")
    )
    env.pop("NUPLAN_HYDRA_CONFIG_PATH", None)
    env.pop("RAY_ADDRESS", None)
    py = ROOT / "envs" / ("flow_planner" if flow else "diffusion_planner") / "bin/python"
    return py, env


def paths_for(attempt, key):
    return attempt / (FLOW_RUN if key.startswith("flow_") else "simulation_run")


def write_manifest():
    manifest_path = OUT / "inputs.json"
    if manifest_path.is_file():
        rows = read(manifest_path)
    elif LAUNCH_INPUTS.is_file():
        rows = read(LAUNCH_INPUTS)
        atomic(manifest_path, rows)
    else:
        import inputs1210 as assets
        rows = json.loads(json.dumps(assets.discover(), default=str, allow_nan=False))
        atomic(manifest_path, rows)

    for key in ORDER:
        if key not in rows:
            raise ValueError(f"Missing {key} in inputs.json")
        for name in ("k0", "all"):
            if not Path(rows[key][name]).is_dir():
                raise ValueError(f"{key}: missing historical directory {rows[key][name]}")

    provenance = dict(
        seed=SEED,
        parameters=PARAMS,
        epoch=1058,
        sigma=0.1,
        cfg_weight=1.8,
        config_sha256=file_hash(CFG),
        checkpoint_sha256=file_hash(CKPT),
    )
    proto_path = OUT / "protocol.json"
    if proto_path.exists():
        if read(proto_path) != provenance:
            raise ValueError(f"Protocol changed since queue creation. See {proto_path}")
    else:
        atomic(proto_path, provenance)


def validate_score_assets(shared):
    from urban_driver_score.runtime import load_cpu
    state = load_cpu(CKPT)
    if (
        state.get("weight_kind") != "ema"
        or state.get("epoch") != 1058
        or state.get("sigma_score") != 0.1
        or read(CFG)["training"]["sigma"] != 0.1
    ):
        raise ValueError("Require B4096 final EMA at epoch 1058, sigma=0.1")
    proto = read(OUT / "protocol.json")
    if any(shared.file_hash(path) != proto[key] for path, key in ((CFG, "config_sha256"), (CKPT, "checkpoint_sha256"))):
        raise ValueError("Score inputs changed after manifest creation")


def data_paths(value):
    if isinstance(value, dict):
        return {k: data_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [data_paths(v) for v in value]
    return str(Path(value).resolve()) if isinstance(value, str) and value.startswith("/") else value


def match_simulation(shared, base, prior):
    lhs = shared.evaluation_signature(base)
    rhs = shared.evaluation_signature(prior)
    for name in (
        "scenario_builder",
        "ego_controller",
        "observation",
        "simulation_time_controller",
        "simulation_history_buffer_duration",
        "simulation_metric",
        "metric_aggregator",
    ):
        if data_paths(lhs[name]) != data_paths(rhs[name]):
            raise ValueError(f"Previous all/K0 simulation {name} differs")


def output_paths_safe(cfg, run):
    fields = {
        "output_dir", "output_directory", "aggregator_save_path", "metric_file_output_path",
        "scenario_metric_paths", "metric_save_path", "metric_aggregator_save_path", "summary_output_path",
        "save_path", "metric_dir", "simulation_log_dir", "runner_report_file", "folder_name",
        "simulation_log_main_path", "aggregated_metric_folder_name",
    }

    def check(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in fields and value is not None:
                    items = value if isinstance(value, list) else [value]
                    for item in items:
                        resolved = (run / str(item)).resolve()
                        if resolved != run and run not in resolved.parents:
                            raise ValueError(f"Output path escaped fresh run: {key}={item}")
                else:
                    check(value)
        elif isinstance(node, list):
            for item in node:
                check(item)

    for key in ("callback", "main_callback", "metric_aggregator"):
        check(cfg.get(key, {}))
    check({name: cfg[name] for name in fields if name in cfg})
    if Path(cfg["output_dir"]).resolve() != run:
        raise ValueError("Unexpected simulation output_dir")


def check_dp_assets(source, previous):
    from score_function.utils.config import load_config
    from score_function.utils.planner_utils import planner_identity
    new = load_config(str(CFG), str(ROOT))
    expected = planner_identity(new)
    for p in (source, previous):
        cfg = load_config(p["score_config"], p.get("root"))
        if planner_identity(cfg) != expected:
            raise ValueError("DP native checkpoint, args, or official sources differ")
    for name in ("past_trajectory_sampling", "future_trajectory_sampling"):
        if source.get(name) != previous.get(name):
            raise ValueError(f"DP historical trajectory sampling differs: {name}")


def expected_config(shared, key, row, run, workers):
    ref = Path(row["k0"])
    cfg = shared.load_saved_config(ref)
    import pandas as pd
    count = len(pd.read_parquet(ref / cfg.get("runner_report_file", "runner_report.parquet")))
    base, _, keys, k0_score = shared.read_result(ref, count)
    if not keys or not math.isclose(k0_score, float(row["k0_score"]), abs_tol=0.00011, rel_tol=0):
        raise ValueError(f"{key}: K0 score or cohort changed")
    if len(base["planner"]) != 1:
        raise ValueError(f"{key}: unexpected planner list in K0")
    p = next(iter(base["planner"].values()))
    prior, _, prior_keys, prior_score = shared.read_result(Path(row["all"]), count)
    if prior_keys != keys or not math.isclose(prior_score, float(row["all_score"]), abs_tol=0.00011, rel_tol=0):
        raise ValueError(f"{key}: archived all cohort/score changed")
    match_simulation(shared, base, prior)
    if key.startswith("flow_"):
        import evaluate_flow_reactive_ramp as flow

        def native_asset(field, variable, default_name):
            original = Path(p[field])
            if original.is_file():
                return original.resolve()
            default = Path(os.environ["FLOW_CODE"]) / "checkpoints" / default_name
            return Path(os.environ.get(variable, default)).resolve(strict=True)

        flow_cfg = native_asset("config_path", "FLOW_CONFIG", "model_config.yaml")
        native_ckpt = native_asset("checkpoint_path", "FLOW_CHECKPOINT", "model.pth")
        flow.validate_reference_k0(base, SEED, 1.8, flow_cfg, native_ckpt, reference_dir=ref)
        os.environ.update(FLOW_CONFIG=str(flow_cfg), FLOW_CHECKPOINT=str(native_ckpt))
        cfg = flow.make_projected_config(
            base, flow_cfg, native_ckpt, run, keys, CFG, CKPT,
            cfg_weight=1.8, steps=20, gamma=0.1, sigma=0.1,
            ramp_steps=0, ramp_mode="linear", min_progress_ratio=0.0,
            min_speed_mps=0.0, speed_horizon_steps=10, speed_gate_mode="all",
            workers=workers, seed=SEED,
        )
    else:
        raw = read(p["score_config"])
        k0_steps = p.get("steps") if p.get("steps") is not None else raw["refinement"]["steps"]
        if p.get("_target_") != DP_TARGET or type(k0_steps) is not int or k0_steps != 0:
            raise ValueError(f"{key}: unexpected DP K0 target/steps")
        check_dp_assets(p, next(iter(prior["planner"].values())))
        seed = p.get("reference_seed")
        if (raw.get("reference_seed") if seed is None else seed) != SEED:
            raise ValueError(f"{key}: DP K0 reference_seed mismatch")
        cfg = shared.execution_config(base, run, workers)
        planner = next(iter(cfg["planner"].values()))
        planner.update(
            PARAMS,
            score_config=str(CFG),
            score_checkpoint=str(CKPT),
            reference_seed=SEED,
            root=str(ROOT),
            device="cuda",
            trace_dir=None,
        )
        cfg["scenario_filter"].update(
            scenario_tokens=sorted({t for _, t in keys}),
            log_names=sorted({log for log, _ in keys}),
            shuffle=False,
            num_scenarios_per_type=None,
            limit_total_scenarios=None,
        )
    output_paths_safe(cfg, run)
    return cfg, keys


def worker(key, attempt, action, workers):
    import evaluate_native_score_queue as shared
    row = read(OUT / "inputs.json")[key]
    cell = OUT / "cells" / key
    if attempt.parent.resolve() != cell.resolve() or not re.fullmatch(r"attempt_[0-9]{5,}", attempt.name):
        raise ValueError("Invalid attempt location")
    if read(attempt / "attempt.json")["protocol_sha256"] != file_hash(OUT / "protocol.json"):
        raise ValueError("Attempt protocol differs from this queue")
    run = paths_for(attempt, key)
    validate_score_assets(shared)
    cfg, keys = expected_config(shared, key, row, run, workers)
    is_flow = key.startswith("flow_")
    if action == "launch":
        if run.exists():
            raise FileExistsError(f"Only a fresh attempt may launch {run}")
        if is_flow:
            import evaluate_flow_reactive_ramp as flow
            rc = flow.main([
                "--reference-k0", str(row["k0"]),
                "--output", str(attempt),
                "--cfg-weight", "1.8",
                "--seed", str(SEED),
                "--steps", "20",
                "--gamma", "0.1",
                "--sigma", "0.1",
                "--min-speed-mps", "0.0",
                "--speed-horizon-steps", "10",
                "--speed-gate-mode", "all",
                "--workers", str(workers),
            ])
            if rc:
                raise RuntimeError(f"Flow runner returned {rc}")
        else:
            entry = Path(os.environ["NUPLAN_DEVKIT_ROOT"]) / "nuplan/planning/script/run_simulation.py"
            shared.run_simulation(cfg, run, entry, os.environ.copy())
    result = shared.validate_reuse(run, cfg, keys)
    if is_flow:
        import evaluate_flow_reactive_ramp as flow
        flow.check_flexible_audits(
            run, len(keys),
            expected_epoch=1058, expected_steps=20, expected_gamma=0.1, expected_sigma=0.1,
            expected_ramp_steps=0, expected_ramp_mode="linear", expected_min_progress_ratio=0.0,
            expected_min_speed_mps=0.0, expected_speed_horizon_steps=10, expected_speed_gate_mode="all",
            expected_seed=SEED, expected_cfg_weight=1.8,
        )
    score = result[3]
    receipt = dict(
        state="complete",
        phase="1" if key in PHASE_1 else "2",
        key=key,
        score=score,
        k0_score=row["k0_score"],
        all_score=row["all_score"],
        old_score=row["old_score"],
        delta_vs_k0=score - row["k0_score"],
        delta_vs_old=score - row["old_score"],
        delta_vs_all=score - row["all_score"],
        run=str(run),
        k0=row["k0"],
        all=row["all"],
        n=len(keys),
        cohort_sha256=hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest(),
        protocol_sha256=file_hash(OUT / "protocol.json"),
        native_seed=SEED,
        hydra_seed=cfg["seed"],
    )
    target = cell / "done.json"
    if not target.exists():
        atomic(target, receipt)
    elif read(target) != receipt:
        raise ValueError(f"Verified data differ from saved receipt {target}")
    print(
        f"VERIFIED {key}: {score:.4f} | ΔK0={receipt['delta_vs_k0']:+.4f} "
        f"| Δold={receipt['delta_vs_old']:+.4f} | Δv15={receipt['delta_vs_all']:+.4f}",
        flush=True,
    )


def subprocess_for(key, attempt, action, ids, lock):
    py, env = runtime(key, ids)
    cwd = env["FLOW_CODE"] if key.startswith("flow_") else str(REPO)
    cmd = [str(py), "-u", str(Path(__file__).resolve()), "_worker", key, str(attempt), action, str(len(ids))]
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, pass_fds=(lock.fileno(),), start_new_session=True)
    try:
        return proc.wait()
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        raise


def run_cell(key, ids, lock):
    cell = OUT / "cells" / key
    cell.mkdir(parents=True, exist_ok=True)
    done = cell / "done.json"
    if done.is_file():
        attempt = Path(read(done)["run"]).parent
        if subprocess_for(key, attempt, "validate", ids, lock):
            raise ValueError(f"{key}: recorded completion failed validation at {cell}")
        print(f"SKIP (already verified): {key}", flush=True)
        return
    attempts = sorted(p for p in cell.glob("attempt_*") if re.fullmatch(r"attempt_[0-9]{5,}", p.name))
    if attempts and (attempts[-1] / "attempt.json").is_file() and paths_for(attempts[-1], key).is_dir():
        if subprocess_for(key, attempts[-1], "validate", ids, lock) == 0:
            return
        print(f"Preserved incomplete attempt {attempts[-1]}", flush=True)
    num = int(attempts[-1].name.rsplit("_", 1)[1]) + 1 if attempts else 1
    attempt = cell / f"attempt_{num:05d}"
    attempt.mkdir()
    atomic(
        attempt / "attempt.json",
        dict(started_unix=time.time(), gpus=ids, protocol_sha256=file_hash(OUT / "protocol.json")),
    )
    code = subprocess_for(key, attempt, "launch", ids, lock)
    if code:
        raise RuntimeError(f"{key} exited {code}. Artifacts preserved at {attempt}.")


def run_summary():
    try:
        subprocess.run(
            [sys.executable, str(HERE / "summary_vmin0.py"), "--out", str(OUT)],
            check=False,
        )
    except Exception as exc:
        print(f"[WARN] summary update failed (non-fatal): {exc}", flush=True)


def main():
    if len(sys.argv) == 6 and sys.argv[1] == "_worker":
        worker(sys.argv[2], Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="comma-separated physical GPU indices")
    parser.add_argument("--phase", choices=("1", "all"), default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Queue is already running for {OUT}")

        def stopped(sig, frame):
            raise KeyboardInterrupt(f"received signal {sig}")

        signal.signal(signal.SIGTERM, stopped)
        ids = checked_gpus(args.gpus)
        _, historical = runtime("dp_hard_NR", ids)
        for name in ("NUPLAN_EXP_ROOT", "NUPLAN_DATA_ROOT", "NUPLAN_MAPS_ROOT", "NUPLAN_DEVKIT_ROOT", "DP_DIR"):
            os.environ[name] = historical[name]
        write_manifest()
        targets = PHASE_1 if args.phase == "1" else ORDER
        for idx, key in enumerate(targets, 1):
            phase_tag = "1" if key in PHASE_1 else "2"
            print(f"\n=== [{idx}/{len(targets)}] Phase {phase_tag} :: {key} ===", flush=True)
            run_cell(key, ids, lock)
            run_summary()
        print(f"\nALL DONE ({args.phase}) -> {OUT}/SUMMARY.md", flush=True)


if __name__ == "__main__":
    main()
