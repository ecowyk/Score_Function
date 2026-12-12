#!/usr/bin/env python3
"""Friday 3-Task Auto-Relay (waits for b4096_vmin0_rest8_1210 to finish, then runs 3 clean vanilla-DSM experiments):
  Task 1: B4096-WSD cosine cooldown (5e-4 -> 1e-5, 150 ep) + full 12-cell closed-loop eval (vmin=1.5)
  Task 2: B2048-WSD cosine cooldown (5e-4 -> 1e-5, 75 ep)  + full 12-cell closed-loop eval (vmin=1.5)
  Task 3: Deep4x256 B4096 from scratch (1058 ep) + WSD (150 ep) + 12 cells on WSD final EMA.
  Legacy deep4x256_full is available only by explicit request.
"""
import argparse
import copy
from collections import deque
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
import traceback
from uuid import uuid4

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAUNCH1210_DIR = REPO / "scripts" / "launch_gate_1210"
for entry in (str(REPO), str(REPO / "scripts"), str(LAUNCH1210_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

ROOT = Path("/home/data/wyk").resolve()
EXP = (ROOT / "dataset/nuplan/exp").resolve()
OUT = (EXP / "friday_relay_1211").resolve()
WAIT_LOCK = EXP / "b4096_vmin0_rest8_1210" / "queue.lock"
TRAIN_OUT_ROOT = ROOT / "outputs/score_aligned_1004"

B4096_SRC = TRAIN_OUT_ROOT / "S10_G_batch4096_20261202/runs/S10-G-b4096/score"
B2048_SRC = TRAIN_OUT_ROOT / "G_sigma_1012_8gpu_v1/runs/S10-G/score"

EVAL_CELLS = (
    # Phase A: 8 fast test14 cells first (~2h)
    "flow_random_NR",
    "dp_random_NR",
    "dp_hard_R",
    "flow_hard_R",
    "flow_random_R",
    "flow_hard_NR",
    "dp_hard_NR",
    "dp_random_R",
    # Phase B: 4 val14 cells (1118 scenarios each) to complete 12/12
    "dp_val_NR",
    "flow_val_NR",
    "dp_val_R",
    "flow_val_R",
)
SEED = 20260922
DP_TARGET = "score_function.planner.planner.ScoreFunctionPlanner"
FLOW_RUN_TAG = "S10G_K20_vmin15_h10"
EVAL_PARAMS = dict(
    steps=20,
    gamma=0.1,
    heading_projection=True,
    min_progress_ratio=0.0,
    near_horizon_ramp_steps=0,
    near_horizon_ramp_mode="linear",
    min_speed_mps=1.5,
    speed_horizon_steps=10,
    speed_gate_mode="all",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, data):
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
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_inputs():
    for cand in (
        OUT / "inputs.json",
        EXP / "b4096_vmin0_rest8_1210/inputs.json",
        EXP / "b4096_launch_gate_1210/inputs.json",
    ):
        if cand.is_file():
            data = read_json(cand)
            if cand != OUT / "inputs.json":
                atomic_json(OUT / "inputs.json", data)
            return data
    raise FileNotFoundError("Could not find inputs.json from previous queue")


def orchestrator_status(root):
    # The server launcher appends ALL DONE even when a cell failed; require its
    # final summary as well. SUMMARY.json is overwritten in place while running.
    try:
        with (root / "orchestrator.log").open("rb") as log:
            end = log.seek(0, os.SEEK_END)
            log.seek(max(0, end - 8192))
            tail = log.read().rstrip().splitlines()
        terminal = bool(tail and re.fullmatch(rb"\[[^\]]+\] ALL DONE", tail[-1]))
        summary = read_json(root / "SUMMARY.json")
        scores = summary.get("scores") if isinstance(summary, dict) else None
    except (FileNotFoundError, json.JSONDecodeError):
        return False, "waiting for orchestrator.log and a readable SUMMARY.json"
    if not isinstance(scores, dict):
        return False, "waiting for scores in SUMMARY.json"
    keys = [f"{planner}_{split}{mode}" for planner in ("DP", "Flow")
            for split in ("hard", "random", "val") for mode in ("R", "NR")]
    missing = [k for k in keys if type(scores.get(k)) not in (int, float)
               or not 0 <= scores[k] <= 100]
    if missing:
        detail = "ALL DONE but missing scores" if terminal else "waiting for scores"
        return False, f"{detail}: {', '.join(missing)} ({12 - len(missing)}/12)"
    return terminal, "12/12 scores; " + ("ALL DONE" if terminal else "waiting for final ALL DONE")


def wait_for_previous_queue():
    root = WAIT_LOCK.parent
    if (root / "orchestrator.py").is_file():
        last_status = None
        while True:
            ready, status = orchestrator_status(root)
            if status != last_status:
                print(f"[WAIT] {root}: {status}", flush=True)
                last_status = status
            if ready:
                break
            time.sleep(60)
    else:
        print(f"[WAIT] Waiting for {WAIT_LOCK} to be released by b4096_vmin0_rest8_1210...", flush=True)
        with WAIT_LOCK.open("r") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            for key in EVAL_CELLS:
                if key.endswith("_NR") or "_val_" in key:
                    receipt = root / "cells" / key / "done.json"
                    record = read_json(receipt) if receipt.is_file() else {}
                    if record.get("state") != "complete" or record.get("key") != key:
                        raise RuntimeError(f"Previous queue released its lock with {key} incomplete: {receipt}")
    print("[WAIT] Previous queue finished; waiting 15s for Ray cleanup...", flush=True)
    time.sleep(15)


DEEP_WSD = "deep4x256_b4096_wsd"
DEFAULT_TASKS = f"b4096_wsd,b2048_wsd,{DEEP_WSD}"
LEGACY_DEEP = "deep4x256_full"
DEEP_MODEL = dict(hidden_dim=256, num_heads=8, num_blocks=4, temporal_attention=True)


def selected_tasks(value):
    return {"deep4x256_full" if name == "deep4x256" else name for name in value.split(",")}


def prepare_task_specs(num_gpus):
    specs = []
    # Task 1: B4096 WSD cosine cooldown (5e-4 -> 1e-5, 150 ep = 34,650 updates)
    b4_mb = 512 if (4096 % (num_gpus * 512) == 0) else 256
    specs.append({
        "name": "b4096_wsd",
        "title": "B4096-WSD (150ep cosine 5e-4->1e-5)",
        "src_score": B4096_SRC,
        "run_root": TRAIN_OUT_ROOT / "S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd",
        "mode": "wsd",
        "expected_epoch": 150,
        "batch_size": 4096,
        "microbatch_size": b4_mb,
        "validate_every": 5,
    })
    # Task 2: B2048 (old S10-G) WSD cosine cooldown (5e-4 -> 1e-5, 75 ep = 34,650 updates)
    b2_mb = 256 if (2048 % (num_gpus * 256) == 0) else 128
    specs.append({
        "name": "b2048_wsd",
        "title": "B2048-WSD (75ep cosine 5e-4->1e-5)",
        "src_score": B2048_SRC,
        "run_root": TRAIN_OUT_ROOT / "S10_G_b2048_wsd_20261211/runs/S10-G-b2048-wsd",
        "mode": "wsd",
        "expected_epoch": 75,
        "batch_size": 2048,
        "microbatch_size": b2_mb,
        "validate_every": 3,
    })
    # Keep the original name and output path for explicit legacy resumes.
    specs.append({
        "name": "deep4x256_full",
        "title": "S10-G-Deep4x256 (B2048, full 529ep, DP warmup)",
        "src_score": B2048_SRC,
        "run_root": TRAIN_OUT_ROOT / "S10_G_deep4x256_full_20261211/runs/S10-G-deep4x256-full",
        "mode": "deep",
        "expected_epoch": 529,
        "batch_size": 2048,
        "microbatch_size": 256,
        "validate_every": 1,
    })
    # A single relay task owns both stages. Only the cooldown enters closed loop.
    runs = TRAIN_OUT_ROOT / "S10_G_deep4x256_b4096_20261212/runs"
    main = dict(
        name="deep4x256_b4096", title="Deep4x256 B4096 (1058 ep)",
        src_score=B2048_SRC, run_root=runs / "S10-G-deep4x256-b4096",
        mode="deep", expected_epoch=1058, batch_size=4096,
        microbatch_size=256, validate_every=2,
    )
    specs.append(dict(
        name=DEEP_WSD, title="Deep4x256 B4096-WSD (150 ep)",
        src_score=main["run_root"] / "score", run_root=runs / "S10-G-deep4x256-b4096-wsd",
        mode="wsd", expected_epoch=150, batch_size=4096,
        microbatch_size=256, validate_every=5, main_stage=main,
    ))
    return specs


def validate_selection(selected, num_gpus):
    allowed = set(DEFAULT_TASKS.split(",")) | {LEGACY_DEEP}
    if not selected or not selected <= allowed:
        raise ValueError(f"Unknown or empty tasks: {sorted(selected - allowed)}")
    if {DEEP_WSD, LEGACY_DEEP} <= selected:
        raise ValueError("Select only one version of Deep Task 3")
    if {DEEP_WSD, LEGACY_DEEP} & selected and num_gpus != 8:
        raise ValueError("Deep Task 3 requires exactly 8 GPUs")


def stage_config(spec, source):
    """Plan a stage without requiring its predecessor's checkpoint during preflight."""
    cfg = copy.deepcopy(source)
    run_root = Path(spec["run_root"]).resolve()
    cfg["paths"]["run_dir"] = str(run_root)
    cfg["output"] = str(run_root)
    tr = cfg["training"]
    if spec["mode"] == "wsd":
        tr.update(
            batch_size=spec["batch_size"], microbatch_size=spec["microbatch_size"],
            max_epochs=spec["expected_epoch"], minimum_epochs=spec["expected_epoch"],
            minimum_updates=0, early_stopping=False, validate_every_epochs=spec["validate_every"],
            learning_rate=5e-4, min_learning_rate=1e-5, ema_decay=0.999, ema_warmup=False,
            warmup_epochs=0, lr_schedule="cosine_decay",
            init_from_checkpoint=str((spec["src_score"] / "last.pt").resolve()),
            seed=int(tr.get("seed", 20260924)) + 1000,
        )
        tr.pop("lr_reference_updates_per_epoch", None)
    elif spec["mode"] == "deep":
        if tr.get("init_from_checkpoint"):
            raise ValueError("Expected a from-scratch S10-G reference config")
        cfg["model"].update(DEEP_MODEL)
        if spec["batch_size"] == 4096:
            from scripts.prepare_nuplan_batch4096 import CHANGES
            tr.update(CHANGES)
            tr["microbatch_size"] = spec["microbatch_size"]
    else:
        raise ValueError(f"Unknown mode: {spec['mode']}")
    return cfg


def build_train_config(spec):
    src_score = Path(spec["src_score"])
    cfg_path = src_score / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Source config missing: {cfg_path}")
    if spec["mode"] == "wsd" and not (src_score / "last.pt").is_file():
        raise FileNotFoundError(f"Source last.pt missing for WSD: {src_score}")
    cfg = stage_config(spec, read_json(cfg_path))
    run_root = Path(spec["run_root"]).resolve()
    out_cfg = run_root / "train_config.json"
    if out_cfg.is_file():
        if read_json(out_cfg) != cfg:
            raise ValueError(f"Existing relay training config differs: {out_cfg}")
    else:
        atomic_json(out_cfg, cfg)
    return out_cfg


def check_deep_config(spec, cfg):
    """Check stage identity and batch geometry both before launch and at export."""
    tr = cfg["training"]
    wsd = spec["mode"] == "wsd"
    source = str((spec["src_score"] / "last.pt").resolve()) if wsd else None
    if (Path(cfg["output"]).resolve() != spec["run_root"].resolve()
            or any(cfg["model"].get(k) != v for k, v in DEEP_MODEL.items())
            or tr.get("sigma") != 0.1
            or tr.get("batch_size") != 4096 or tr.get("microbatch_size") != 256
            or tr.get("lr_schedule") != ("cosine_decay" if wsd else "constant_after_warmup")
            or tr.get("init_from_checkpoint") != source):
        raise ValueError(f"Wrong Deep B4096 configuration for {spec['name']}")


def check_deep_checkpoint(spec, state, saved_config):
    """Reject shallow E150 exports and runs from a different experiment or stage."""
    check_deep_config(spec, saved_config)
    if (state["config"] != saved_config or state.get("sigma_score") != 0.1
            or state.get("epoch") != spec["expected_epoch"]
            or state.get("step") != spec["expected_epoch"] * 231):
        raise ValueError(f"Wrong Deep B4096 checkpoint for {spec['name']}")


def export_final_ema(score_dir, spec=None):
    final_ema = score_dir / "final_ema.pt"
    import torch
    from score_function.utils.config import METHOD
    from score_function.utils.train_utils import atomic_write, load_tensor

    ckpt = load_tensor(score_dir / "last.pt")
    if not ckpt.get("finished"):
        raise RuntimeError(f"Training not finished in {score_dir / 'last.pt'}")
    if spec and spec["batch_size"] == 4096 and (spec["mode"] == "deep" or spec.get("main_stage")):
        check_deep_checkpoint(spec, ckpt, read_json(score_dir / "config.json"))
        info = read_json(score_dir / "model_info.json")
        if (info["world_size"], info["microbatch_per_rank"], info["gradient_accumulation"],
                info["updates_per_epoch"]) != (8, 256, 2, 231):
            raise ValueError(f"Wrong Deep training batch/budget in {score_dir}")
    history = ckpt.get("history") or []
    val_dsm = history[-1].get("val_dsm_ema") if history else None
    provenance = read_json(score_dir / "provenance.json")
    exported = {
        "schema_version": 1,
        "method": METHOD,
        "planner": ckpt["planner"],
        "ego_normalizer": ckpt["ego_normalizer"],
        "sigma_score": ckpt["sigma_score"],
        "config": ckpt["config"],
        "score_branch": ckpt["ema_branch"],
        "epoch": ckpt["epoch"],
        "step": ckpt["step"],
        "weight_kind": "ema",
        "val_dsm": val_dsm,
        "criterion": "final_epoch_ema_export",
        "cache_sha256": provenance["cache_sha256"],
    }
    if final_ema.is_file():
        existing = load_tensor(final_ema)
        weights = existing.get("score_branch", {})
        if (any(existing.get(k) != v for k, v in exported.items() if k != "score_branch")
                or weights.keys() != ckpt["ema_branch"].keys()
                or any(not torch.equal(weights[k], v) for k, v in ckpt["ema_branch"].items())):
            raise ValueError(f"Existing {final_ema} differs from completed training")
        return final_ema
    atomic_write(final_ema, exported, tensor=True)
    print(f"[EXPORT] Wrote {final_ema} (epoch={ckpt['epoch']}, step={ckpt['step']}, val_dsm_ema={val_dsm})", flush=True)
    return final_ema


def run_child(cmd, cwd, env, lock):
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, pass_fds=(lock.fileno(),), start_new_session=True)
    try:
        return proc.wait()
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        # The launcher can exit while its simulation child still holds a GPU.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        raise


def run_training(spec, gpu_str, lock):
    run_root = Path(spec["run_root"]).resolve()
    score_dir = run_root / "score"
    cfg_file = build_train_config(spec)
    status_file = score_dir / "status.json"
    if status_file.is_file() and read_json(status_file).get("state") == "complete":
        print(f"[TRAIN] Already complete: {spec['name']} ({score_dir})", flush=True)
        return score_dir / "config.json", export_final_ema(score_dir, spec)

    resume = (score_dir / "last.pt").is_file()
    py = str(ROOT / "envs/diffusion_planner/bin/python")
    cmd = [
        "bash", str(REPO / "scripts/train.sh"),
        "--python", py,
        "--gpus", gpu_str,
        "--config", str(cfg_file),
        "--root", str(ROOT),
        "--progress", "off",
    ]
    if resume:
        cmd.append("--resume")
    env = os.environ.copy()
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "RAY_ADDRESS"):
        env.pop(k, None)
    env["PYTHONPATH"] = f"{REPO}:{ROOT / 'Diffusion-Planner'}:{ROOT / 'nuplan-devkit'}"
    print(f"[TRAIN] Starting {spec['name']} (resume={resume}): {' '.join(cmd)}", flush=True)
    rc = run_child(cmd, str(REPO), env, lock)
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)
    return score_dir / "config.json", export_final_ema(score_dir, spec)


def eval_runtime(key, ids, score_cfg, score_ckpt):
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
        SCORE_CONFIG=str(score_cfg),
        SCORE_CHECKPOINT=str(score_ckpt),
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


def eval_worker(task_name, key, score_cfg_str, score_ckpt_str, attempt_str, workers):
    import evaluate_native_score_queue as shared
    from urban_driver_score.runtime import load_cpu
    import inputs1210 as assets
    from vmin0_rest8_1210.queue_vmin0 import match_simulation, output_paths_safe

    score_cfg = Path(score_cfg_str).resolve()
    score_ckpt = Path(score_ckpt_str).resolve()
    attempt = Path(attempt_str).resolve()
    row = read_json(OUT / "inputs.json")[key]
    state = load_cpu(score_ckpt)
    task = next(s for s in prepare_task_specs(workers) if s["name"] == task_name)
    if task_name == DEEP_WSD:
        check_deep_checkpoint(task, state, read_json(score_cfg))
    expected_epoch = task["expected_epoch"]
    expected_steps = expected_epoch * (231 if task["batch_size"] == 4096 else 462)
    if (state.get("epoch") != expected_epoch or state.get("step") != expected_steps
            or state.get("weight_kind") != "ema" or state.get("criterion") != "final_epoch_ema_export"):
        raise ValueError(f"{key}: wrong final EMA for {task_name}")
    family, split, kind = key.split("_")
    count = assets.COHORTS[split]
    ref = Path(row["k0"])
    base, _, keys, k0_score = shared.read_result(ref, count)
    prior, _, prior_keys, all_score = shared.read_result(Path(row["all"]), count)
    if (assets._labels(ref, base) != (family, "k0", kind)
            or assets._labels(Path(row["all"]), prior) != (family, "all", kind)
            or prior_keys != keys
            or not math.isclose(k0_score, float(row["k0_score"]), abs_tol=0.00011, rel_tol=0)
            or not math.isclose(all_score, float(row["all_score"]), abs_tol=0.00011, rel_tol=0)):
        raise ValueError(f"{key}: invalid historical cohort, planner, protocol, or score")
    match_simulation(shared, base, prior)

    is_flow = key.startswith("flow_")
    run = attempt / (FLOW_RUN_TAG if is_flow else "simulation_run")

    if is_flow:
        import evaluate_flow_reactive_ramp as flow
        p = next(iter(base["planner"].values()))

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
            base, flow_cfg, native_ckpt, run, keys, score_cfg, score_ckpt,
            cfg_weight=1.8, steps=20, gamma=0.1, sigma=0.1,
            ramp_steps=0, ramp_mode="linear", min_progress_ratio=0.0,
            min_speed_mps=1.5, speed_horizon_steps=10, speed_gate_mode="all",
            workers=workers, seed=SEED,
        )
        flow.flow_queue.verify_flow_source(Path(os.environ["FLOW_CODE"]))
        flow.flow_queue.load_flow_sampling(flow_cfg, 1.8)
        flow.flow_queue.native_preflight(flow_cfg, native_ckpt, 1.8)
        cfg.update(number_of_gpus_allocated_per_simulation=0.125,
                   number_of_cpus_allocated_per_simulation=2, max_callback_workers=4)
        cfg["scenario_builder"]["max_workers"] = min(16, workers * 2)
        cfg["worker"]["threads_per_node"] = min(120, workers * 15)
    else:
        from score_function.utils.config import load_config
        from score_function.utils.planner_utils import planner_identity
        for archived in (base, prior):
            native = next(iter(archived["planner"].values()))
            if planner_identity(load_config(native["score_config"], native.get("root"))) != state["planner"]:
                raise ValueError(f"{key}: frozen DP assets differ from the evaluated checkpoint")
        cfg = shared.execution_config(base, run, workers)
        # Keep the DP resource profile already exercised on this server.
        old_run = Path(row["v0"]) if row.get("v0") else Path(row["all"])
        rest8_receipt = WAIT_LOCK.parent / "cells" / key / "done.json"
        if rest8_receipt.is_file():
            old_run = Path(read_json(rest8_receipt)["run"])
        resources = shared.load_saved_config(old_run)
        for name in ("number_of_gpus_allocated_per_simulation", "number_of_cpus_allocated_per_simulation",
                     "max_callback_workers", "disable_callback_parallelization"):
            if name in resources:
                cfg[name] = resources[name]
        for group, name in (("scenario_builder", "max_workers"), ("worker", "threads_per_node")):
            if resources[group].get(name) is not None:
                cfg[group][name] = resources[group][name]
        planner = next(iter(cfg["planner"].values()))
        planner.update(
            EVAL_PARAMS,
            score_config=str(score_cfg),
            score_checkpoint=str(score_ckpt),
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
    if not run.exists():
        entry = Path(os.environ["NUPLAN_DEVKIT_ROOT"]) / "nuplan/planning/script/run_simulation.py"
        shared.run_simulation(cfg, run, entry, os.environ.copy())
    result = shared.validate_reuse(run, cfg, keys)
    if is_flow:
        flow.check_flexible_audits(
            run, len(keys),
            expected_epoch=expected_epoch, expected_steps=20, expected_gamma=0.1, expected_sigma=0.1,
            expected_ramp_steps=0, expected_ramp_mode="linear", expected_min_progress_ratio=0.0,
            expected_min_speed_mps=1.5, expected_speed_horizon_steps=10, expected_speed_gate_mode="all",
            expected_seed=SEED, expected_cfg_weight=1.8,
        )

    score = float(result[3])
    receipt = dict(
        state="complete",
        task=task_name,
        key=key,
        epoch=expected_epoch,
        fingerprints=dict(config_sha256=file_hash(score_cfg), checkpoint_sha256=file_hash(score_ckpt),
                          inputs_sha256=file_hash(OUT / "inputs.json")),
        score=score,
        k0_score=float(row["k0_score"]),
        old_score=float(row["old_score"]),
        b4096_v15_score=float(row["all_score"]),
        delta_vs_k0=score - float(row["k0_score"]),
        delta_vs_b4096_v15=score - float(row["all_score"]),
        run=str(run),
        k0=str(ref),
        n=len(keys),
    )
    atomic_json(attempt.parent / "done.json", receipt)
    print(
        f"[EVAL OK] {task_name}/{key}: {score:.4f} | ΔK0={receipt['delta_vs_k0']:+.4f} "
        f"| ΔB4096_v15={receipt['delta_vs_b4096_v15']:+.4f}",
        flush=True,
    )


def run_eval_cells(spec, score_cfg, score_ckpt, ids, lock):
    task_dir = OUT / "eval" / spec["name"]
    fingerprints = dict(config_sha256=file_hash(score_cfg), checkpoint_sha256=file_hash(score_ckpt),
                        inputs_sha256=file_hash(OUT / "inputs.json"))
    pending = deque((key, False) for key in EVAL_CELLS)
    failed = []
    while pending:
        key, retry = pending.popleft()
        cell_dir = task_dir / key
        done_file = cell_dir / "done.json"
        if done_file.is_file():
            record = read_json(done_file)
            if (record.get("task") != spec["name"] or record.get("key") != key
                    or record.get("state") != "complete"
                    or record.get("fingerprints") != fingerprints
                    or not Path(record["run"]).is_dir()):
                raise ValueError(f"Stale or incomplete evaluation receipt: {done_file}")
            print(f"[EVAL SKIP] {spec['name']}/{key} already complete", flush=True)
            continue
        cell_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(p for p in cell_dir.glob("attempt_*") if re.fullmatch(r"attempt_[0-9]{5}", p.name))
        num = int(existing[-1].name.rsplit("_", 1)[1]) + 1 if existing else 1
        attempt = cell_dir / f"attempt_{num:05d}"
        attempt.mkdir()
        py, env = eval_runtime(key, ids, score_cfg, score_ckpt)
        cwd = env["FLOW_CODE"] if key.startswith("flow_") else str(REPO)
        cmd = [
            str(py), "-u", str(Path(__file__).resolve()),
            "_eval_worker", spec["name"], key, str(score_cfg), str(score_ckpt), str(attempt), str(len(ids)),
        ]
        rc = run_child(cmd, cwd, env, lock)
        if rc != 0 or not done_file.is_file():
            print(f"[EVAL FAIL] {spec['name']}/{key} (rc={rc}, attempt={num})", flush=True)
            if retry:
                failed.append(key)
            else:
                pending.append((key, True))
        write_summary()
    if failed:
        raise RuntimeError(f"{spec['name']}: incomplete cells after retry: {', '.join(failed)}")


def write_summary():
    inputs = read_json(OUT / "inputs.json")
    specs = prepare_task_specs(8)
    lines = [
        "# Friday Auto-Relay Summary (`friday_relay_1211`)",
        "",
        "## 1. 训练验证曲线（`val_dsm_ema`，对照基线：旧 B2048 = `0.007152`，旧 B4096 = `0.007161`）",
        "",
        "| 任务 | 状态 | Initial EMA | Best EMA (epoch) | Latest EMA (epoch) |",
        "|---|---|---:|---|---|",
    ]
    stages = []
    for task in specs:
        if "main_stage" in task:
            stages.append(task["main_stage"])
        stages.append(task)
    for s in stages:
        sdir = Path(s["run_root"]) / "score"
        st = read_json(sdir / "status.json") if (sdir / "status.json").is_file() else {}
        stopped = sdir.parent / "backup_1212/stopped.json"
        if s["name"] == LEGACY_DEEP and stopped.is_file() and st.get("state") != "complete":
            if not st or stopped.stat().st_mtime_ns >= (sdir / "status.json").stat().st_mtime_ns:
                st["state"] = f"paused (step {read_json(stopped)['step']})"
        init_v = read_json(sdir / "initial_validation.json") if (sdir / "initial_validation.json").is_file() else {}
        hist = read_json(sdir / "history.json") if (sdir / "history.json").is_file() else []
        init_ema = f"{init_v['ema']:.6f}" if "ema" in init_v else "—"
        if hist:
            best_row = min(hist, key=lambda r: r["val_dsm_ema"])
            best_str = f"**{best_row['val_dsm_ema']:.6f}** (E{best_row['epoch']})"
            if "ema" in init_v and init_v["ema"] < best_row["val_dsm_ema"]:
                best_str = f"**{init_v['ema']:.6f}** (E0)"
            fin_str = f"{hist[-1]['val_dsm_ema']:.6f} (E{hist[-1]['epoch']})"
        else:
            best_str, fin_str = "—", "—"
        lines.append(f"| `{s['name']}` ({s['title']}) | {st.get('state', 'pending')} | {init_ema} | {best_str} | {fin_str} |")

    lines.extend([
        "",
        "## 2. 全 12 格闭环对照（均使用统一 `K=20, γ=0.1, vmin=1.5, mode=all`）",
        "",
        "| 格 | K0 | 旧 S10-G (v0) | B4096 (v1.5) | **B4096-WSD** | **B2048-WSD** | **Deep B2048 (529 ep)** | **Deep B4096-WSD (1058+150 ep)** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    task_scores = {s["name"]: {} for s in specs}
    for s in specs:
        for key in EVAL_CELLS:
            df = OUT / "eval" / s["name"] / key / "done.json"
            if df.is_file():
                task_scores[s["name"]][key] = read_json(df)

    display_order = (
        "dp_val_R", "dp_val_NR", "dp_random_R", "dp_random_NR", "dp_hard_R", "dp_hard_NR",
        "flow_val_R", "flow_val_NR", "flow_random_R", "flow_random_NR", "flow_hard_R", "flow_hard_NR",
    )
    for key in display_order:
        row = inputs[key]
        k0 = float(row["k0_score"])
        old = float(row["old_score"])
        b4 = float(row["all_score"])
        cols = [f"| `{key}` | {k0:.4f} | {old:.4f} ({old-k0:+.2f}) | {b4:.4f} ({b4-k0:+.2f})"]
        for s in specs:
            rec = task_scores[s["name"]].get(key)
            if rec is None:
                cols.append("—")
            else:
                sc = float(rec["score"])
                cols.append(f"**{sc:.4f}** ({sc-k0:+.2f})")
        lines.append(" | ".join(cols) + " |")

    lines.append("")
    for s in specs:
        recs = task_scores[s["name"]]
        if recs:
            ds = [float(r["delta_vs_k0"]) for r in recs.values()]
            ds_r = [float(r["delta_vs_k0"]) for k, r in recs.items() if k.endswith("_R")]
            ds_nr = [float(r["delta_vs_k0"]) for k, r in recs.items() if k.endswith("_NR")]
            pos = sum(1 for d in ds if d > 0)
            r_str = f"R均值 `{sum(ds_r)/len(ds_r):+.4f}` ({sum(d>0 for d in ds_r)}/{len(ds_r)})" if ds_r else "R待跑"
            nr_str = f"NR均值 `{sum(ds_nr)/len(ds_nr):+.4f}` ({sum(d>0 for d in ds_nr)}/{len(ds_nr)})" if ds_nr else "NR待跑"
            lines.append(
                f"- **`{s['name']}`** ({len(recs)}/12 完成)：正格 **{pos}/{len(recs)}**，总均值 Δ = **`{sum(ds)/len(ds):+.4f}`** | {r_str} | {nr_str}"
            )

    text = "\n".join(lines) + "\n"
    tmp = OUT / "SUMMARY.md.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, OUT / "SUMMARY.md")
    print(f"[SUMMARY] Updated {OUT / 'SUMMARY.md'}", flush=True)


def run_task(spec, gpus, ids, lock):
    if "main_stage" in spec:
        run_training(spec["main_stage"], gpus, lock)
        write_summary()
    score_cfg, score_ckpt = run_training(spec, gpus, lock)
    write_summary()
    run_eval_cells(spec, score_cfg, score_ckpt, ids, lock)
    write_summary()


def main():
    if len(sys.argv) == 8 and sys.argv[1] == "_eval_worker":
        eval_worker(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="comma-separated physical GPU IDs, e.g. 0,1,2,3,4,5,6,7")
    parser.add_argument("--no-wait", action="store_true", help="Do not wait on b4096_vmin0_rest8_1210/queue.lock")
    parser.add_argument("--tasks", default=DEFAULT_TASKS, help="Comma-separated subset of tasks")
    args = parser.parse_args()

    ids = args.gpus.split(",")
    if not all(re.fullmatch(r"0|[1-9][0-9]*", x) for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid --gpus list")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "relay.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Friday relay already running for {OUT}")

        def stopped(sig, frame):
            raise KeyboardInterrupt(f"received signal {sig}")

        signal.signal(signal.SIGTERM, stopped)
        selected = selected_tasks(args.tasks)
        validate_selection(selected, len(ids))
        available = prepare_task_specs(len(ids))
        load_inputs()
        if not args.no_wait:
            wait_for_previous_queue()

        specs = [s for s in available if s["name"] in selected]
        failed = []
        write_summary()
        for spec in specs:
            print(f"\n================ TASK: {spec['name']} ({spec['title']}) ================", flush=True)
            try:
                run_task(spec, args.gpus, ids, lock)
            except Exception as exc:
                failed.append(spec["name"])
                print(f"[ERROR] Task {spec['name']} failed: {exc}", flush=True)
                traceback.print_exc()
                write_summary()
                continue
        if failed:
            raise SystemExit(f"Relay incomplete, failed tasks: {', '.join(failed)}; see {OUT / 'SUMMARY.md'}")
        print(f"\nFRIDAY RELAY FINISHED -> {OUT / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
