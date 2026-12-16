"""Protocol checks, independent of torch, ray and nuPlan."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

SEED = 20260922
UPSTREAM = "23bc54433599002f275c18b88cf261ab5e87d775"
TOKEN_SHA = "72ad21c4c7530c48c6a7fd47355487e1b65b217ceda2db3bb0ee133466934213"
HARD = "7379aed686f3c0b4dc5d9f45237c1d94f79229199b1e416ea513298b76e9da0b"
METHOD = dict(steps=20, sigma=0.1, gamma=0.1, heading_projection=True, min_speed_mps=1.5,
              speed_horizon_steps=10, speed_gate_mode="all", near_horizon_ramp_steps=0,
              min_progress_ratio=0.0)
CHALLENGE = "closed_loop_nonreactive_agents"


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def hard_tokens(tokens):
    require(len(tokens) == len(set(tokens)) == 272
            and hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest() == HARD,
            "Not the official 272 test14-hard tokens")
    return tokens


def check_grid(times, start, size):
    require(size in (16, 80) and len(times) == size + 1 and
            all(abs(t - start - i*(8000000//size)) <= 2 for i, t in enumerate(times)),
            f"Expected anchor and {size} samples over 8 s")


def read_audit(folder, tokens, k, ckpt):
    require({f.stem for f in folder.glob("*.json")} == set(tokens), "Incomplete scenario audits")
    natives, frames, skipped = {}, 0, 0
    for token in tokens:
        row = read(folder / f"{token}.json")
        gated, n, s = row["gated"], row["frames"], row["skipped"]
        require(row["token"] == token and row["k"] == k and row["seed"] == SEED
                and row["checkpoint"] == ckpt and type(gated) is bool
                and row["executed"] == (0 if gated else k)
                and row["output_size"] == (16 if gated or not k else 80)
                and type(n) is int and type(s) is int and n > 0 and int(gated) <= s <= n-int(not gated),
                f"Invalid frame protocol for {token}")
        if k:
            require(0 <= row["speed"] < math.inf and gated == (row["speed"] < METHOD["min_speed_mps"]),
                    f"Speed gate mismatch for {token}")
        else:
            require(s == 0 and not gated and row["speed"] is None, "Modified K0")
        item = natives[token] = row["native"]
        check_grid(item["times"], item["times"][0], 16)
        require(len(item["poses"]) == 17 and all(len(p) == 3 and all(map(math.isfinite, p))
                for p in item["poses"]), "Invalid native trajectory")
        frames += n
        skipped += s
    require(len(tokens) == 1 or not k or skipped < frames, "No active K20 frames")
    return natives, dict(frames=frames, skipped=skipped, active=frames-skipped if k else 0)


def compare_first(a, b):
    require(a.keys() == b.keys(), "Different scenario tokens")
    bad = []
    max_xy = max_yaw = 0.
    for t in a:
        require(a[t]["times"] == b[t]["times"], f"Time mismatch for {t}")
        pts = list(zip(a[t]["poses"], b[t]["poses"]))
        xy = max(math.hypot(p[0]-q[0], p[1]-q[1]) for p, q in pts)
        yaw = max(abs(math.remainder(p[2]-q[2], 2*math.pi)) for p, q in pts)
        max_xy, max_yaw = max(max_xy, xy), max(max_yaw, yaw)
        if xy > 1e-5 or yaw > 1e-5:
            bad.append(t)
    return dict(mismatches=sorted(bad), max_xy_m=max_xy, max_heading_rad=max_yaw, count=len(a))


def budget(gpus, per_gpu, cpu_limit):
    require(gpus > 0 and per_gpu in (1, 2, 4, 8) and cpu_limit >= 2, "Invalid resource budget")
    threads = min(120, gpus*15, 2*gpus*per_gpu, cpu_limit)
    return dict(threads=threads, builder=min(16, 2*gpus, threads), gpu=1/per_gpu,
                concurrency=min(threads//2, gpus*per_gpu))


def build_job(entry, db, out, filt, k, assets, resources, smoke):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    require(k in (0, 20), "Unsupported K")
    tokens = hard_tokens(filt["scenario_tokens"])
    require(len(filt["scenario_types"]) == 14 and filt["timestamp_threshold_s"] == 15 and
            filt["remove_invalid_goals"] and filt["shuffle"] is False and
            filt["limit_total_scenarios"] is None and filt["num_scenarios_per_type"] is None,
            "Unexpected hard filter")
    worker = "sequential" if smoke else "ray_distributed"
    with initialize_config_dir(config_dir=str(entry.parent / "config/simulation")):
        cfg = compose(config_name="default_simulation", overrides=[
            f"+simulation={CHALLENGE}", "scenario_builder=nuplan_challenge", f"worker={worker}"])
        cfg.output_dir = str(out)
        cfg.seed = SEED
        cfg.simulation_history_buffer_duration = 2.0
        cfg.scenario_builder.data_root = str(db)
        cfg.scenario_builder.max_workers = 1 if smoke else resources["builder"]
        if not smoke:
            cfg.worker.threads_per_node = resources["threads"]
        job = OmegaConf.to_container(cfg, resolve=True)
    require(job["job_name"] == CHALLENGE and job["observation"]["_target_"].endswith(".TracksObservation")
            and [v["challenge_name"] for v in job["metric_aggregator"].values()] == [CHALLENGE],
            "Expected NR log replay with official scoring")
    planner = dict(_target_="r1_planner.PlanR1Hard", _convert_="all", assets=assets,
                   steps=k, audit_dir=str(out / "audit"))
    job.update(scenario_filter=dict(filt, scenario_tokens=tokens[:1] if smoke else tokens),
               planner={"planr1_il": planner},
               number_of_gpus_allocated_per_simulation=1.0 if smoke else resources["gpu"],
               number_of_cpus_allocated_per_simulation=1 if smoke else 2,
               run_metric=True, exit_on_failure=True, distributed_mode="SINGLE_NODE",
               disable_callback_parallelization=True, max_callback_workers=2,
               hydra={"run": {"dir": "${output_dir}"}, "output_subdir": "${output_dir}/code/hydra"})
    return job
