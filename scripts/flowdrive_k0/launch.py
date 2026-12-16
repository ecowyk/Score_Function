"""Reproduce unstarred FlowDrive K0 on nuPlan test14-hard, without Score or PDM."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

if __package__:
    from .fd_checkpoint import BLOB, FILENAME, REVISION, ensure_checkpoint
    from .report import CHALLENGE, evaluate
else:
    from fd_checkpoint import BLOB, FILENAME, REVISION, ensure_checkpoint
    from report import CHALLENGE, evaluate

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
SPLIT = VENDOR / "flow_drive/config/scenario_filter/test14-hard.yaml"
TOKEN_HASH = "7379aed686f3c0b4dc5d9f45237c1d94f79229199b1e416ea513298b76e9da0b"
SEED = 20260922  # nuPlan seed only. The sampler resets to 520 + frame index.


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true", help="Check code, weights and config on CPU")
    group.add_argument("--smoke", action="store_true", help="One scenario per requested mode")
    group.add_argument("--full", action="store_true", help="Skip smoke and run 272 per requested mode")
    p.add_argument("--mode", choices=("NR", "R", "both"), default="both")
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0")
    p.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    p.add_argument("--checkpoint", type=Path, help="Existing, pinned epoch-110 .pth file")
    args = p.parse_args()
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.gpus):
        p.error("--gpus needs comma-separated GPU indices")
    ids = [int(i) for i in args.gpus.split(",")]
    if len(set(ids)) != len(ids):
        p.error("Duplicate GPU index")
    args.gpus = ",".join(map(str, ids))
    return args


def configure(a):
    root = a.root.expanduser().resolve()

    def path(key, default):
        return Path(os.getenv(key) or default).expanduser().resolve()

    devkit = path("NUPLAN_DEVKIT_ROOT", root / "nuplan-devkit")
    data = path("NUPLAN_DATA_ROOT", root / "dataset/nuplan")
    exp = path("NUPLAN_EXP_ROOT", data / "exp")
    maps = path("NUPLAN_MAPS_ROOT", data / "maps")
    entry = devkit / "nuplan/planning/script/run_simulation.py"
    if not entry.is_file() or not maps.is_dir():
        raise FileNotFoundError(f"Check nuPlan entry {entry} and maps {maps}")
    db = next((d for d in (data / "nuplan-v1.1/test", data / "nuplan-v1.1/splits/test")
               if d.is_dir() and next(d.rglob("*.db"), None)), None)
    if not db:
        raise FileNotFoundError(f"No test .db under {data}/nuplan-v1.1/[splits/]test")
    paths = [str(HERE), str(VENDOR), str(devkit)]
    sys.path[:0] = paths
    os.environ.update(PYTHONPATH=os.pathsep.join(paths), NUPLAN_DEVKIT_ROOT=str(devkit),
                      NUPLAN_EXP_ROOT=str(exp), NUPLAN_DATA_ROOT=str(data), NUPLAN_MAPS_ROOT=str(maps),
                      CUDA_VISIBLE_DEVICES="" if a.check_only else a.gpus, HYDRA_FULL_ERROR="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NODE_RANK="0", NUM_NODES="1")
    for k in ("NUPLAN_HYDRA_CONFIG_PATH", "RAY_ADDRESS"):
        os.environ.pop(k, None)
    return entry, db.resolve(), exp


def validate(tokens):
    if (len(tokens) != 272 or len(set(tokens)) != 272 or
            hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest() != TOKEN_HASH):
        raise ValueError("Expected the official DP / FlowDrive set of 272 unique hard tokens")


def make_job(entry, db, out, mode, smoke, checkpoint, gpu_count):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    challenge = CHALLENGE[mode]
    filt = OmegaConf.to_container(OmegaConf.load(SPLIT), resolve=True)
    tokens = filt["scenario_tokens"]
    validate(tokens)
    if (len(filt.get("scenario_types", [])) != 14 or filt.get("timestamp_threshold_s") != 15
            or filt.get("remove_invalid_goals") is not True or filt.get("shuffle") is not False
            or filt.get("limit_total_scenarios") is not None or filt.get("num_scenarios_per_type") is not None):
        raise ValueError("Unexpected test14-hard scenario filter")
    if smoke:
        filt["scenario_tokens"] = tokens[:1]
    workers = 1 if smoke else gpu_count
    worker = "sequential" if smoke else "ray_distributed"
    with initialize_config_dir(config_dir=str(entry.parent / "config/simulation")):
        cfg = compose(config_name="default_simulation", overrides=[
            f"+simulation={challenge}", "scenario_builder=nuplan_challenge", f"worker={worker}"])
        cfg.output_dir = str(out)
        cfg.seed = SEED
        cfg.scenario_builder.data_root = str(db)
        cfg.scenario_builder.max_workers = workers
        if not smoke:
            cfg.worker.threads_per_node = 2 * workers
        job = OmegaConf.to_container(cfg, resolve=True)
    target = {"NR": ".TracksObservation", "R": ".IDMAgents"}[mode]
    if (job["job_name"] != challenge or not job["observation"]["_target_"].endswith(target)
            or [a.get("challenge_name") for a in job["metric_aggregator"].values()] != [challenge]):
        raise ValueError(f"Wrong nuPlan challenge, observation or metrics for {mode}")
    job.update(scenario_filter=filt, planner={"flow_drive": {
        "_target_": "fd_planner.FlowDriveRaw", "_convert_": "all", "post_mode": 0,
        "checkpoint": str(checkpoint), "audit_dir": str(out / "audit")}},
        number_of_gpus_allocated_per_simulation=1.0,
        number_of_cpus_allocated_per_simulation=1 if smoke else 2,
        run_metric=True, exit_on_failure=True, distributed_mode="SINGLE_NODE",
        disable_callback_parallelization=True, max_callback_workers=2,
        hydra={"run": {"dir": "${output_dir}"}, "output_subdir": "${output_dir}/code/hydra"})
    return job


def preflight(checkpoint, gpus, check_only):
    import torch
    import pyarrow.parquet
    from fd_planner import FlowDriveRaw
    from flow_drive.model.flow_drive_planner import FlowDrivePlanner
    from flow_drive.utils.train_utils import load_params

    if FlowDriveRaw.__abstractmethods__:
        raise TypeError(f"Planner API mismatch: {FlowDriveRaw.__abstractmethods__}")
    if not check_only and torch.cuda.device_count() != len(gpus.split(",")):
        raise RuntimeError(f"GPU count mismatch, requested CUDA_VISIBLE_DEVICES={gpus}")
    model = FlowDrivePlanner(load_params(), "cpu", str(checkpoint))
    sched = model.noise_scheduler
    sched.set_timesteps(8)
    if len(sched.timesteps) != 8 or len(sched.sigmas) != 9 or not torch.all(sched.sigmas.diff() < 0):
        raise ValueError("Bad Euler schedule")
    versions = {pkg: version(pkg) for pkg in ("torch", "numpy", "timm", "ray", "hydra-core", "pyarrow")}
    print(f"CHECKED encoder + decoder EMA | {sum(p.numel() for p in model.parameters())} params | {versions}")
    return versions


def audit(out, tokens):
    files = list((out / "audit").glob("*.json"))
    if {f.stem for f in files} != set(tokens):
        raise ValueError(f"{out}: incorrect first-frame coverage ({len(files)}/{len(tokens)})")
    digests = {}
    for f in files:
        row = json.loads(f.read_text())
        expected = dict(token=f.stem, seed=520, steps=8, post_mode=0, poses=40, states=41,
                        checkpoint_blob=BLOB)
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unexpected first-frame protocol in {f}")
        digest = row.get("xy_yaw_sha256", "")
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid first-frame digest in {f}")
        digests[f.stem] = digest
    return digests


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    a = arguments()
    entry, db, exp = configure(a)
    ckpt = (a.checkpoint or a.root / "checkpoints/flowdrive" / FILENAME).expanduser().resolve()
    sha = ensure_checkpoint(ckpt, download=a.checkpoint is None)
    versions = preflight(ckpt, a.gpus, a.check_only)
    modes = list(CHALLENGE) if a.mode == "both" else [a.mode]
    stages = ["smoke"] if a.smoke else ["full"] if a.full else ["smoke", "full"]
    root = exp / "flowdrive_k0" / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    jobs = []
    for stage in stages:
        for mode in modes:
            out = root / stage / CHALLENGE[mode] / "test14-hard"
            gpus = a.gpus.split(",")[0] if stage == "smoke" else a.gpus
            job = make_job(entry, db, out, mode, stage == "smoke", ckpt, len(gpus.split(",")))
            jobs.append((stage, mode, out, gpus, job))
    print("CHECKED", db, ckpt, sha, "queue:", [(s, m) for s, m, *_ in jobs])
    if a.check_only:
        return

    from omegaconf import OmegaConf
    root.mkdir(parents=True, exist_ok=False)
    write(root / "queue.json", [[s, m] for s, m, *_ in jobs])
    print(f"RUN_DIR={root}")
    summary = {}
    seen = {}
    smoke_hashes = {}
    for stage, mode, out, gpus, job in jobs:
        tokens = job["scenario_filter"]["scenario_tokens"]
        label = f"{stage}_{mode}"
        print(f"START {label} | {len(tokens)} scenarios | GPUs {gpus} | {out}")
        launch = out / "launch"
        launch.mkdir(parents=True)
        (out / "audit").mkdir()
        OmegaConf.save(OmegaConf.create(job), launch / "config.yaml")
        cmd = [sys.executable, "-u", str(entry), "--config-path", str(launch), "--config-name", "config"]
        write(out / "protocol.json", dict(
            mode=mode, stage=stage, split="test14-hard", seed=SEED, planner="flow_drive",
            post_mode=0, flow_steps=8, sampler_seed="520 + iteration", horizon_s=4,
            checkpoint=str(ckpt), checkpoint_sha256=sha, checkpoint_blob=BLOB,
            upstream=REVISION, versions=versions, gpus=gpus, tokens=tokens, command=cmd))
        with (out / "console.log").open("w") as log:
            result = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus),
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print((out / "console.log").read_text(errors="replace")[-3600:])
            raise RuntimeError(f"nuPlan exited {result.returncode}. See {out / 'console.log'}")
        if ensure_checkpoint(ckpt, download=False) != sha:
            raise ValueError("Checkpoint changed during the simulation")
        hashes = audit(out, tokens)
        result = evaluate(out, mode, tokens)
        if stage == "smoke":
            smoke_hashes[mode] = hashes
        elif mode in smoke_hashes:
            same = all(hashes[t] == digest for t, digest in smoke_hashes[mode].items())
            result["smoke_first_frame_bitwise_match"] = same
            if not same:
                print(f"WARNING {label} first frame differs bitwise from smoke. Inspect the two audit files.")
        if seen.setdefault(stage, result["pairs"]) != result["pairs"]:
            raise ValueError("NR and R do not have identical log/token pairs")
        result.update(stage=stage, mode=mode, split="test14-hard", checkpoint_sha256=sha)
        write(out / "result.json", result)
        summary[label] = {k: v for k, v in result.items() if k != "pairs"}
        write(root / "summary.json", summary)
        delta = (f" | paper {result['paper_score']:.2f} | delta {result['delta_vs_paper']:+.4f}"
                 if stage == "full" else "")
        print(f"RESULT {label} | {len(tokens)}/{len(tokens)} | {result['score']:.4f}/100{delta} | failures=0")
    print(f"COMPLETE {root / 'summary.json'}")


if __name__ == "__main__":
    main()
