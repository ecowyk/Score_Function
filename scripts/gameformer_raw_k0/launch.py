#!/usr/bin/env python3
"""Run GameFormer w/o refine. on the fixed nuPlan test14-hard NR cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime
from uuid import uuid4

from gf_checkpoint import BLOB, FILENAME, REVISION, ensure_checkpoint

HERE = Path(__file__).resolve().parent
CHALLENGE = "closed_loop_nonreactive_agents"
# SHA-256 of sorted newline-joined tokens, no final newline. Diffusion-Planner
# a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df, config/scenario_filter/test14-hard.yaml.
TOKEN_HASH = "7379aed686f3c0b4dc5d9f45237c1d94f79229199b1e416ea513298b76e9da0b"
SEED = 20260922


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Validate inputs and compose Hydra config without simulating")
    mode.add_argument("--smoke", action="store_true", help="Run just one fixed test14-hard scenario")
    mode.add_argument("--full", action="store_true", help="Run all 272 test14-hard scenarios")
    p.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                   help="Comma-separated physical GPU indices, e.g. 0,1,2,3")
    p.add_argument("--checkpoint", type=Path, help="Existing E20 file, bypass automatic download")
    p.add_argument("--output", type=Path, help="New run directory, must not already exist")
    p.add_argument("--reference", type=Path, help="Completed DP test14-hard NR K0 directory")
    p.add_argument("--split", type=Path, help="Official test14-hard.yaml")
    a = p.parse_args()
    if a.device == "cuda":
        if not re.fullmatch(r"[0-9]+(,[0-9]+)*", a.gpus):
            p.error("--gpus must be a comma-separated list of nonnegative indices")
        ids = [int(x) for x in a.gpus.split(",")]
        if len(ids) != len(set(ids)):
            p.error("--gpus contains duplicate indices")
        a.gpus = ",".join(map(str, ids[:1] if a.smoke else ids))
    else:
        a.gpus = ""
    return a


def configure(a):
    root = a.root.expanduser().resolve()
    def path(key, default):
        return Path(os.environ.get(key) or default).expanduser().resolve()
    devkit = path("NUPLAN_DEVKIT_ROOT", root / "nuplan-devkit")
    data = path("NUPLAN_DATA_ROOT", root / "dataset/nuplan")
    exp = path("NUPLAN_EXP_ROOT", data / "exp")
    maps = path("NUPLAN_MAPS_ROOT", data / "maps")
    dp = path("DP_CODE", root / "Diffusion-Planner")
    entry = devkit / "nuplan/planning/script/run_simulation.py"
    test = data / "nuplan-v1.1/test"
    if not test.is_dir() and (data / "nuplan-v1.1/splits/test").is_dir():
        test = data / "nuplan-v1.1/splits/test"
    split = a.split or dp / "diffusion_planner/config/scenario_filter/test14-hard.yaml"
    for item in (entry, split, HERE / "gf_planner.py", HERE / "report.py",
                 HERE / "vendor/GameFormer/predictor.py", HERE / "vendor/Planner/observation.py"):
        if not item.is_file():
            raise FileNotFoundError(item)
    if not test.is_dir() or not next(test.rglob("*.db"), None):
        raise FileNotFoundError(f"No nuPlan test .db files under {test}")
    if not maps.is_dir():
        raise FileNotFoundError(maps)
    search = [str(HERE), str(devkit)]
    sys.path[:0] = search
    os.environ.update(NUPLAN_DEVKIT_ROOT=str(devkit), NUPLAN_DATA_ROOT=str(data),
                      NUPLAN_MAPS_ROOT=str(maps), NUPLAN_EXP_ROOT=str(exp),
                      PYTHONPATH=os.pathsep.join(search), CUDA_VISIBLE_DEVICES=a.gpus,
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NODE_RANK="0", NUM_NODES="1", HYDRA_FULL_ERROR="1")
    for key in ("NUPLAN_HYDRA_CONFIG_PATH", "RAY_ADDRESS"):
        os.environ.pop(key, None)
    return entry, test.resolve(), exp, split.resolve()


def validate_tokens(tokens):
    if len(tokens) != 272 or len(set(tokens)) != 272:
        raise ValueError("Expected 272 unique test14-hard tokens")
    if hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest() != TOKEN_HASH:
        raise ValueError("Scenario set differs from the official DP test14-hard split")


def find_reference(exp, explicit):
    if explicit is not None:
        return explicit.expanduser().resolve(strict=True)
    manifest = exp / "friday_relay_1211/inputs.json"
    if manifest.exists():
        ref = Path(json.loads(manifest.read_text())["dp_hard_NR"]["k0"])
        if ref.exists():
            return ref.resolve()
        print(f"Historical K0 path unavailable: {ref}. Checking stock split tokens only.", flush=True)
    return None


def cohort(split, ref, smoke):
    from omegaconf import OmegaConf
    filt = OmegaConf.to_container(OmegaConf.load(split), resolve=False)
    tokens = filt["scenario_tokens"]
    validate_tokens(tokens)
    if (filt.get("_target_") != "nuplan.planning.scenario_builder.scenario_filter.ScenarioFilter"
            or len(filt.get("scenario_types") or []) != 14 or filt.get("timestamp_threshold_s") != 15
            or filt.get("remove_invalid_goals") is not True):
        raise ValueError("Unexpected test14-hard filter semantics")
    if ref:
        from report import read_expected
        keys = sorted(read_expected(ref))
        validate_tokens([token for _, token in keys])
    else:
        keys = [(None, token) for token in sorted(tokens)]
    if smoke:
        keys = keys[:1]
    filt.update(scenario_tokens=sorted(token for _, token in keys),
                log_names=sorted({log for log, _ in keys}) if ref else None,
                shuffle=False, limit_total_scenarios=None, num_scenarios_per_type=None)
    return filt, [{"log_name": log, "scenario_token": token} for log, token in keys]


def build_config(entry, test, out, ref, filt, checkpoint, device, gpus, smoke):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    sequential = smoke or device == "cpu"
    worker = "sequential" if sequential else "ray_distributed"
    workers = 1 if sequential else len(gpus.split(","))
    with initialize_config_dir(config_dir=str(entry.parent / "config/simulation")):
        cfg = compose(config_name="default_simulation", overrides=[
            f"+simulation={CHALLENGE}", "scenario_builder=nuplan_challenge", f"worker={worker}"])
        # Keep the challenge in the complete metric path, even with a custom
        # output directory. nuPlan filters aggregate inputs by this substring.
        cfg.output_dir = str(out)
        if CHALLENGE not in str(out):
            cfg.metric_dir = f"metrics/{CHALLENGE}"
        cfg.seed = SEED
        cfg.scenario_builder.data_root = str(test)
        cfg.scenario_builder.max_workers = workers
        cfg.verbose = True
        if not sequential:
            cfg.worker.threads_per_node = workers * 2
        job = OmegaConf.to_container(cfg, resolve=True)
        if ref and (ref / "code/hydra/config.yaml").is_file():
            saved = OmegaConf.load(ref / "code/hydra/config.yaml")
            if not saved.observation._target_.endswith(".TracksObservation"):
                raise ValueError("Historical K0 must be non-reactive")
            if Path(saved.scenario_builder.data_root).resolve() != test:
                raise ValueError("Historical K0 did not use the same test database root")
            for key in ("ego_controller", "observation", "simulation_time_controller",
                        "simulation_history_buffer_duration", "simulation_metric"):
                value = saved[key]
                if OmegaConf.is_config(value):
                    value = OmegaConf.to_container(value, resolve=True)
                if job[key] != value:
                    raise ValueError(f"Historical simulation differs in {key}; check nuPlan version")
    if (job["job_name"] != CHALLENGE or not job["observation"]["_target_"].endswith(".TracksObservation")
            or [v.get("challenge_name") for v in job["metric_aggregator"].values()] != [CHALLENGE]):
        raise ValueError("Expected the official nuPlan closed-loop nonreactive challenge")
    job.update(scenario_filter=filt, planner={"gameformer_raw": {
        "_target_": "gf_planner.GameFormerRawPlanner", "_convert_": "all",
        "checkpoint_path": str(checkpoint), "device": device, "audit_dir": str(out / "audit")}},
        number_of_gpus_allocated_per_simulation=1.0 if device == "cuda" else 0,
        number_of_cpus_allocated_per_simulation=1 if sequential else 2,
        disable_callback_parallelization=True, max_callback_workers=2,
        run_metric=True, exit_on_failure=True, distributed_mode="SINGLE_NODE",
        hydra={"run": {"dir": "${output_dir}"}, "output_subdir": "${output_dir}/code/hydra"})
    return job


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def run(command, out):
    print("Running", *command, flush=True)
    with (out / "console.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                if proc.wait():
                    raise RuntimeError(f"nuPlan exited {proc.returncode}. See {out / 'console.log'}")
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise


def main():
    a = arguments()
    entry, test, exp, split = configure(a)
    ref = find_reference(exp, a.reference)
    filt, expected = cohort(split, ref, a.smoke)
    auto_download = a.checkpoint is None
    a.checkpoint = (a.checkpoint or a.root / "checkpoints/gameformer" / FILENAME).expanduser().resolve()
    checkpoint_hash = ensure_checkpoint(a.checkpoint, download=auto_download)
    label = "smoke" if a.smoke else "full"
    tag = f"{label}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    out = (a.output or exp / "gameformer_raw" / CHALLENGE / "test14-hard" / tag).expanduser().resolve()
    job = build_config(entry, test, out, ref, filt, a.checkpoint, a.device, a.gpus, a.smoke)
    from gf_planner import GameFormerRawPlanner, load_model
    from omegaconf import OmegaConf
    import torch
    if GameFormerRawPlanner.__abstractmethods__:
        raise TypeError(f"Incomplete nuPlan planner: {GameFormerRawPlanner.__abstractmethods__}")
    load_model(str(a.checkpoint), device="cpu")
    if a.device == "cuda" and not a.check_only:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(a.gpus.split(",")):
            raise RuntimeError(f"GPU visibility mismatch for CUDA_VISIBLE_DEVICES={a.gpus}")
    print(f"CHECKED GameFormer E20, {CHALLENGE}, {len(expected)} scenarios. "
          f"Reference: {ref or split}. Checkpoint SHA-256: {checkpoint_hash}", flush=True)
    if a.check_only:
        return
    out.mkdir(parents=True, exist_ok=False)
    print(f"RUN_DIR={out}", flush=True)
    launch = out / "launch"
    launch.mkdir()
    (out / "audit").mkdir()
    OmegaConf.save(OmegaConf.create(job), launch / "config.yaml")
    write_json(out / "expected.json", expected)
    command = [sys.executable, "-u", str(entry), "--config-path", str(launch), "--config-name", "config"]
    write_json(out / "protocol.json", dict(
        mode=label, challenge=CHALLENGE, split="test14-hard", seed=SEED, device=a.device,
        gpus=a.gpus, checkpoint=str(a.checkpoint), checkpoint_sha256=checkpoint_hash,
        checkpoint_blob=BLOB, checkpoint_revision=REVISION, rule_refinement=False,
        gameformer_revision="c6f3a69b947edd0c3079e458275fc490520e8bde",
        historical_reference=str(ref) if ref else None, split_path=str(split),
        split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(), full_token_hash=TOKEN_HASH,
        expected_count=len(expected), planner="GameFormer w/o refine.", torch=str(torch.__version__),
        command=command))
    run(command, out)
    if ensure_checkpoint(a.checkpoint, download=False) != checkpoint_hash:
        raise RuntimeError("Checkpoint changed during simulation")
    subprocess.run([sys.executable, str(HERE / "report.py"), "--run-dir", str(out),
                    "--expected", str(out / "expected.json")], check=True)
    print(f"RESULT={out / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
