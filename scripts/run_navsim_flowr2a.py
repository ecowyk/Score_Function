"""One machine, one run directory. See docs/navsim_flowr2a_r2m.md."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from score_function.navsim_flowr2a import assets

PACKAGE = "score_function.navsim_flowr2a."


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run", "eval", "status"])
    parser.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    for key in (
        "output",
        "data-root",
        "exp-root",
        "metric-cache",
        "flow-root",
        "checkpoint",
        "python",
        "cache-python",
        "eval-devkit",
        "dd-starts",
        "trajdiff-starts",
    ):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--gpus", type=int, default=8, choices=[1, 2, 4, 8])
    parser.add_argument("--batch-size", type=int, default=16, help="Feature extraction batch per GPU")
    parser.add_argument("--io-threads", type=int, default=4, help="Sensor readers per GPU")
    parser.add_argument("--offline", action="store_true", help="Require local FlowR2A and Stage 2 checkpoint")
    parser.add_argument("--native-check", action="store_true", help="Also compare upstream decoder inputs")
    parser.add_argument("--train-only", action="store_true", help="Skip K0 preflight and paired evaluation")
    a = parser.parse_args(argv)
    if min(a.batch_size, a.io_threads) < 1 or (a.train_only and a.action == "eval"):
        parser.error("Use positive cache sizes and omit --train-only for eval")
    # Keep venv executable symlinks intact.
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().absolute())
    a.data_root = a.data_root or a.root / "dataset/navsim"
    a.exp_root = a.exp_root or a.data_root / "exp"
    a.output = a.output or a.exp_root / "flowr2a_r2m_b512_e100"
    if a.action == "status":
        return a
    a.flow_root = a.flow_root or a.root / "FlowR2A"
    a.checkpoint = a.checkpoint or a.flow_root / "ckpts/flowr2a_s2.ckpt"
    a.metric_cache = a.metric_cache or a.exp_root / "metric_cache"
    if not a.eval_devkit:
        a.eval_devkit = a.root / "ChainFlow-VLA"
        if not a.eval_devkit.exists() and (a.root / "DiffusionDrive").exists():
            a.eval_devkit = a.root / "DiffusionDrive"
    historical = a.root / "envs/chainflow/bin/python"
    a.python = a.python or (historical if historical.is_file() else Path(sys.executable))
    a.cache_python = a.cache_python or a.python
    return a


def environment(a, devkit=None):
    env = os.environ.copy()
    paths = [str(REPO)]
    if devkit:
        paths.append(str(devkit))
        env["NAVSIM_DEVKIT_ROOT"] = str(devkit)
    else:
        env.pop("NAVSIM_DEVKIT_ROOT", None)
    paths.append(str(a.root / "nuplan-devkit"))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update(
        PYTHONPATH=os.pathsep.join(paths),
        PYTHONUNBUFFERED="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CHAINFLOW_ENABLE_RAY="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENSCENE_DATA_ROOT=str(a.data_root),
        NAVSIM_EXP_ROOT=str(a.exp_root),
        NAVSIM_METRIC_CACHE_ROOT=str(a.metric_cache.parent),
        NUPLAN_MAPS_ROOT=str(a.root / "dataset/nuplan/maps"),
        NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
    )
    return env


def status(root):
    print(root)
    path = root / "state.json"
    if not path.exists():
        print("No launch recorded")
        return
    state = read(path)
    phase = state["state"]
    if phase == "running":
        with (root / ".pipeline.lock").open("r+") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                phase = "interrupted"
            except BlockingIOError:
                pass
    print(f"{state['time']} | {state['action']} | {state['stage']} | {phase} {state.get('error', '')}")
    cache, train, output = (root / name for name in ("cache", "training", "evaluation"))
    if (cache / "manifest.json").is_file():
        print("cache ready | train 85,109 | val 18,179 | navtest 12,146")
    else:
        parts = [read(p) for p in cache.glob("rank-*.json")]
        if parts:
            print(
                f"cache {sum(p['logs'] for p in parts)}/1328 logs | "
                f"{sum(p['scenes'] for p in parts)}/115434 scenes"
            )
    if (train / "history.json").is_file():
        row = read(train / "history.json")[-1]
        print(
            f"epoch {row['epoch']}/100 | step {row['step']}/16600 | "
            f"train DSM {row['train_dsm']:.7f} | val EMA {row['val_dsm_ema']:.7f}"
        )
    if (output / "summary.json").is_file():
        for name, item in read(output / "summary.json")["planners"].items():
            print(
                f"{name} | K0 {item['k0']:.4f} | K20 {item['k20']:.4f} | "
                f"Δ {item['delta_vs_k0']:+.4f} | vs ChainFlow K20 {item['delta_vs_chainflow_k20']:+.4f}"
            )
    elif (output / "inputs.json").is_file():
        done = 0
        for path in output.glob("paired-*.jsonl"):
            with path.open("rb") as stream:
                done += sum(line.endswith(b"\n") for line in stream)
        print(f"DD + TrajDiff | {done}/12146 pairs written")


def pipeline(a):
    cache, train, evaluation = (a.output / name for name in ("cache", "training", "evaluation"))
    stage = "setup"

    def mark(state="running", **extra):
        record = dict(
            state=state,
            stage=stage,
            action=a.action,
            pid=os.getpid(),
            time=datetime.now().astimezone().isoformat(timespec="seconds"),
            **extra,
        )
        tmp = a.output / ".state.tmp"
        tmp.write_text(json.dumps(record, indent=2) + "\n")
        tmp.replace(a.output / "state.json")
        print(f"[{record['time']}] {stage} | {state}", flush=True)

    def execute(name, command, devkit=None):
        nonlocal stage
        stage = name
        mark()
        cmd = list(map(str, command))
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=REPO, env=environment(a, devkit), check=True)

    paired = [
        a.python,
        "-m",
        PACKAGE + "evaluate",
        "--exp-root",
        a.exp_root,
        "--devkit-root",
        a.eval_devkit,
        "--metric-cache",
        a.metric_cache,
        "--output",
        evaluation,
        "--gpus",
        a.gpus,
    ]
    if a.dd_starts:
        paired += ["--dd-starts", a.dd_starts]
    if a.trajdiff_starts:
        paired += ["--trajdiff-starts", a.trajdiff_starts]
    with (a.output / ".pipeline.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another launch owns {a.output}") from exc
        try:
            mark()
            if a.action != "eval":
                if not a.train_only:
                    execute("K0 preflight", paired + ["--check-only"], a.eval_devkit)
                stage = "FlowR2A assets"
                mark()
                assets.prepare(a.flow_root, a.checkpoint, a.offline)
                build = [
                    a.cache_python,
                    "-m",
                    PACKAGE + "cache",
                    "--devkit-root",
                    a.flow_root,
                    "--data-root",
                    a.data_root,
                    "--checkpoint",
                    a.checkpoint,
                    "--cache-dir",
                    cache,
                    "--gpus",
                    a.gpus,
                    "--batch-size",
                    a.batch_size,
                    "--io-threads",
                    a.io_threads,
                ]
                smoke = ["--smoke"] + (["--native-check"] if a.native_check else [])
                execute("sensor smoke", build + smoke, a.flow_root)
                if a.action == "check":
                    mark("checked")
                    return
                execute("frozen features", build, a.flow_root)
                if not (train / "TRAINING_COMPLETE.json").exists():
                    command = [
                        a.python,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc_per_node",
                        a.gpus,
                        "-m",
                        PACKAGE + "train",
                        "--cache-dir",
                        cache,
                        "--output",
                        train,
                    ]
                    if (train / "run.json").exists():
                        command += ["--resume"]
                    execute("R2m training", command)
                else:
                    stage = "verify final EMA"
                    mark()
                    done = read(train / "TRAINING_COMPLETE.json")
                    digest = hashlib.sha256((train / "final_ema.pt").read_bytes()).hexdigest()
                    if (done["step"], done["epochs"], done["final_ema_sha256"]) != (16600, 100, digest):
                        raise ValueError("Inconsistent R2m training receipt or final EMA")
            if not a.train_only:
                execute(
                    "paired K0/K20",
                    paired + ["--cache-dir", cache, "--checkpoint", train / "final_ema.pt"],
                    a.eval_devkit,
                )
            mark("complete")
        except BaseException as exc:
            mark("failed", error=str(exc))
            raise


def main(argv=None):
    a = parse(argv)
    if a.action == "status":
        return status(a.output)
    a.output.mkdir(parents=True, exist_ok=True)
    print(f"FlowR2A R2m | {a.output}", flush=True)
    pipeline(a)
    status(a.output)


if __name__ == "__main__":
    main()
