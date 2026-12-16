"""Plan-R1 pretraining only | test14-hard NR | one paired seed | K0 then K20."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from r1_assets import SHA256, find_checkpoint, sha
from r1_protocol import (CHALLENGE, METHOD, SEED, UPSTREAM, budget, build_job,
                         compare_first, hard_tokens, read, read_audit, require, write)
from r1_metrics import PLANNERS, evaluate, paired

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCORE = "outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score"
PYG = "torch_geometric-2.3.1.tar.gz"
FILTER = HERE / "r1_native/test14-hard.yaml"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    p.add_argument("--checkpoint", type=Path, help="Path to official pre-training.ckpt")
    p.add_argument("--score-dir", type=Path, help="Folder containing config.json and final_ema.pt")
    p.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7")
    p.add_argument("--per-gpu", type=int, choices=(1, 2, 4, 8), default=4)
    p.add_argument("--max-cpus", type=int, default=120)
    p.add_argument("--offline", action="store_true", help="Never fetch checkpoint or PyG")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="CPU model and config checks, no simulations")
    mode.add_argument("--resume", metavar="RUN", help="latest or an existing run directory")
    mode.add_argument("--status", nargs="?", const="latest", metavar="RUN")
    p.add_argument("--watch", action="store_true", help="Refresh status every 15 seconds")
    a = p.parse_args()
    if a.watch and not a.status:
        p.error("--watch requires --status")
    a.root = a.root.expanduser().resolve()
    if a.offline:
        os.environ["PLANR1_OFFLINE"] = "1"
    return a


def parent_dir(a):
    data = Path(os.environ.get("NUPLAN_DATA_ROOT") or a.root / "dataset/nuplan")
    exp = Path(os.environ.get("NUPLAN_EXP_ROOT") or data / "exp")
    return exp.expanduser().resolve() / "planr1_hard_nr"


def locate(parent, name):
    if name == "latest":
        if not (parent / "latest.json").is_file():
            raise FileNotFoundError(f"No Plan-R1 run under {parent}")
        name = read(parent / "latest.json")["path"]
    return Path(name).expanduser().resolve(strict=True)


def status(root):
    st = read(root / "state.json")
    print(f"{root}\n{st['state']} | {st['stage']} | seed {SEED}")
    for label, record in st["done"].items():
        print(f"{label:14} {record['score']:.4f}  n={record['matched_scenarios']}"
              f"  failures={record['failures']}  active={record['active']}/{record['frames']}")
    if st.get("current"):
        path = root / st["current"]
        audits = list((path / "audit").glob("*.json"))
        reported = sum("frames" in read(file) for file in audits)
        total = 1 if st["stage"].startswith("smoke") else 272
        print(f"Planner reports {reported}/{total} | first frames {len(audits)}/{total} | log",
              path / "console.log")
    if st.get("comparison"):
        c = st["comparison"]
        print(f"hard_NR  K0 {c['k0']:.4f}  K20 {c['k20']:.4f}  delta {c['delta']:+.4f}"
              f"  new_zero {c['new_zero']}  rescued_zero {c['rescued_zero']}")
    if st.get("error"):
        print(st["error"])
    return st["state"]


def add_paths(paths):
    paths = [str(x) for x in paths]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)


def prepare_pyg(server, local):
    if importlib.util.find_spec("torch_geometric") is not None:
        return
    archive = next((d / PYG for d in [ROOT / "third_party", ROOT, ROOT.parent, server]
                    if (d / PYG).is_file()), None)
    offline = os.getenv("PLANR1_OFFLINE") == "1"
    if offline and not archive:
        raise FileNotFoundError(f"Copy {PYG} to {server} or install torch-geometric==2.3.1")
    print("Preparing torch-geometric in", local)
    local.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install",
            "--no-deps", "--no-build-isolation", "--target", str(local)]
    if archive:
        args += ["--no-index", str(archive)]
    else:
        args += ["torch-geometric==2.3.1"]
    subprocess.run(args, check=True)
    importlib.invalidate_caches()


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
    paths = [str(HERE), str(ROOT), str(devkit)]
    sys.path[:0] = paths
    os.environ.update(PYTHONPATH=os.pathsep.join(paths), NUPLAN_DEVKIT_ROOT=str(devkit),
                      NUPLAN_EXP_ROOT=str(exp), NUPLAN_DATA_ROOT=str(data), NUPLAN_MAPS_ROOT=str(maps),
                      CUDA_VISIBLE_DEVICES="" if a.check_only else a.gpus, HYDRA_FULL_ERROR="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NODE_RANK="0", NUM_NODES="1")
    for k in ("NUPLAN_HYDRA_CONFIG_PATH", "RAY_ADDRESS"):
        os.environ.pop(k, None)
    return entry, db.resolve(), exp


def cpu_cap(limit):
    values = [os.cpu_count() or 1, limit]
    if hasattr(os, "sched_getaffinity"):
        values.append(len(os.sched_getaffinity(0)))
    cg = Path("/sys/fs/cgroup")
    for base in (cg, cg / "cpu", cg / "cpu,cpuacct"):
        try:
            if (base / "cpu.max").is_file():
                q, period = (base / "cpu.max").read_text().split()
            else:
                q = (base / "cpu.cfs_quota_us").read_text()
                period = (base / "cpu.cfs_period_us").read_text()
            if q != "max" and int(q) > 0:
                values.append(int(q) // int(period))
        except (ValueError, OSError, ZeroDivisionError):
            pass
    return min(values)


def run_process(entry, job, out, gpus, meta):
    from omegaconf import OmegaConf
    launch = out / "launch"
    launch.mkdir(parents=True, exist_ok=False)
    (out / "audit").mkdir()
    OmegaConf.save(OmegaConf.create(job), launch / "config.yaml")
    cmd = [sys.executable, "-u", str(entry), "--config-path", str(launch), "--config-name", "config"]
    write(out / "protocol.json", dict(meta, gpus=gpus, command=cmd))
    log = out / "console.log"
    with log.open("w") as stream:
        p = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus))
    if p.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 3800))
            print(stream.read().decode(errors="replace"))
        raise RuntimeError(f"nuPlan exit {p.returncode}. See {log}")

def preflight(a, entry, db, parent):
    gpus = a.gpus.split(",")
    require(all(x.isdigit() for x in gpus) and len(set(gpus)) == len(gpus), "Invalid GPU list")
    resources = budget(len(gpus), a.per_gpu, cpu_cap(a.max_cpus))
    folder = (a.score_dir or a.root / SCORE).expanduser().resolve()
    cfg, weights = (folder / "config.json").resolve(strict=True), (folder / "final_ema.pt").resolve(strict=True)
    source = read(cfg)["paths"]
    dp = (Path(source["root"]) / source["planner_dir"]).resolve(strict=True)
    local = ROOT / ".r1_deps" / f"py{sys.version_info.major}{sys.version_info.minor}"
    add_paths([HERE, ROOT, local, dp, Path(os.environ["NUPLAN_DEVKIT_ROOT"])])
    ck = find_checkpoint(a.root, a.checkpoint)
    print("Verified official pre-training.ckpt", ck)
    prepare_pyg(a.root, local)
    import torch
    try:
        import torch_geometric
    except ImportError as exc:
        raise RuntimeError(f"PyG import failed ({exc}). Check torch-geometric 2.3.1 dependencies "
                           f"in {local}. See README.md.") from exc
    import pyarrow.parquet
    from omegaconf import OmegaConf
    from r1_planner import PlanR1Hard, check_models
    if not a.check_only:
        require(torch.cuda.is_available() and torch.cuda.device_count() == len(gpus),
                f"GPU count mismatch for CUDA_VISIBLE_DEVICES={a.gpus}")
    require(not PlanR1Hard.__abstractmethods__, f"Planner API mismatch: {PlanR1Hard.__abstractmethods__}")
    assets = dict(checkpoint=str(ck), ckpt_sha=SHA256, config=str(cfg), weights=str(weights),
                  score_sha=[sha(cfg), sha(weights)])
    filt = OmegaConf.to_container(OmegaConf.load(FILTER), resolve=True)
    hard_tokens(filt["scenario_tokens"])
    versions = dict(python=sys.version.split()[0], torch=str(torch.__version__),
                    pyg=torch_geometric.__version__, cuda=torch.version.cuda)
    print("Runtime", versions, "| full simulation resources", resources)
    print("Score", weights)
    check_models(assets)
    for k in (0, 20):
        for smoke in (True, False):
            build_job(entry, db, parent / "config_check", filt, k, assets, resources, smoke)
    print("Verified test14-hard 272 | NR | seed", SEED, "| K0 -> K20")
    scripts = sorted(x for x in HERE.rglob("*.py") if not x.name.startswith("test_"))
    code = hashlib.sha256("".join(sha(x) for x in scripts).encode()).hexdigest()
    signature = dict(assets=assets, dp=str(dp), entry=str(entry), test=str(db), seed=SEED,
                     maps=os.environ["NUPLAN_MAPS_ROOT"], challenge=CHALLENGE, method=METHOD,
                     filter_sha=sha(FILTER), upstream=UPSTREAM, runtime=versions, code_sha=code)
    return signature, filt, resources


def run_queue(a, entry, db, parent, signature, filt, resources):
    if a.resume:
        root = locate(parent, a.resume)
        require(root.parent == parent and read(root / "protocol.json") == signature,
                "Run or model/protocol differs. Use a new run without --resume.")
    else:
        root = parent / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
        root.mkdir()
        write(root / "protocol.json", signature)
    print("Run:", root)
    statefile = root / "state.json"
    previous = read(statefile) if statefile.is_file() else {}
    state = dict(state="running", stage="preparing", done={}, current=None)
    write(statefile, state)
    write(parent / "latest.json", {"path": str(root)})
    assets = signature["assets"]
    try:
        for smoke in (True, False):
            tokens = filt["scenario_tokens"][:1] if smoke else filt["scenario_tokens"]
            results, proposals = [], []
            for k in (0, 20):
                label = ("smoke" if smoke else "hard_NR") + f"_K{k}"
                state.update(stage=label, current=None)
                reuse = previous.get("done", {}).get(label)
                if reuse:
                    out = (root / reuse["path"]).resolve(strict=True)
                    require(out.parent == root and read(out / "protocol.json")["label"] == label,
                            "Invalid stage path")
                    print("Rechecking", label, out)
                else:
                    out = root / (label + "_" + CHALLENGE + "_" + uuid4().hex[:8])
                    state.update(current=out.name)
                    write(statefile, state)
                    print("Launching", label, "| n =", len(tokens), "|", out / "console.log")
                    job = build_job(entry, db, out, filt, k, assets, resources, smoke)
                    visible = a.gpus.split(",")[0] if smoke else a.gpus
                    run_process(entry, job, out, visible, dict(label=label, seed=SEED, k=k, assets=assets))
                result = evaluate(out, "NR", tokens, PLANNERS[int(k > 0)])
                native, counts = read_audit(out / "audit", tokens, k, SHA256)
                record = {x: y for x, y in result.items() if x not in ("details", "pairs")}
                record.update(path=out.name, **counts)
                if reuse:
                    require(record == reuse, f"Stored results changed for {label}. Start a fresh run.")
                if k:
                    comparison = compare_first(proposals[0], native)
                    write(root / ("smoke_first.json" if smoke else "first_frame.json"), comparison)
                    require(not comparison["mismatches"], f"{label} first-frame proposals differ: {comparison}")
                results.append(result)
                proposals.append(native)
                write(out / "result.json", result)
                state["done"][label] = record
                state.update(current=None)
                write(statefile, state)
                print(f"{label}: {result['score']:.4f} | {len(tokens)}/{len(tokens)} | {counts}")
            if not smoke:
                c = paired(*results, root / "paired.csv")
                state["comparison"] = c
                write(root / "summary.json", dict(**c, seed=SEED, matched_scenarios=len(tokens),
                      failures=0, first_frame=comparison, k0_run=state["done"]["hard_NR_K0"],
                      k20_run=state["done"]["hard_NR_K20"]))
        state.update(state="complete", stage="done")
        write(statefile, state)
        status(root)
    except BaseException as exc:
        state.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        write(statefile, state)
        print("After fixing the issue, resume with --resume", root, file=sys.stderr)
        raise


def main():
    a = arguments()
    parent = parent_dir(a)
    if a.status:
        root = locate(parent, a.status)
        while status(root) == "running" and a.watch:
            time.sleep(15)
        return
    entry, db, _ = configure(a)
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A Plan-R1 queue is running in {parent}. Use --status.") from exc
        values = preflight(a, entry, db, parent)
        if not a.check_only:
            run_queue(a, entry, db, parent, *values)


if __name__ == "__main__":
    main()
