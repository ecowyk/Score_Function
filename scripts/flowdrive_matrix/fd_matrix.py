"""Queue six matched FlowDrive K0/K20 pairs. Never write under a reused run."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NATIVE = HERE.parent / "flowdrive_k0"
sys.path[:0] = [str(HERE), str(NATIVE), str(ROOT)]

import launch as raw
from fd_cohorts import SPLITS, load_cohorts
from fd_horizon import matrix_dir
from fd_jobs import (CHALLENGE, METHOD, hard_candidates, make_job, protocol, read,
                     require, resources, score_method, validate)
from fd_metrics import paired

SCORE = "outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score"
SCORE_4S = "outputs/score_aligned_1004/S10_G_flowdrive4s_b4096_wsd_20261216/runs/S10-G-b4096-wsd/score"
CELLS = [f"{split}_{mode}" for split in ("hard", "random", "val") for mode in ("NR", "R")]
write = raw.write


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    p.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7")
    p.add_argument("--per-gpu", type=int, choices=(1, 2, 4, 8), default=8)
    p.add_argument("--cpu-limit", type=int, default=120)
    p.add_argument("--checkpoint", type=Path, help="Existing FlowDrive epoch 110 .pth")
    p.add_argument("--score-dir", type=Path, help="B4096-WSD score directory")
    p.add_argument("--native-4s", action="store_true", help="Require a native 40-step DSM final EMA")
    p.add_argument("--hard-root", type=Path, help="Prefer only this previous FlowDrive K0 RUN_DIR")
    p.add_argument("--manifest", type=Path, help="Historical DP/Flow inputs.json")
    p.add_argument("--check-only", action="store_true", help="CPU and archive checks without simulation")
    p.add_argument("--resume", type=Path, help="Previous matrix RUN_DIR, or latest")
    a = p.parse_args()
    if not re.fullmatch("[0-9]+(,[0-9]+)*", a.gpus):
        p.error("Expected a comma-separated list of GPU indices")
    ids = list(map(int, a.gpus.split(",")))
    if len(ids) != len(set(ids)):
        p.error("Repeated GPU")
    a.gpus = ",".join(map(str, ids))
    a.root = a.root.expanduser().resolve()
    a.score_dir = a.score_dir or a.root / (SCORE_4S if a.native_4s else SCORE)
    if a.hard_root:
        a.hard_root = a.hard_root.resolve(strict=True)
        if not (a.hard_root / "queue.json").is_file():
            p.error("--hard-root must point to a FlowDrive K0 queue directory")
    if a.resume and a.hard_root:
        p.error("Resume preserves the original Hard selection")
    return a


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


def active_pids():
    # Only observe local FlowDrive processes. Never kill Ray or other experiments.
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        if p.parent.name == str(os.getpid()):
            continue
        try:
            argv = p.read_bytes().decode(errors="replace").split(chr(0))
        except OSError:
            continue
        if not argv or "python" not in Path(argv[0]).name.lower():
            continue
        old = any(x.endswith("/scripts/flowdrive_k0/launch.py") for x in argv[:5])
        fast = ("-" in argv[1:4] and any(x.endswith("/FlowDrive_K0") for x in argv[:5])
                and not {"--plan", "--status"}.intersection(argv))
        sim = any(x.endswith("/run_simulation.py") for x in argv[:5]) and any(
            re.search("/(flowdrive_k0|flowdrive_k20|flowdrive_matrix(_native4s)?)/", x) and x.endswith("/launch") for x in argv)
        if old or fast or sim:
            yield p.parent.name


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_for(a):
    choices = [ROOT / "checkpoints/flow_drive_model.pth",
               ROOT.parent / "FlowDrive_K0/checkpoints/flow_drive_model.pth",
               a.root / "FlowDrive_K0/checkpoints/flow_drive_model.pth",
               a.root / "checkpoints/flowdrive/flow_drive_model.pth"]
    ckpt = a.checkpoint or next((p for p in choices if p.is_file()), choices[2])
    ckpt = ckpt.resolve(strict=True)
    ckpt_sha = raw.ensure_checkpoint(ckpt, download=False)
    return ckpt, ckpt_sha


def assets_for(a, test):
    cfg_dir = a.score_dir.expanduser()
    cfg, weights = (cfg_dir / "config.json").resolve(strict=True), (cfg_dir / "final_ema.pt").resolve(strict=True)
    source = read(cfg)["paths"]
    dp = (Path(source["root"]) / source["planner_dir"]).resolve(strict=True)
    paths = [str(HERE), str(ROOT), str(dp)] + os.environ["PYTHONPATH"].split(os.pathsep)
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    ckpt, ckpt_sha = checkpoint_for(a)
    versions = raw.preflight(ckpt, a.gpus, a.check_only)
    from fd_scored import preflight_score
    hashes = [sha(cfg), sha(weights)]
    preflight_score(str(cfg), str(weights), hashes, native_4s=a.native_4s)
    return dict(checkpoint=str(ckpt), checkpoint_sha256=ckpt_sha, config=str(cfg), weights=str(weights),
                hashes=hashes, dp=str(dp), test=str(test), versions=versions,
                **({"native_4s": True} if a.native_4s else {}))


def database(key, cohort, test):
    if not key.startswith("val_"):
        return test
    data = Path(os.environ["NUPLAN_DATA_ROOT"]) / "nuplan-v1.1"
    candidates = [Path(cohort["data_root"])] if cohort["data_root"] else []
    candidates.extend(data / sub for sub in ("trainval", "splits/trainval", "splits/val", "val"))
    for folder in candidates:
        if folder.is_dir() and next(folder.rglob("*.db"), None):
            return folder.resolve()
    raise FileNotFoundError(f"Val14 database missing: {candidates}")


def new_path(root, key, label):
    split, mode = key.split("_")
    return root / key / label / uuid4().hex[:10] / CHALLENGE[mode] / SPLITS[split][0]


def cells_for(root, exp, cohorts, hard_root=None):
    cells = []
    for key in CELLS:
        split, mode = key.split("_")
        old = next(hard_candidates(exp, mode, hard_root), None) if split == "hard" else None
        cells.append(dict(key=key, count=len(cohorts[key]["pairs"]), reused=old is not None,
                          k0=str(old or new_path(root, key, "k0")), k20=str(new_path(root, key, "k20"))))
    return cells


def shortened(cohort):
    # One real Hard scene, excluded from all pooled results.
    log, token = cohort["pairs"][0]
    return dict(cohort, pairs=[[log, token]],
                filter=dict(cohort["filter"], scenario_tokens=[token], log_names=[log]))


def compact(row):
    return {k: v for k, v in row.items() if k != "details"}


def write_summary(root, summary):
    fields = ["key", "count", "k0", "k20", "delta", "reused", "new_zero", "rescued_zero",
              "frames", "skipped", "skip_rate", "first_frame_mismatches"]
    path = root / "summary.csv"
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for key in CELLS:
            if key in summary:
                writer.writerow(dict(summary[key], key=key))
    path.with_suffix(".tmp").replace(path)
    write(root / "summary.json", summary)


def choose_root(parent, a):
    if a.resume is None:
        return parent / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    if str(a.resume) == "latest":
        paths = list(parent.glob("*/plan.json"))
        require(paths, f"No old matrix under {parent}")
        root = max(paths, key=lambda p: p.stat().st_mtime).parent
    else:
        root = a.resume.resolve(strict=True)
    require(root.parent == parent and (root / "plan.json").exists(), "Invalid --resume RUN_DIR")
    return root


def validate_resume(root, plan, fingerprint, cohorts):
    require(plan["inputs"] == fingerprint, "Frozen assets, data or protocol changed on resume")
    require([c["key"] for c in plan["cells"]] == CELLS, "Unexpected queue order")
    for c in plan["cells"]:
        require(c["count"] == len(cohorts[c["key"]]["pairs"]), "Cohort size changed")
        for field in ("k0", "k20"):
            path = Path(c[field]).resolve()
            if field == "k0" and c["reused"]:
                require(c["key"].startswith("hard_") and (path / "result.json").is_file(),
                        "Missing reusable Hard K0")
            else:
                require(root in path.parents, f"Output escapes matrix: {path}")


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


def simulate(a, entry, database_path, root, state, key, full, k, out, assets, budget, smoke=False, suffix=""):
    """Execute and validate a single nuPlan job for either matrix driver."""
    cohort = shortened(full) if smoke else full
    label = ("smoke " if smoke else "") + f"{key} K{k}{suffix}"
    state.update(job=label, out=str(out))
    write(root / "state.json", state)
    print(f"START {label} | {len(cohort['pairs'])} | {out}")
    gpus = a.gpus.split(",")[0] if smoke else a.gpus
    job = make_job(entry, database_path, out, key, cohort, k, assets, budget, smoke)
    meta = dict(protocol(key, cohort, assets, k, smoke), checkpoint=assets["checkpoint"],
                versions=assets["versions"], budget=budget if not smoke else "sequential")
    run_process(entry, job, out, gpus, meta)
    if smoke and k == 20:
        from fd_conv_check import check_result
        comparison = read(out / "conv_check.json")
        check_result(comparison)
        print("K20 CONV CHECK", json.dumps(comparison), flush=True)
    require(raw.ensure_checkpoint(Path(assets["checkpoint"]), download=False) == assets["checkpoint_sha256"],
            "Native checkpoint changed")
    result, digests = validate(out, job, key, cohort, assets, k, smoke=smoke)
    write(out / "result.json", compact(result))
    print(f"VERIFIED {label} | {len(digests)} | {result['score']:.4f} | failures=0")
    return result, digests


def run_matrix(a, entry, test, exp, parent):
    budget = resources(len(a.gpus.split(",")), a.per_gpu, cpu_cap(a.cpu_limit))
    print("Ray limits", budget, "GPU IDs", a.gpus)
    assets = assets_for(a, test)
    cohorts = load_cohorts(exp, a.manifest)
    db = {key: database(key, coh, test) for key, coh in cohorts.items()}
    root = choose_root(parent, a)
    fingerprint = dict(assets=assets, score=score_method(assets), seed=raw.SEED, flowdrive=raw.REVISION,
                       databases={key: str(x) for key, x in db.items()},
                       pairs_sha256={key: hashlib.sha256(json.dumps(coh["pairs"]).encode()).hexdigest()
                                     for key, coh in cohorts.items()})
    if a.resume:
        plan = read(root / "plan.json")
        validate_resume(root, plan, fingerprint, cohorts)
    else:
        plan = dict(inputs=fingerprint, cells=cells_for(root, exp, cohorts, a.hard_root),
                    references={key: coh["reference"] for key, coh in cohorts.items()})
    plan["budget"] = budget
    plan["gpus"] = a.gpus
    cached = {}
    pending = 0
    for cell in plan["cells"]:
        key = cell["key"]
        for k in (0, 20):
            field = "k" + str(k)
            out = Path(cell[field])
            reused = not k and cell["reused"]
            if not reused and out.exists() and not (out / "result.json").is_file():
                # A crashed job never gets mixed with a second attempt.
                print("Keeping incomplete attempt:", out)
                out = new_path(root, key, field)
                cell[field] = str(out)
            expected = make_job(entry, db[key], out, key, cohorts[key], k, assets, budget)
            if reused or (out / "result.json").is_file():
                result = validate(out, expected, key, cohorts[key], assets, k, receipt=True)
                cached[key, k] = result
                print(f"REUSE {key} K{k} | {result[0]['score']:.4f} | {out}")
            else:
                print(f"PLAN  {key} K{k} | {cell['count']} scenarios")
                pending += 1
    print(f"Full runs remaining: {pending}/12 | real-scene smoke excluded")
    if a.check_only:
        return
    root.mkdir(parents=True, exist_ok=bool(a.resume))
    write(root / "plan.json", plan)
    print(f"RUN_DIR={root}")
    state = {"state": "running", "job": "preflight"}
    write(root / "state.json", state)
    summary = {}

    def execute(key, k, out, smoke=False):
        return simulate(a, entry, db[key], root, state, key, cohorts[key], k, out, assets, budget, smoke)

    try:
        if pending and not any(k == 20 for _, k in cached):
            smoke_out = new_path(root, "hard_NR", "smoke")
            _, first = execute("hard_NR", 20, smoke_out, smoke=True)
            if ("hard_NR", 0) in cached:
                raw_hashes = cached["hard_NR", 0][1]
                if any(raw_hashes[t] != h for t, h in first.items()):
                    print("WARNING: smoke native pose bytes differ from archived K0; see full audit.")
        for cell in plan["cells"]:
            key = cell["key"]
            for k in (0, 20):
                if (key, k) not in cached:
                    cached[key, k] = execute(key, k, Path(cell[f"k{k}"]))
            k0, initial0 = cached[key, 0]
            k20, initial20 = cached[key, 20]
            mismatch = [t for t in sorted(initial0) if initial0[t] != initial20[t]]
            pair = paired(k0, k20, root / "pairs" / f"{key}.csv")
            pair.update(count=cell["count"], reused=cell["reused"], first_frame_mismatches=len(mismatch),
                        frames=k20["frames"], skipped=k20["skipped"], skip_rate=k20["skip_rate"],
                        submetrics_k0=k0["submetrics"], submetrics_k20=k20["submetrics"])
            write(root / "pairs" / f"{key}_audit.json", dict(
                n=len(initial0), mismatch_tokens=mismatch, k0=cell["k0"], k20=cell["k20"]))
            if mismatch:
                print(f"WARNING {key}: {len(mismatch)} native first-frame hashes differ. Check pairs/{key}_audit.json.")
            summary[key] = pair
            write_summary(root, summary)
            print(f"PAIR {key:10} {pair['k0']:.4f} -> {pair['k20']:.4f} "
                  f"({pair['delta']:+.4f}) | skip {pair['skip_rate']:.2%} | hash differences {len(mismatch)}")
        write(root / "state.json", dict(state="complete", job="6/6 pairs"))
        print(f"COMPLETE {root / 'summary.csv'}")
    except BaseException as exc:
        state.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        write(root / "state.json", state)
        print(f"RESUME with {'--native-4s ' if assets.get('native_4s') else ''}--resume {root}")
        raise


def main():
    a = arguments()
    entry, test, exp = raw.configure(a)
    parent = exp / matrix_dir(a.native_4s)
    if a.check_only:
        return run_matrix(a, entry, test, exp, parent)
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / "queue.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another FlowDrive matrix is running. Check status instead.")
        while True:
            active = list(active_pids())
            if not active:
                break
            print("WAIT: old FlowDrive K0 still active on this node. PIDs:", active, "| check again in 60s")
            time.sleep(60)
        run_matrix(a, entry, test, exp, parent)


if __name__ == "__main__":
    main()
