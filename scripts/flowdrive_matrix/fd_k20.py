"""Train native 4 s DSM, then run gated and ungated FlowDrive K20 on six nuPlan cells."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import fd_matrix as m
from fd_jobs import read, require, score_method
from fd_metrics import paired_gates
from fd_status import _progress, _read, _score
from scripts.flowdrive_dsm4s import launch as train

# Table 1, "FlowDrive (ours)" without post-processing. Only aggregate scores are published.
PAPER = dict(hard_NR=77.86, hard_R=73.09, random_NR=91.02, random_R=87.28,
             val_NR=91.21, val_R=85.37)
SOURCE = "https://arxiv.org/pdf/2509.21961#page=8"
GATES = (("gated", 1.5), ("ungated", 0.0))
TOTAL = len(GATES) * len(m.CELLS)
SUBDIR = "flowdrive_k20"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    p.add_argument("--reference-score", type=Path, help="8 s WSD recipe directory")
    p.add_argument("--experiment", type=Path, help="4 s training and evaluation directory")
    p.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7")
    p.add_argument("--per-gpu", type=int, choices=(1, 2, 4, 8), default=8)
    p.add_argument("--cpu-limit", type=int, default=120)
    p.add_argument("--manifest", type=Path, help="Archived DP/Flow scenario identities")
    p.add_argument("--checkpoint", type=Path, help="Pinned FlowDrive epoch 110 .pth")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true", help="Check inputs without training or simulation")
    group.add_argument("--resume", action="store_true", help="Resume training or the first unfinished K20 job")
    group.add_argument("--status", action="store_true")
    p.add_argument("--watch", action="store_true", help="Refresh --status every 15 seconds")
    a = p.parse_args()
    if a.watch and not a.status:
        p.error("--watch requires --status")
    a.root = a.root.expanduser().resolve()
    base = a.root / "outputs/score_aligned_1004"
    a.experiment = (a.experiment or base / train.EXPERIMENT).expanduser().resolve()
    a.score_dir = a.experiment / "runs" / train.WSD / "score"
    a.native_4s = True
    if not a.status:
        ids = a.gpus.split(",")
        if len(ids) != 8 or not all(x.isdigit() for x in ids) or len(set(map(int, ids))) != 8:
            p.error("Use eight distinct GPU indices on the training node")
        if a.cpu_limit < 2:
            p.error("--cpu-limit must be at least 2")
    return a


def handoff(a):
    """A file appearing during WSD is insufficient. Require the trainer's verified receipt."""
    q = read(a.experiment / "queue.json")
    ema = a.score_dir / "final_ema.pt"
    require(q.get("state") == "complete" and q.get("stage") == train.WSD and q.get("ema") == str(ema),
            "Missing final WSD completion receipt")
    for name, (epochs, steps) in train.BUDGETS.items():
        row = read(a.experiment / "runs" / name / "score/status.json")
        train.check_fields(row, state="complete", epoch=epochs, step=steps)
    require(m.sha(ema) == q.get("sha256"), "WSD EMA digest mismatch")
    return q["sha256"]


def train_first(a, train_env):
    # The complete training process exits before any simulation CUDA context is created.
    queue = a.experiment / "queue.json"
    if a.resume and queue.is_file() and read(queue).get("state") == "complete":
        print("Rechecking completed training, no training restart.")
    else:
        cmd = [sys.executable, "-u", str(train.HERE / "launch.py"), "--root", str(a.root),
               "--experiment", str(a.experiment), "--gpus", a.gpus]
        if a.reference_score:
            cmd.extend(["--reference-score", str(a.reference_score)])
        if a.resume:
            cmd.append("--resume")
        if a.check_only:
            cmd.append("--check-only")
        subprocess.run(cmd, check=True, env=train_env)
    if not a.check_only:
        return handoff(a)


def write_summary(root, summary):
    fields = ["key", "count", "paper_k0", "gated", "gated_minus_paper", "ungated",
              "ungated_minus_paper", "gated_minus_ungated", "gated_skip_rate", "ungated_skip_rate",
              "first_frame_mismatches", "k0_source"]
    tmp = root / "summary.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for key in m.CELLS:
            writer.writerow(dict(summary[key], key=key))
    tmp.replace(root / "summary.csv")
    m.write(root / "summary.json", summary)


def record(root, summary, cache, key, gate):
    info, hashes = cache[gate, key]
    row = summary[key]
    row[gate] = info["score"]
    row[gate + "_minus_paper"] = info["score"] - PAPER[key]
    row[gate + "_skip_rate"] = info["skip_rate"]
    row[gate + "_metrics"] = {k: info[k] for k in ("frames", "skipped", "submetrics", "zero_count")}
    if gate == "ungated":
        on, initial = cache["gated", key]
        pair = paired_gates(info, on, root / "pairs" / (key + ".csv"))
        mismatch = sorted(t for t in initial if hashes[t] != initial[t])
        row.update(gated_minus_ungated=pair["delta"], paired=pair,
                   first_frame_mismatches=len(mismatch), mismatch_tokens=mismatch)
        if mismatch:
            print(f"WARNING {key}: {len(mismatch)} differing raw first-frame hashes. See summary.json")
    write_summary(root, summary)
    print(f"{gate} {key} K20 {info['score']:.4f} | vs paper {info['score']-PAPER[key]:+.4f} "
          f"| skip {info['skip_rate']:.2%}")


def run_grid(a, root, state, entry, test, cohorts, databases, ema_sha):
    assets = m.assets_for(a, test)
    require(assets.get("native_4s") and assets["hashes"][1] == ema_sha, "Wrong evaluation EMA")
    budget = m.resources(len(a.gpus.split(",")), a.per_gpu, m.cpu_cap(a.cpu_limit))
    variants = {gate: dict(assets, min_speed_mps=speed) for gate, speed in GATES}
    order = [(gate, key) for gate, _ in GATES for key in m.CELLS]
    inputs = dict(assets=assets, methods={g: score_method(v) for g, v in variants.items()},
                  order=[list(job) for job in order], seed=m.raw.SEED, flowdrive=m.raw.REVISION,
                  databases={k: str(db) for k, db in databases.items()},
                  pairs_sha256={k: hashlib.sha256(json.dumps(c["pairs"]).encode()).hexdigest()
                                for k, c in cohorts.items()},
                  paper=dict(url=SOURCE, row="FlowDrive (ours)", table=1, k0=PAPER,
                             note="Published references only. Random uses archived Test14 tokens."))
    receipt = root / "plan.json"
    if receipt.exists():
        plan = read(receipt)
        require(plan["inputs"] == inputs, "Frozen inputs, order or protocol changed on resume")
    else:
        plan = dict(inputs=inputs, paths={}, references={k: c["reference"] for k, c in cohorts.items()})
    plan.update(gpus=a.gpus, budget=budget)
    print("K20 only | gated x6 then ungated x6 | Ray limits", budget, "|", root)
    cache, pending = {}, {}
    for gate, key in order:
        job_id = gate + "/" + key
        # A partial attempt stays on disk. Never mix its files with a retry.
        stored = plan["paths"].get(job_id)
        out = Path(stored) if stored else m.new_path(root / gate, key, "k20")
        require((root / gate / key / "k20") in out.resolve().parents, "Invalid K20 output path")
        finished = (out / "result.json").is_file()
        if not finished and out.exists():
            out = m.new_path(root / gate, key, "k20")
        plan["paths"][job_id] = str(out)
        v = variants[gate]
        cfg = m.make_job(entry, databases[key], out, key, cohorts[key], 20, v, budget)
        if finished:
            cache[gate, key] = m.validate(out, cfg, key, cohorts[key], v, 20, receipt=True)
            print("REVERIFIED", job_id)
        else:
            pending[gate, key] = out
    m.write(receipt, plan)
    summary = {key: dict(count=len(cohorts[key]["pairs"]), paper_k0=PAPER[key],
                        k0_source="FlowDrive_Table1_unstarred", paired_with_k0=False)
               for key in m.CELLS}
    write_summary(root, summary)
    for gate, speed in GATES:
        v = variants[gate]
        print(f"PHASE {gate} | min_speed_mps={speed}")
        if not any((gate, key) in cache for key in m.CELLS):
            key = "hard_NR"
            m.simulate(a, entry, databases[key], root, state, key, cohorts[key], 20,
                       m.new_path(root / gate, key, "smoke"), v, budget, smoke=True, suffix=" " + gate)
        for key in m.CELLS:
            if (gate, key) not in cache:
                cache[gate, key] = m.simulate(a, entry, databases[key], root, state, key, cohorts[key],
                                              20, pending[gate, key], v, budget, suffix=" " + gate)
            record(root, summary, cache, key, gate)
    require(len(cache) == TOTAL, "Incomplete K20 matrix")
    m.write(root / "state.json", dict(state="complete", job=f"{TOTAL}/{TOTAL} K20"))
    print("COMPLETE", root / "summary.csv")


def pipeline(a):
    out = a.experiment
    root = out / SUBDIR
    if not a.check_only:
        require(out.is_dir() if a.resume else not out.exists(),
                f"Check --resume and experiment directory: {out}")
    # Resolve the pinned model and all six frozen cohorts before spending days on training.
    original_env = os.environ.copy()
    entry, test, exp = m.raw.configure(a)
    checkpoint, digest = m.checkpoint_for(a)
    a.checkpoint = checkpoint
    cohorts = m.load_cohorts(exp, a.manifest)
    databases = {k: m.database(k, cohorts[k], test) for k in m.CELLS}
    print("Checked FlowDrive", checkpoint, digest, "| scenes", {k: len(c["pairs"]) for k, c in cohorts.items()})
    ema_sha = train_first(a, original_env)
    if a.check_only:
        m.raw.preflight(checkpoint, a.gpus, True)
        return
    root.mkdir(exist_ok=a.resume)
    state = dict(state="running", job="preflight", host=socket.gethostname(), pid=os.getpid())
    m.write(root / "state.json", state)
    try:
        while list(m.active_pids()):
            state.update(job="waiting for another local FlowDrive job")
            m.write(root / "state.json", state)
            time.sleep(60)
        run_grid(a, root, state, entry, test, cohorts, databases, ema_sha)
    except BaseException as exc:
        state.update(state="failed", error=repr(exc))
        m.write(root / "state.json", state)
        raise


def show(out):
    active = train.status(out)
    root = out / SUBDIR
    state = _read(root / "state.json")
    if not state:
        if active:
            print("Next: K20 gated x6 -> ungated x6")
        return active or _read(out / "queue.json").get("state") == "complete"
    summary = _read(root / "summary.json")
    done = sum(k in row for row in summary.values() for k, _ in GATES)
    print(f"FlowDrive K20 {done}/{TOTAL} | {state['state']} | {state['job']}")
    print("Cell           K0 paper      gated    ungated     on-off")
    for key in m.CELLS:
        row = summary.get(key, {})
        print(f"{key:12} {PAPER[key]:10.2f} {_score(row.get('gated')):>10} "
              f"{_score(row.get('ungated')):>10} {_score(row.get('gated_minus_ungated')):>10}")
    if state.get("out"):
        _progress(Path(state["out"]), None)
    if state.get("error"):
        print(state["error"])
    print(root / "summary.csv")
    return state["state"] == "running"


def main():
    a = arguments()
    if a.status:
        while show(a.experiment) and a.watch:
            time.sleep(15)
        return
    print("4 s DSM -> WSD final EMA -> gated K20 x6 -> ungated K20 x6 | paper K0 only")
    a.experiment.parent.mkdir(exist_ok=True, parents=True)
    with (a.experiment.parent / ("." + a.experiment.name + ".pipeline.lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Pipeline already running. Use --status instead.") from exc
        pipeline(a)


if __name__ == "__main__":
    main()
