#!/usr/bin/env python3
"""Standalone, resumable paired inference queue. No training or Friday queue writes."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.friday_relay_1211 import relay
from scripts.multiseed_1212 import protocol as p
from scripts.multiseed_1212.report import write_report
from scripts.queue_g_sigma_trials import gpu_busy


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def experiment(cells, hashes):
    native = {str(path): relay.file_hash(path) for cell in cells.values() for path in cell.native}
    return dict(task=p.TASK, seeds=list(p.SEEDS), K=[0, 20], k20_settings=relay.EVAL_PARAMS,
                cfg_weight=1.8, sigma=0.1, final_epoch=150, fingerprints=hashes, native=native,
                cells={key: dict(k0=str(c.ref), k0_score=c.k0, n=len(c.keys),
                                 scenarios=digest(c.keys), config=digest(p.shared.evaluation_signature(c.base)))
                       for key, c in cells.items()})


def status(state, **details):
    relay.atomic_json(p.OUT / "status.json", dict(state=state, hostname=socket.gethostname(),
                      pid=os.getpid(), updated=time.time(), **details))


def directory(key, seed, k):
    return p.OUT / "runs" / key / str(seed) / f"K{k}"


def recover(cell, seed, k, identity, hashes, plan_sha, workers):
    """Full revalidation on restart. Reject changed receipts instead of reporting stale scores."""
    folder = directory(cell.key, seed, k)
    path = folder / "done.json"
    if path.exists():
        doc = p.read(path)
        run = Path(doc["run"]).resolve(strict=True)
        p.require(doc["state"] == "complete" and doc["plan_sha256"] == plan_sha
                  and (doc["key"], doc["seed"], doc["K"]) == (cell.key, seed, k)
                  and run.parent.parent == folder.resolve(), f"Unexpected receipt at {path}")
        score = p.validate(cell, seed, k, run, workers)
        p.require(p.same_score(score, doc["score"]), f"Result changed at {path}")
        return run, score
    try:
        return p.archived(cell, seed, k, identity, hashes, workers)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        # Unusable optional legacy controls or Friday K20 results get a fresh simulation.
        print(f"[RECOMPUTE] {cell.key}/{seed}/K{k}: {exc}", flush=True)
        return None


def collect(cells, completed):
    rows = []
    for key, cell in cells.items():
        for seed in p.SEEDS:
            pair = [completed.get((key, seed, k)) for k in (0, 20)]
            if not all(pair):
                continue
            (ref, k0), (run, k20) = pair
            rows.append(dict(task=p.TASK, key=key, seed=seed, n=len(cell.keys),
                             k0=str(ref), run=str(run), k0_score=k0, score=k20))
    write_report(p.OUT, rows, [p.TASK], p.SEEDS, list(cells))
    return len(rows)


def runtime(cell, ids):
    py, env = relay.eval_runtime(cell.key, ids, p.CONFIG, p.WEIGHTS)
    if cell.native:
        env.update(FLOW_CONFIG=str(cell.native[0]), FLOW_CHECKPOINT=str(cell.native[1]))
    cwd = env["FLOW_CODE"] if cell.native else str(relay.REPO)
    return str(py), cwd, env


def preflight(cells, ids):
    """Use each planner's actual Python environment. Keep GPUs hidden during model checks."""
    for family in ("dp", "flow"):
        cell = next(c for c in cells.values() if c.key.startswith(family + "_"))
        py, cwd, env = runtime(cell, ids)
        env["CUDA_VISIBLE_DEVICES"] = ""
        entry = Path(env["NUPLAN_DEVKIT_ROOT"]) / "nuplan/planning/script/run_simulation.py"
        if not entry.is_file():
            raise FileNotFoundError(entry)
        code = "import evaluate_native_score_queue, pyarrow\n"
        if cell.native:
            code += """
import os
from flow_score.planner import FlowScorePlanner
from flow_planner.planner import FlowPlanner
from evaluate_flow_score_queue import verify_flow_source, load_flow_sampling, native_preflight
verify_flow_source(os.environ['FLOW_CODE'])
load_flow_sampling(os.environ['FLOW_CONFIG'], 1.8)
native_preflight(os.environ['FLOW_CONFIG'], os.environ['FLOW_CHECKPOINT'], 1.8)
"""
        else:
            code += "from score_function.planner.planner import ScoreFunctionPlanner"
        subprocess.run([py, "-c", code], cwd=cwd, env=env, check=True)


def simulate(cell, seed, k, ids, lock, plan_sha, hashes):
    """Keep task-local logs and leave every interrupted attempt intact."""
    folder = directory(cell.key, seed, k)
    attempt = folder / ("attempt_" + uuid4().hex)
    run = attempt / "simulation"
    cfg = p.build(cell, seed, k, run, len(ids))
    py, cwd, env = runtime(cell, ids)
    launch = attempt / "config.json"
    relay.atomic_json(launch, cfg)
    print(f"[RUN] {cell.key} seed={seed} K={k} -> {run}", flush=True)
    cmd = [py, "-u", str(Path(__file__).resolve()), "_simulate", str(launch)]
    rc = relay.run_child(cmd, cwd, env, lock)
    if rc:
        raise RuntimeError(f"Simulation returned {rc}: {run}/console.log")
    score = p.validate(cell, seed, k, run, len(ids))
    p.require(p.fingerprints() == hashes, "Score inputs changed during simulation")
    relay.atomic_json(folder / "done.json", dict(state="complete", plan_sha256=plan_sha,
                      key=cell.key, seed=seed, K=k, n=len(cell.keys), score=score, run=str(run)))
    return run, score


def worker(launch):
    cfg = p.read(launch)
    run = launch.parent / "simulation"
    p.output_paths_safe(cfg, run)
    entry = Path(os.environ["NUPLAN_DEVKIT_ROOT"]) / "nuplan/planning/script/run_simulation.py"
    p.shared.run_simulation(cfg, run, entry, os.environ.copy())


def run_queue(ids, lock, check):
    status("checking", gpus=ids)
    hashes = p.fingerprints()
    identity = p.weights()
    inputs = p.read(p.INPUTS)
    cells = {key: p.reference(key, inputs[key], identity) for key in p.CELLS}
    p.require(len({c.native for c in cells.values() if c.native}) == 1,
              "Expected identical Flow source assets across all six cells")
    plan = experiment(cells, hashes)
    plan_sha = digest(plan)
    saved = p.OUT / "plan.json"
    if saved.exists():
        p.require(p.read(saved) == plan, "Frozen plan differs from this queue")
    preflight(cells, ids)
    completed = {}
    for key, cell in cells.items():
        for seed in p.SEEDS:
            for k in (0, 20):
                result = recover(cell, seed, k, identity, hashes, plan_sha, len(ids))
                if result is not None:
                    completed[key, seed, k] = result
                else:
                    # Reject invalid output relocation or configuration before GPU scheduling.
                    p.build(cell, seed, k, directory(key, seed, k) / "preview", len(ids))
    target = len(cells) * len(p.SEEDS)
    count = collect(cells, completed)
    remaining = 2 * target - len(completed)
    print(f"[CHECKED] {count}/{target} pairs, {len(completed)} verified arms, "
          f"{remaining} simulations left", flush=True)
    if check or not remaining:
        status("checked" if remaining else "complete", pairs=count, pending_runs=remaining)
        return
    busy = gpu_busy([int(i) for i in ids])
    if busy and os.environ.get("MULTISEED_ALLOW_BUSY") != "1":
        raise RuntimeError(f"Selected local GPUs are busy. No jobs stopped: {busy}")
    if not saved.exists():
        relay.atomic_json(saved, plan)
    print(f"[READY] {socket.gethostname()} GPUs={','.join(ids)} {plan_sha}", flush=True)
    # Complete five seeds in each short test cell before starting the longer val14 runs.
    failures = []
    for key, cell in cells.items():
        for seed in p.SEEDS:
            if all((key, seed, k) in completed for k in (0, 20)):
                continue
            for k in (0, 20):
                if (key, seed, k) in completed:
                    continue
                for attempt in (1, 2):
                    p.require(p.fingerprints() == hashes, "Frozen weights or inputs changed")
                    for asset in cell.native:
                        p.require(relay.file_hash(asset) == plan["native"][str(asset)],
                                  f"Flow asset changed: {asset}")
                    status("running", pairs=count, target=target, key=key, seed=seed,
                           K=k, attempt=attempt, gpus=ids)
                    try:
                        result = simulate(cell, seed, k, ids, lock, plan_sha, hashes)
                    except Exception as exc:
                        traceback.print_exc()
                        if attempt == 2:
                            failures.append(dict(key=key, seed=seed, K=k, reason=str(exc)))
                        continue
                    completed[key, seed, k] = result
                    break
                if (key, seed, k) not in completed:
                    break
            else:
                count = collect(cells, completed)
                k0 = completed[key, seed, 0][1]
                k20 = completed[key, seed, 20][1]
                print(f"[PAIRED {count}/{target}] {key}/{seed} {k0:.4f} -> {k20:.4f} "
                      f"delta={k20-k0:+.4f}", flush=True)
    if count != target or failures:
        status("incomplete", pairs=count, target=target, failures=failures)
        raise SystemExit(f"Incomplete: {count}/{target} pairs. Restart the same command to retry.")
    status("complete", pairs=count, target=target, pending_runs=0)
    print(f"[COMPLETE] {count}/{target} pairs -> {p.OUT / 'SUMMARY.md'}", flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_simulate":
        worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify and summarize archives only")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args()
    ids = args.gpus.split(",")
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"0|[1-9][0-9]*", i) for i in ids):
        parser.error("--gpus must be distinct physical GPU indices")

    def terminate(sig, frame):
        raise KeyboardInterrupt(f"Received {sig}")

    signal.signal(signal.SIGTERM, terminate)
    p.OUT.mkdir(parents=True, exist_ok=True)
    with (p.OUT / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another multi-seed queue holds {lock.name}")
        try:
            run_queue(ids, lock, args.check)
        except (Exception, KeyboardInterrupt) as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
