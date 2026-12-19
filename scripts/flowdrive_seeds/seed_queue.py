"""Queue paired FlowDrive evaluations after the verified native-4s K20 pipeline exits."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "flowdrive_matrix"), str(CODE)]
import fd_k20 as original
import fd_matrix as m
from fd_jobs import read, require
from fd_status import _progress, _read
import seed_jobs as jobs
from seed_jobs import CELLS, MASTERS, SPEED, SEED
import seed_results as results

SUBDIR = "flowdrive_multiseed"
N = len(CELLS) * len(MASTERS)
PHASES = (("gated", ("k0", "gated")), ("ungated", ("ungated",)))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    parser.add_argument("--experiment", type=Path, help="Original 4-second training experiment")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="Revalidate and continue the same seed queue")
    group.add_argument("--status", action="store_true", help="Read-only progress")
    parser.add_argument("--watch", action="store_true", help="Refresh progress every 15 seconds")
    a = parser.parse_args()
    if a.watch and a.resume:
        parser.error("Use --watch separately from --resume")
    a.root = a.root.expanduser().resolve()
    a.experiment = (a.experiment or a.root / "outputs/score_aligned_1004" /
                    original.train.EXPERIMENT).expanduser().resolve()
    a.score_dir = a.experiment / "runs" / original.train.WSD / "score"
    a.native_4s, a.check_only = True, False
    return a


def show(root):
    s = _read(root / "state.json")
    if not s:
        print("No seed queue at", root)
        return False
    print(f"{s['state']} | {s['host']} pid={s['pid']} | {s['job']}")
    print(f"gated {s['gated']}/{N} | ungated {s['ungated']}/{N} | verified full runs "
          f"{s['verified']}/{3*N} (including reused {s['reused']})")
    if s.get("budget"):
        print("Ray", s["budget"], "| GPUs", s["gpus"])
    if s["state"] == "waiting":
        prior = _read(root.parent / original.SUBDIR / "state.json")
        print("Original FlowDrive", prior.get("state", "waiting"), prior.get("job", ""))
        if prior.get("out"):
            _progress(Path(prior["out"]), None)
    elif s.get("out"):
        _progress(Path(s["out"]), None)
    if s.get("error"):
        print(s["error"])
    results.display(_read(root / "summary.json"))
    print(root / "summary.csv")
    return s["state"] in ("running", "waiting")


def update(root, record, **values):
    record.update(values)
    m.write(root / "state.json", record)


def wait_for_pipeline(a, root, state, lock, interval=15):
    """No model imports, CUDA allocations or Ray initialization while the original job owns the lock."""
    old = a.experiment / original.SUBDIR
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            prev = _read(old / "state.json")
            if prev.get("state") == "failed":
                raise RuntimeError(f"Original FlowDrive failed: {prev.get('error')}")
            time.sleep(interval)
    # The old process has released its lock. A training-only complete marker is insufficient.
    prev = read(old / "state.json")
    require(prev.get("state") == "complete" and prev.get("job") == "12/12 K20",
            f"Original K20 pipeline did not finish cleanly: {prev}. Resume it before the seed queue.")
    prior = read(old / "plan.json")
    require(len(prior["paths"]) == 12, "Original grid has incomplete plan")
    for out in prior["paths"].values():
        require((Path(out) / "result.json").is_file(), f"Missing original receipt: {out}")
    return prior


def local_jobs(root):
    running = set(m.active_pids())
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = p.read_bytes().decode(errors="replace").split(chr(0))
        except OSError:
            continue
        if any(x.endswith("/run_simulation.py") for x in argv[:5]) and any(
                x.startswith(str(root) + "/") and x.endswith("/launch") for x in argv):
            running.add(p.parent.name)
    return sorted(running)


def source_hash():
    h = hashlib.sha256()
    for base in (HERE, m.HERE, m.NATIVE, CODE / "score_function", CODE / "urban_driver_score"):
        for path in sorted(base.rglob("*")):
            if (path.is_file() and path.suffix in (".py", ".yaml", ".json")
                    and not path.name.startswith("test_")):
                h.update(str(path.relative_to(CODE)).encode())
                h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def inherited_budget(previous):
    """Keep a lower explicit cap too, even when the node now advertises more CPUs."""
    per_gpu = {1.0: 1, 0.5: 2, 0.25: 4, 0.125: 8}.get(previous.get("gpu"))
    require(per_gpu and type(previous.get("threads")) is int, "Invalid original worker allocation")
    threads = previous["threads"]
    budget = m.resources(8, per_gpu, min(threads, m.cpu_cap(threads)))
    require(budget == previous, f"Resource mismatch: old {previous}, now {budget}. "
            "Use the same node and CPU allocation.")
    return budget


def prepare(a, root, state, prior):
    a.gpus = prior["gpus"]
    ids = a.gpus.split(",")
    require(len(ids) == 8 and all(x.isdigit() for x in ids) and len(set(map(int, ids))) == 8,
            "Expected the same eight original GPU IDs")
    a.checkpoint = Path(prior["inputs"]["assets"]["checkpoint"])
    ema = original.handoff(a)
    entry, test, _ = m.raw.configure(a)
    budget = inherited_budget(prior["budget"])
    update(root, state, state="running", job="checking existing 12 K20 receipts", gpus=a.gpus, budget=budget)
    print("Ray limits", budget, "gpus", a.gpus)
    assets = m.assets_for(a, test)
    require(assets["hashes"][1] == ema and assets.get("native_4s"), "Wrong final EMA")
    os.environ["PYTHONPATH"] = str(HERE) + os.pathsep + os.environ["PYTHONPATH"]
    from seed_planner import SeedRaw, SeedScore
    require(not SeedRaw.__abstractmethods__ and not SeedScore.__abstractmethods__, "nuPlan planner API mismatch")
    cache, cohorts, databases = jobs.original_grid(a, prior, assets, entry)
    inputs = dict(code=source_hash(), assets=assets, gpus=a.gpus, budget=budget, master_seeds=list(MASTERS),
                  simulation_seed=SEED, gates=SPEED, order=list(CELLS), phase_order=[p for p, _ in PHASES],
                  entry=str(entry), maps=os.environ["NUPLAN_MAPS_ROOT"], parent=prior)
    plan_path = root / "plan.json"
    if plan_path.exists():
        plan = read(plan_path)
        require(plan["inputs"] == inputs, "Original plan, source, checkpoint or GPU allocation changed")
    else:
        require(not (root / "runs").exists(), "Missing plan for existing seed simulations")
        plan = dict(inputs=inputs, paths={})
        m.write(plan_path, plan)
    return dict(entry=entry, assets=assets, budget=budget, cache=cache, cohorts=cohorts,
                databases=databases, plan=plan)


def run_one(a, root, state, context, key, seed, arm, smoke=False):
    stage = "smoke" if smoke else "full"
    task = f"{stage}/{key}/{seed}/{arm}"
    plan = context["plan"]
    db, assets, budget = context["databases"][key], context["assets"], context["budget"]
    folder = root / "runs" / str(seed) / arm
    existing = plan["paths"].get(task)
    out = Path(existing) if existing else None
    if out:
        require((folder / key / stage) in out.resolve().parents, "Seed run path escapes its folder")
    finished = out is not None and (out / "result.json").is_file()
    if out is None or (not finished and out.exists()):
        out = m.new_path(folder, key, stage)
        plan["paths"][task] = str(out)
        m.write(root / "plan.json", plan)
    c = context["cohorts"][key]
    if smoke:
        c = m.shortened(c)
    label = ("RECHECK " if finished else "START ") + task
    update(root, state, job=label, out=str(out))
    print(label, out / "console.log", flush=True)
    job, meta = jobs.config(context["entry"], db, out, key, c, assets, arm, seed, budget, smoke)
    if not finished:
        gpus = a.gpus.split(",")[0] if smoke else a.gpus
        m.run_process(context["entry"], job, out, gpus, meta)
    require(m.raw.ensure_checkpoint(Path(assets["checkpoint"]), download=False) == assets["checkpoint_sha256"],
            "Changed FlowDrive checkpoint")
    result = jobs.validate(out, job, meta, c, finished)
    print(f"OK {task} | {result[1]['score']:.4f} n={len(result[2])} failures=0", flush=True)
    return result


def run_grid(a, root, state, context):
    cache = context["cache"]
    records = {}
    for phase, arms in PHASES:
        if phase == "ungated":
            require(len(records) == N and state["gated"] == N and all(
                (key, seed, arm) in cache for key in CELLS for seed in MASTERS for arm in ("k0", "gated")),
                "Refusing ungated phase until all measured gated pairs are verified")
        print("PHASE", phase, flush=True)
        update(root, state, phase=phase, job="checking " + phase, out=None)
        # Use a new sampler master for the worker-configuration check. No ungated smoke in phase 1.
        for arm in arms:
            run_one(a, root, state, context, "hard_NR", MASTERS[1], arm, smoke=True)
        for key in CELLS:
            for seed in MASTERS:
                for arm in arms:
                    ident = (key, seed, arm)
                    if ident not in cache:
                        value = run_one(a, root, state, context, key, seed, arm)
                        cache[ident] = value
                    else:
                        require(seed == MASTERS[0] and arm in SPEED, "Unexpected parent reuse")
                        state["reused"] += 1
                        print("REUSED original", key, seed, arm)
                    if arm == "k0":
                        hashes = cache[ident][2]
                        for prior in MASTERS[:MASTERS.index(seed)]:
                            previous = cache[key, prior, "k0"][2]
                            require(hashes.keys() == previous.keys() and hashes != previous,
                                    f"{key}: identical K0 proposal sets or unpaired keys for {seed} and {prior}")
                    update(root, state, verified=state["verified"]+1, job=f"verified {key}/{seed}/{arm}", out=None)
                full = ("k0", "gated") if phase == "gated" else ("k0", "gated", "ungated")
                paired = {arm: cache[key, seed, arm] for arm in full}
                row = results.make_record(root, key, seed, paired)
                records[key, seed] = row
                results.summarize(root, list(records.values()))
                update(root, state, **{phase: state[phase]+1})
                print(f"{key} sampler={seed} K0={row['k0']:.4f} {phase}={row[phase]:.4f} "
                      f"delta={row[phase+'_delta']:+.4f} | {phase} {state[phase]}/{N}", flush=True)
    require(state["verified"] == 3*N and state["reused"] == 12
            and state["gated"] == state["ungated"] == N, "Incomplete multi-seed matrix")
    update(root, state, state="complete", job="all paired results verified", out=None)
    print("COMPLETE", root / "summary.csv")


def run(a, root):
    original_dir = a.experiment / original.SUBDIR
    require((original_dir / "state.json").is_file(), f"Missing current K20 pipeline in {original_dir}")
    root.mkdir(exist_ok=True)
    lock_path = a.experiment.parent / ("." + a.experiment.name + ".pipeline.lock")
    with (root / ".lock").open("a") as own:
        try:
            fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Seed queue already active. Use --status.")
        require(a.resume or not (root / "state.json").exists(), "Output already exists. Use --resume or --status.")
        state = dict(state="waiting", job="waiting for original FlowDrive 12/12 and lock release",
                     host=socket.gethostname(), pid=os.getpid(), verified=0, reused=0, gated=0, ungated=0)
        update(root, state)
        print("ARMED", root, "| waiting for 12/12 K20 | no GPU allocated while waiting", flush=True)
        try:
            with lock_path.open("a") as lock:
                prior = wait_for_pipeline(a, root, state, lock)
                while local_jobs(root):
                    update(root, state, job="waiting for another local FlowDrive simulation")
                    time.sleep(30)
                context = prepare(a, root, state, prior)
                run_grid(a, root, state, context)
        except BaseException as error:
            update(root, state, state="failed", error=repr(error))
            raise


def main():
    a = arguments()
    root = a.experiment / SUBDIR
    if a.status or a.watch:
        while show(root) and a.watch:
            time.sleep(15)
    else:
        run(a, root)


if __name__ == "__main__":
    main()
