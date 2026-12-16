"""Run the fixed 8 s WSD suite on one separate nuPlan node."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import socket
import sys
import time
import traceback

import matrix as m
from matrix import FAMILIES, CELLS, read, write, require
from fd_cohorts import load_cohorts


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(os.getenv("WSD_ROOT", "/home/data/wyk")))
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--r1-run", type=Path, help="Optional original Plan-R1 Hard NR run directory")
    p.add_argument("--score-dir", type=Path)
    p.add_argument("--manifest", type=Path, help="Archived DP/Flow inputs.json for cohort identities")
    p.add_argument("--overrides", type=Path, help="JSON paths per planner, see README")
    p.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7")
    p.add_argument("--r1-per-gpu", type=int, default=4, choices=(1, 2, 4, 8))
    p.add_argument("--per-gpu", type=int, default=1, choices=(1, 2, 4, 8))
    p.add_argument("--max-cpus", type=int, default=120)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue after validating existing jobs")
    mode.add_argument("--check-only", action="store_true", help="CPU preflight only, no simulation")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--watch", action="store_true", help="Refresh status every 15 seconds")
    a = p.parse_args()
    a.root = a.root.expanduser().resolve()
    data = Path(os.getenv("NUPLAN_DATA_ROOT") or a.root / "dataset/nuplan")
    exp = Path(os.getenv("NUPLAN_EXP_ROOT") or data / "exp")
    a.run_dir = (a.run_dir or exp / "nuplan_wsd6_1216").expanduser().resolve()
    return a


def status(folder):
    if not (folder / "state.json").is_file():
        print("Waiting for queue", folder)
        return "waiting"
    st = read(folder / "state.json")
    print(f"{st['state']} | {st['host']} pid={st['pid']} | {st['pairs']}/42 verified | {folder}")
    info = st.get("current") or {}
    if info:
        print(info.get("name", ""), info.get("stage", ""), info.get("action", ""))
        if info.get("out"):
            out = Path(info["out"])
            audits = list((out / "audit").glob("*.json"))
            done = sum("frames" in read(p) for p in audits)
            print(f"reported {done}/{info['n']} | audit files {len(audits)}/{info['n']} |", out / "console.log")
    if (folder / "summary.json").exists():
        print("planner     cell             K0       K20      delta   new_zero  rescued_zero")
        for r in read(folder / "summary.json"):
            print(f"{r['planner']:11} {r['cell']:10} {r['k0']:9.4f} {r['k20']:9.4f} {r['delta']:+10.4f}"
                  f" {r['new_zero']:8} {r['rescued_zero']:12}", "reused" if r["reused"] else "")
    for name, err in st["errors"].items():
        print("FAILED", name, err)
    return st["state"]


def make_plan(a):
    ids = a.gpus.split(",")
    require(all(x.isdigit() for x in ids) and len(ids) == len(set(ids)), "Invalid GPU list")
    entry, test, exp = m.r1_run.configure(a)
    score = m.score_spec((a.score_dir or a.root / m.r1_run.SCORE).expanduser())
    source = read(Path(score["config"]))["paths"]
    dp = (Path(source["root"]) / source["planner_dir"]).resolve(strict=True)
    previous = a.run_dir / "plan.json"
    saved = read(previous) if previous.is_file() and a.resume else None
    cohorts = saved["cohorts"] if saved and not a.manifest else load_cohorts(exp, a.manifest)
    require(set(cohorts) == set(CELLS), "Missing six-cell identities")
    for key in CELLS:
        split = key.split("_")[0]
        pairs = cohorts[key]["pairs"]
        require(len(pairs) == m.SPLITS[split][1] and pairs == cohorts[split + "_NR"]["pairs"]
                and [t for _, t in pairs] == cohorts[key]["filter"]["scenario_tokens"],
                f"Non-matching scene list {key}")
    base = dict(seed=m.SEED, score=score, dp=str(dp), entry=str(entry), exp=str(exp),
                maps=os.environ["NUPLAN_MAPS_ROOT"], source_sha=m.source_identity(),
                methods={name: m.method(name) for name in FAMILIES}, cohorts=cohorts,
                database={k: str(m.database(k, cohorts[k], test)) for k in CELLS})
    if saved:
        require(saved == base, "Resume protocol changed. Check paths, weights, devkit, code and cohort.")
    if not a.check_only and not saved:
        write(previous, base)
    print("WSD EMA", score["weights"], "| seed", m.SEED, "| hard 272 / random 261 / val 1118")
    return base


def schedule(a, base, overrides, rows, errors, progress):
    ready = {}
    for name in FAMILIES:
        progress(name=name, stage="preflight")
        try:
            v = m.preflight(a, base, name, overrides)
            if not a.check_only:
                spec = a.run_dir / (name + ".json")
                if spec.is_file():
                    require(read(spec)["signature"] == v["signature"], f"{name} assets changed")
                write(spec, dict(v, reuse={str(k): str(p) for k, p in v.get("reuse", {}).items()}))
            ready[name] = v
        except Exception as exc:
            errors[name] = str(exc)
            traceback.print_exc()
            progress(name=name, stage="preflight_failed")
    if a.check_only:
        return
    for name, v in ready.items():
        smoked = False
        for key in CELLS:
            try:
                if (name, key) != m.R1_PAIR and not smoked:
                    m.one_pair(a, base, v, key, True, progress)
                    smoked = True
                row = m.one_pair(a, base, v, key, False, progress)
                rows.append(row)
                m.summary(a.run_dir, rows)
                progress(name=name, stage=key + "_verified")
            except Exception as exc:
                errors[name] = f"{key} {exc}"
                traceback.print_exc()
                print("Moving to next independent planner. Fix this planner and use --resume.", flush=True)
                progress(name=name, stage=key + "_failed")
                break


def run(a):
    overrides = read(a.overrides) if a.overrides else {}
    require(isinstance(overrides, dict) and set(overrides) <= set(FAMILIES), "Bad planner overrides")
    rows, errors = [], {}
    if a.check_only:
        schedule(a, make_plan(a), overrides, rows, errors, lambda **kw: None)
        print("Preflight errors", errors)
        return int(bool(errors))
    m.train_guard(a.root)
    root = a.run_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another evaluation owns {root}")
        if not a.resume and any(p.name != ".lock" for p in root.iterdir()):
            raise SystemExit(f"Existing evaluation at {root}. Use --resume.")
        if a.resume and not (root / "plan.json").exists():
            require(not any((root / name).exists() for name in FAMILIES), "Missing plan.json for old jobs")
        state = dict(host=socket.gethostname(), pid=os.getpid(), gpus=a.gpus, errors=errors)

        def progress(state_name="running", **current):
            write(root / "state.json", dict(state, state=state_name, pairs=len(rows), current=current))

        progress(stage="checking_paths_and_cohorts")
        try:
            base = make_plan(a)
            schedule(a, base, overrides, rows, errors, progress)
            m.summary(root, rows)
            good = len(rows) == len(CELLS)*len(FAMILIES) and not errors
            progress("complete" if good else "incomplete")
            status(root)
            return 0 if good else 1
        except BaseException as exc:
            errors["queue"] = repr(exc)
            progress("interrupted")
            raise


def main():
    a = arguments()
    if a.status or a.watch:
        while True:
            if a.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            result = status(a.run_dir)
            if not a.watch or result not in ("running", "waiting"):
                return 0
            time.sleep(15)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
