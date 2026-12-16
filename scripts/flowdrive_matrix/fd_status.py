"""Read-only progress and verified paired scores for a FlowDrive K0/K20 queue."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from fd_horizon import matrix_dir


def _read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _latest(native_4s=False):
    data = Path(os.getenv("NUPLAN_DATA_ROOT") or "/home/data/wyk/dataset/nuplan")
    base = Path(os.getenv("NUPLAN_EXP_ROOT") or data / "exp") / matrix_dir(native_4s)
    # Avoid recursively walking every simulation log directory on shared storage.
    plan = max(base.glob("*/plan.json"), key=lambda p: (_mtime(p), str(p)), default=None)
    return plan.parent if plan else None


def _valid(value):
    return type(value) in (int, float) and math.isfinite(value)


def _score(value):
    return f"{value:.4f}" if _valid(value) else "--"


def _progress(out, count):
    protocol = _read(out / "protocol.json")
    tokens = set(protocol.get("tokens") or [])
    first = {p.stem for p in (out / "audit").glob("*.json")}
    now = time.time()
    logs = {}
    for path in (out / "simulation_log").rglob("*.xz"):
        for suffix in (".msgpack.xz", ".pkl.xz"):
            if path.name.endswith(suffix):
                token = path.name[:-len(suffix)]
                if not tokens or token in tokens:
                    logs[token] = max(logs.get(token, 0), _mtime(path))
                break
    if tokens:
        first &= tokens
    total = len(tokens) or count or protocol.get("count") or "?"
    recent = sum(now - 300 <= timestamp <= now for timestamp in logs.values())
    print(f"First frames {len(first)}/{total} | Simulation logs {len(logs)}/{total} | "
          f"Last 5 min {recent} logs ({recent / 5:.2f}/min)")
    print(f"Log: {out / 'console.log'}")


def show(root, native_4s=False):
    root = root or _latest(native_4s)
    if not root:
        print(f"Waiting for {matrix_dir(native_4s)}/*/plan.json ...")
        return None
    state = _read(root / "state.json")
    status = state.get("state", "unknown")
    print(f"RUN_DIR={root}")
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | State: {status} | Job: {state.get('job') or '--'}")
    if state.get("error"):
        print(f"Error: {state['error']}")
    cells = _read(root / "plan.json").get("cells", [])
    summary = _read(root / "summary.json")
    active = Path(state["out"]) if state.get("out") else None
    counts, started = {}, []
    verified = 0
    if not cells:
        print("Waiting for plan.json ...")
    else:
        print(f"{'Cell':<15} {'K0':>9} {'K20':>9} {'Delta':>10}  Reuse K0  Pair")
    for cell in cells:
        key = cell["key"]
        pair = summary.get(key) or {}
        valid = all(_valid(pair.get(k)) for k in ("k0", "k20", "delta"))
        verified += int(valid)
        scores = []
        for name in ("k0", "k20"):
            out = Path(cell[name])
            counts[out] = cell["count"]
            scores.append(_score(pair[name] if valid else _read(out / "result.json").get("score")))
            if active is None and not (name == "k0" and cell.get("reused")):
                timestamp = _mtime(out / "protocol.json")
                if timestamp:
                    started.append((timestamp, out))
        delta = f"{pair['delta']:+.4f}" if valid else "--"
        reuse = "yes" if cell.get("reused") else "no"
        label = "verified" if valid else "unverified"
        print(f"{key:<15} {scores[0]:>9} {scores[1]:>9} {delta:>10}  {reuse:<8}  {label}")
        if pair.get("first_frame_mismatches"):
            print(f"  WARNING: {pair['first_frame_mismatches']} native first-frame hash differences")
    if cells:
        print(f"Verified pairs {verified}/{len(cells)}")
    if active is None and started:
        active = max(started)[1]
    if active:
        _progress(active, counts.get(active))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-4s", action="store_true", help="Select latest native 4 s queue")
    parser.add_argument("--run-dir", type=Path, help="Queue directory (default: most recent plan)")
    parser.add_argument("--watch", type=int, nargs="?", const=10, metavar="SECONDS",
                        help="Refresh until the queue completes or fails (default interval: 10)")
    args = parser.parse_args()
    if args.watch is not None and args.watch < 1:
        parser.error("--watch must be a positive number of seconds")
    try:
        while True:
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            status = show(args.run_dir, args.native_4s)
            sys.stdout.flush()
            if not args.watch or status in ("failed", "complete"):
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
