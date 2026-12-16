"""Show verified results and first-frame coverage for the selected FlowDrive run."""
import argparse
import json
import os
from pathlib import Path

from report import CHALLENGE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", nargs="?", type=Path, help="RUN_DIR printed at launch, default latest")
    root = p.parse_args().run_dir
    if not root:
        data = Path(os.getenv("NUPLAN_DATA_ROOT") or "/home/data/wyk/dataset/nuplan")
        exp = Path(os.getenv("NUPLAN_EXP_ROOT") or data / "exp") / "flowdrive_k0"
        root = max((d for d in exp.glob("*") if d.is_dir() and (d / "queue.json").exists()), default=None)
    if not root or not (root / "queue.json").exists():
        p.error("No FlowDrive queue found. Pass the RUN_DIR printed at launch.")
    print(f"RUN_DIR={root}")
    for stage, mode in json.loads((root / "queue.json").read_text()):
        out = root / stage / CHALLENGE[mode] / "test14-hard"
        result = out / "result.json"
        label = f"{stage}_{mode}"
        if result.exists():
            row = json.loads(result.read_text())
            delta = "" if stage == "smoke" else f" | delta vs paper {row['delta_vs_paper']:+.4f}"
            print(f"{label:10} verified {row['matched_scenarios']} | {row['score']:.4f}/100{delta}")
        elif (out / "protocol.json").exists():
            n = len(json.loads((out / "protocol.json").read_text())["tokens"])
            first = len(list((out / "audit").glob("*.json")))
            print(f"{label:10} unverified | first frames {first}/{n} | log {out / 'console.log'}")
        else:
            print(f"{label:10} not started")


if __name__ == "__main__":
    main()
