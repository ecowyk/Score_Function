#!/usr/bin/env python3
"""3-second pure-CPU same-denominator displacement audit (old S10-G vs B4096 v1.5 vs B4096 v0)."""
import json
from pathlib import Path
import statistics

EXP = Path("/home/data/wyk/dataset/nuplan/exp")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_audits(run_dir):
    adir = Path(run_dir) / "refinement_audit"
    if not adir.is_dir():
        return {}
    out = {}
    for fp in sorted(adir.glob("*.json")):
        d = read_json(fp)
        tok = str(d.get("scenario_token") or d.get("token") or fp.stem)
        out[tok] = (float(d.get("mean_xy_change_m", 0.0)), bool(d.get("speed_gated", False)))
    return out


def summarize(vals):
    s = sorted(vals)
    p90 = s[min(len(s) - 1, int(0.9 * (len(s) - 1)))]
    return f"n={len(s):3d} | mean={sum(s)/len(s):.4f} m | median={statistics.median(s):.4f} m | P90={p90:.4f} m | max={s[-1]:.4f} m"


def find_old_s10g_flow_random_nr():
    roots = [
        EXP / "decision_eval_1209/old_s10g_vmin0",
        EXP / "reactive_diag_main_lowgain_20261208",
        EXP / "decision_eval_1209",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        for summary in sorted(root.rglob("*_summary.json")):
            try:
                d = read_json(summary)
            except Exception:
                continue
            k20 = d.get("official_final_score_k20") or d.get("scenario_mean_k20")
            src = str(d.get("sources", {}).get("k20_parquet", ""))
            if k20 is not None and abs(float(k20) - 87.4049) < 0.01 and src:
                run = Path(src).parent.parent
                if (run / "refinement_audit").is_dir():
                    return run
    return None


def main():
    inputs = read_json(EXP / "b4096_launch_gate_1210/inputs.json")
    v15_dir = Path(inputs["flow_random_NR"]["all"])
    old_dir = find_old_s10g_flow_random_nr()
    v0_done = EXP / "b4096_vmin0_rest8_1210/cells/flow_random_NR/done.json"
    v0_dir = Path(read_json(v0_done)["run"]) if v0_done.is_file() else None

    a_v15 = load_audits(v15_dir)
    a_old = load_audits(old_dir) if old_dir else {}
    a_v0 = load_audits(v0_dir) if v0_dir else {}
    print(f"B4096 v1.5 dir: {v15_dir} ({len(a_v15)} audits)")
    print(f"Old S10-G  dir: {old_dir} ({len(a_old)} audits)")
    if v0_dir:
        print(f"B4096 v0   dir: {v0_dir} ({len(a_v0)} audits)")

    common = sorted(set(a_v15) & set(a_old))
    if not common:
        raise SystemExit("Could not find overlapping Flow random_NR audits.")
    mov = [t for t in common if not a_v15[t][1]]
    gat = [t for t in common if a_v15[t][1]]
    print(f"\nPaired={len(common)} | B4096_v15 moving={len(mov)} | gated={len(gat)}\n")
    for label, subset in (("ALL 261", common), (f"MOVING {len(mov)} (v>=1.5)", mov), (f"GATED {len(gat)} (v<1.5)", gat)):
        print(f"=== {label} ===")
        print("  Old S10-G (v0)  :", summarize([a_old[t][0] for t in subset]))
        print("  B4096 (v1.5 all):", summarize([a_v15[t][0] for t in subset]))
        if a_v0 and all(t in a_v0 for t in subset):
            print("  B4096 (v0)      :", summarize([a_v0[t][0] for t in subset]))


if __name__ == "__main__":
    main()
