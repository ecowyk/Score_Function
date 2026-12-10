#!/usr/bin/env python3
"""Pure-CPU 12-cell decoupled summary + paired failure diagnosis for B4096 (vmin=0.0)."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAUNCH1210_DIR = REPO / "scripts" / "launch_gate_1210"
for entry in (str(REPO), str(REPO / "scripts"), str(LAUNCH1210_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

ALL_12 = [
    "dp_val_R", "dp_val_NR", "dp_random_R", "dp_random_NR", "dp_hard_R", "dp_hard_NR",
    "flow_val_R", "flow_val_NR", "flow_random_R", "flow_random_NR", "flow_hard_R", "flow_hard_NR",
]
EXISTING_V0 = {
    "dp_hard_R": 69.8511,
    "dp_random_R": 83.9287,
    "flow_hard_R": 68.0551,
    "flow_random_R": 82.5630,
}
DAC_WATCH = [
    ("0409c3925f245965", "low_magnitude_speed"),
    ("281b1fe38bdc5467", "starting_right_turn"),
    ("38e301b3cbad5707", "starting_left_turn"),
    ("33624e1585945551", "high_lateral_acceleration"),
    ("f3895453b6c35e51", "traversing_pickup_dropoff"),
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_parquet(run_dir):
    pqs = [p for p in sorted(Path(run_dir).rglob("*weighted_average_metrics*.parquet"))
           if "smoke" not in str(p).lower()]
    return pqs[-1] if pqs else None


def load_scores(run_dir):
    import pandas as pd
    pq = find_parquet(run_dir)
    if pq is None:
        return None
    df = pd.read_parquet(pq)
    if "log_name" in df.columns:
        df = df[df["log_name"].notna()].copy()
    else:
        df = df[df["scenario"].notna() & (df["scenario"] != "final_score")].copy()
    return df.set_index("scenario")


def audit_disp(audit_dir):
    p = Path(audit_dir) / "refinement_audit"
    if not p.is_dir():
        return {}
    out = {}
    for fp in sorted(p.glob("*.json")):
        d = read_json(fp)
        tok = d.get("scenario_token") or d.get("token") or fp.stem
        out[str(tok)] = {
            "xy": float(d.get("mean_xy_change_m", 0.0)),
            "gated": bool(d.get("speed_gated", False)),
        }
    return out


def stats_line(vals):
    if not vals:
        return "n=0"
    s = sorted(vals)
    p90 = s[min(len(s) - 1, int(0.9 * (len(s) - 1)))]
    return f"n={len(s)} mean={sum(s)/len(s):.4f} med={statistics.median(s):.4f} P90={p90:.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/home/data/wyk/dataset/nuplan/exp/b4096_vmin0_rest8_1210")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    inputs = read_json(out / "inputs.json")

    v0_scores = dict(EXISTING_V0)
    v0_runs = {}
    for key, row in inputs.items():
        if row.get("v0"):
            v0_runs[key] = row["v0"]
    new_done = {}
    for key in ALL_12:
        done_file = out / "cells" / key / "done.json"
        if done_file.is_file():
            rec = read_json(done_file)
            v0_scores[key] = float(rec["score"])
            v0_runs[key] = rec["run"]
            new_done[key] = rec

    # Run paired diagnosis for newly completed cells
    diag_dir = out / "diag"
    diag_dir.mkdir(parents=True, exist_ok=True)
    pair_args = []
    for key, rec in sorted(new_done.items()):
        pair_args.extend(["--pair", f"{key}::{rec['k0']}::{rec['run']}"])
    diag_overview = {}
    if pair_args:
        cmd = [sys.executable, str(REPO / "scripts/analyze_reactive_failures.py"),
               *pair_args, "--output-dir", str(diag_dir)]
        subprocess.run(cmd, check=False)
        ov = diag_dir / "overview.json"
        if ov.is_file():
            for item in read_json(ov):
                diag_overview[item["label"]] = item

    lines = [
        "# S10-G-B4096 (vmin=0.0) 12 格解耦总表与分项诊断",
        "",
        f"- 输出目录：`{out}`",
        f"- 进度：已有 4 个历史 R 格 + 本轮新完成 **{len(new_done)}/8** 格（合计 **{len(v0_scores)}/12** 格）",
        "",
        "## 1. 完整 12 格解耦总表",
        "",
        "| 格 | K0 | 旧 S10-G (v0) | **B4096 (v0)** | B4096 (v1.5) | Δ(B4096_v0−K0) | **Δ(B4096_v0−旧S10G)** | **Δ(v1.5−v0)** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    d_k0_all, d_old_all, d_gate_all = [], [], []
    d_k0_r, d_k0_nr = [], []
    pos_all, pos_r, pos_nr = 0, 0, 0

    for key in ALL_12:
        row = inputs[key]
        k0 = float(row["k0_score"])
        old = float(row["old_score"])
        v15 = float(row["all_score"])
        v0 = v0_scores.get(key)
        if v0 is None:
            lines.append(f"| `{key}` | {k0:.4f} | {old:.4f} | *待跑* | {v15:.4f} | — | — | — |")
        else:
            dk0 = v0 - k0
            dold = v0 - old
            dgate = v15 - v0
            d_k0_all.append(dk0)
            d_old_all.append(dold)
            d_gate_all.append(dgate)
            if dk0 > 0:
                pos_all += 1
            if key.endswith("_R"):
                d_k0_r.append(dk0)
                if dk0 > 0:
                    pos_r += 1
            else:
                d_k0_nr.append(dk0)
                if dk0 > 0:
                    pos_nr += 1
            lines.append(
                f"| `{key}` | {k0:.4f} | {old:.4f} | **{v0:.4f}** | {v15:.4f} | "
                f"{dk0:+.4f} | {dold:+.4f} | {dgate:+.4f} |"
            )

    lines.append("")
    if d_k0_all:
        lines.append(f"- **全部已完 ({len(d_k0_all)}/12)**：`B4096(v0)` 正格 **{pos_all}/{len(d_k0_all)}**，平均 Δ vs K0 = **`{sum(d_k0_all)/len(d_k0_all):+.4f}`**，纯权重升级均值 `Δ(B4096_v0−旧S10G)` = **`{sum(d_old_all)/len(d_old_all):+.4f}`**，纯门控均值 `Δ(v1.5−v0)` = **`{sum(d_gate_all)/len(d_gate_all):+.4f}`**")
    if d_k0_r:
        lines.append(f"- **Reactive ({len(d_k0_r)}/6)**：`B4096(v0)` 正格 **{pos_r}/{len(d_k0_r)}**，平均 Δ = **`{sum(d_k0_r)/len(d_k0_r):+.4f}`**")
    if d_k0_nr:
        lines.append(f"- **Non-Reactive ({len(d_k0_nr)}/6)**：`B4096(v0)` 正格 **{pos_nr}/{len(d_k0_nr)}**，平均 Δ = **`{sum(d_k0_nr)/len(d_k0_nr):+.4f}`**")

    if diag_overview:
        lines.extend([
            "",
            "## 2. 本轮新完成格分项子指标 Δ（0–100，B4096 v0 − K0）",
            "",
            "| 格 | 总分 Δ | NC | DAC | Prog | TTC | 舒适 | 路线 | 新增归零 | 救回 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for key in ALL_12:
            if key not in diag_overview:
                continue
            item = diag_overview[key]
            sub = {row["metric"]: float(row["delta"]) for row in item.get("submetric_summary", [])}
            decomp = item.get("mean_contribution_decomposition", {})
            k0_v = item.get("official_final_score_k0")
            k20_v = item.get("official_final_score_k20")
            if k0_v is None:
                k0_v = float(item.get("scenario_mean_k0", 0.0))
            if k20_v is None:
                k20_v = float(item.get("scenario_mean_k20", 0.0))
            nz = int(decomp.get("new_zero_count", 0))
            nzi = float(decomp.get("new_zero_contribution", 0.0))
            rs = int(decomp.get("rescued_zero_count", 0))
            rsi = float(decomp.get("rescued_zero_contribution", 0.0))
            lines.append(
                f"| `{key}` | {k20_v - k0_v:+.4f} | "
                f"{sub.get('no_ego_at_fault_collisions', 0.0):+.2f} | "
                f"{sub.get('drivable_area_compliance', 0.0):+.2f} | "
                f"{sub.get('ego_is_making_progress', 0.0):+.2f} | "
                f"{sub.get('time_to_collision_within_bound', 0.0):+.2f} | "
                f"{sub.get('ego_is_comfortable', 0.0):+.2f} | "
                f"{sub.get('ego_progress_along_expert_route', 0.0):+.2f} | "
                f"{nz} ({nzi:+.2f}) | {rs} ({rsi:+.2f}) |"
            )

    # Flow random_NR spotlight (DAC tokens + same-denominator displacement)
    if "flow_random_NR" in new_done:
        lines.extend(["", "## 3. `Flow test14-random NR` 重点核对（DAC Token + 同口径位移）", ""])
        rec = new_done["flow_random_NR"]
        k0_df = load_scores(rec["k0"])
        v15_df = load_scores(rec["all"])
        v0_df = load_scores(rec["run"])
        if k0_df is not None and v15_df is not None and v0_df is not None:
            lines.append("| Token | Scenario Type | K0 | B4096 v1.5 | **B4096 v0** |")
            lines.append("|---|---|---:|---:|---:|")
            for tok, stype in DAC_WATCH:
                if tok in v0_df.index:
                    lines.append(
                        f"| `{tok}` | {stype} | {k0_df.loc[tok,'score']*100:.2f} | "
                        f"{v15_df.loc[tok,'score']*100:.2f} | **{v0_df.loc[tok,'score']*100:.2f}** |"
                    )
        a_v15 = audit_disp(rec["all"])
        a_v0 = audit_disp(rec["run"])
        if a_v15 and a_v0:
            common = sorted(set(a_v15) & set(a_v0))
            mov = [t for t in common if not a_v15[t]["gated"]]
            gat = [t for t in common if a_v15[t]["gated"]]
            lines.extend([
                "",
                "### 同口径首帧位移 `mean_xy_change_m`（按 `B4096 v1.5` 掩码拆分）",
                f"- `B4096 v0` 全部 {stats_line([a_v0[t]['xy'] for t in common])}",
                f"- `B4096 v0` 放行子集 {stats_line([a_v0[t]['xy'] for t in mov])}",
                f"- `B4096 v0` 跳过子集 {stats_line([a_v0[t]['xy'] for t in gat])}",
                f"- `B4096 v1.5` 放行子集 {stats_line([a_v15[t]['xy'] for t in mov])}",
            ])

    text = "\n".join(lines) + "\n"
    (out / "SUMMARY.md").write_text(text, encoding="utf-8")
    (out / "SUMMARY.json").write_text(
        json.dumps({"v0_scores": v0_scores, "new_done": new_done}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(text, flush=True)


if __name__ == "__main__":
    main()
