#!/usr/bin/env python3
"""Summarize completed launch_only cells and retain immutable paired diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4


DEFAULT_OUT = "/home/data/wyk/dataset/nuplan/exp/b4096_launch_gate_1210"
DEFAULT_REPO = Path(__file__).resolve().parents[2]
PHASE_A = ("flow_hard_R", "flow_random_R", "dp_hard_R", "dp_random_R", "flow_random_NR")
PHASE_B = ("dp_hard_NR", "flow_hard_NR", "dp_random_NR", "dp_val_R", "dp_val_NR", "flow_val_R", "flow_val_NR")
CELLS = PHASE_A + PHASE_B
METRICS = {"NC": "no_ego_at_fault_collisions", "DAC": "drivable_area_compliance",
           "Prog": "ego_is_making_progress", "TTC": "time_to_collision_within_bound"}
A = {
    "beba883bb6285cee": {"dp_hard_R", "flow_hard_R"},
    "f00be015e344557c": {"flow_random_R"},
    "38e301b3cbad5707": {"flow_random_R", "flow_random_NR"},
    "230a1a270a105821": {"flow_hard_R"},
    "6f2ce5e5530b5e3c": {"flow_hard_R"},
    "098144ba356652a5": {"dp_random_R"},
    "c136ba64909b5ffe": {"dp_hard_R"},
}
B = ("a1a3d628e53c5d75", "7803717ee46c58cc", "7d365cae2cd45ad8",
     "d4edda3ab1d75034", "4095fd4af9a45b18", "ae0ace575c775f82",
     "d417ec1ee7295c5f", "20f2e6f4bf3f5e80", "a88f9e60e43c5ebc")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def fnum(x, signed=False):
    if not numeric(x):
        return "NA"
    return format(x, "+.4f" if signed else ".4f")


def run_path(value):
    path = Path(value)
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(f"Missing absolute simulation run directory: {path}")
    return path.resolve()


def check_score(actual, expected, label):
    if not numeric(actual) or not 0 <= actual <= 100:
        raise ValueError(f"{label}: missing or invalid official final_score")
    if expected is not None and (not numeric(expected) or abs(actual - expected) > .000101):
        raise ValueError(f"{label}: final_score {actual} differs from reference {expected}")


def gate_counts(run, mode, count):
    paths = sorted((run / "refinement_audit").glob("*.json"))
    if len(paths) != count:
        raise ValueError(f"{mode} has {len(paths)}/{count} first-frame audit files")
    gated = 0
    times = Counter()
    for path in paths:
        row = read(path)
        flag = row.get("speed_gated")
        if (type(flag) is not bool or row.get("speed_gate_mode", "all") != mode
                or type(row.get("timestamp_us")) is not int):
            raise ValueError(f"{mode} has an invalid flag, mode or timestamp at {path.name}")
        times[row["timestamp_us"]] += 1
        gated += int(flag)
    return {"gated": gated, "n": count, "pct": 100 * gated / count}, times


def summarize_cell(key, entry, done, directory, analyzer):
    launch = run_path(done["run"])
    paths = {arm: run_path(entry[arm]) for arm in ("k0", "all")}
    if entry.get("v0"):
        paths["v0"] = run_path(entry["v0"])
    for arm in ("k0", "all"):
        if done.get(arm) is not None and run_path(done[arm]) != paths[arm]:
            raise ValueError(f"{key}: done.json and inputs.json disagree on {arm}")
    if launch in paths.values():
        raise ValueError(f"{key}: launch_only output equals a reference run")
    cmd = [sys.executable, str(analyzer), "--output-dir", str(directory)]
    for arm, path in paths.items():
        cmd.extend(["--pair", f"{arm}::{path}::{launch}"])
    directory.mkdir()
    with (directory / "analyzer.log").open("w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc:
        detail = (directory / "analyzer.log").read_text(errors="replace").splitlines()
        raise ValueError(f"{key}: paired analyzer exited {rc}; {detail[-1] if detail else 'see analyzer.log'}")
    scores, metrics, zeros, rows = {}, {}, {}, {}
    cohort = None
    for arm in paths:
        report = read(directory / f"{arm}_summary.json")
        a, b = report["official_final_score_k0"], report["official_final_score_k20"]
        check_score(a, entry.get(f"{arm}_score"), f"{key}/{arm}")
        check_score(b, scores.get("launch"), f"{key}/launch")
        scores[arm], scores["launch"] = a, b
        metrics[arm] = {short: None for short in METRICS}
        for item in report["submetric_summary"]:
            for short, name in METRICS.items():
                if item["metric"] == name and item["count"] == report["num_scenarios"]:
                    metrics[arm][short] = item["delta"]
        decomp = report["mean_contribution_decomposition"]
        zeros[arm] = {"new": decomp["new_zero_count"], "rescued": decomp["rescued_zero_count"]}
        with (directory / f"{arm}_paired.csv").open(newline="", encoding="utf-8") as stream:
            source = list(csv.DictReader(stream))
        ids = {(r["log_name"], r["scenario"]) for r in source}
        if (not ids or len(ids) != len(source) or len(ids) != report["num_scenarios"]
                or (cohort is not None and ids != cohort)):
            raise ValueError(f"{key}: paired cohort differs for {arm}")
        cohort = ids
        for r in source:
            token = r["scenario"]
            if token not in A and token not in B:
                continue
            ident = (r["log_name"], token)
            item = rows.setdefault(ident, {"group": "A" if token in A else "B", "token": token,
                                          "log": r["log_name"], "cell": key, "scores": {}, "progress": {}})
            item["scores"][arm] = float(r["k0"])
            item["scores"]["launch"] = float(r["k20"])
            for source_arm, suffix in ((arm, "k0"), ("launch", "k20")):
                value = r.get(f"{METRICS['Prog']}_{suffix}")
                item["progress"][source_arm] = float(value) if value not in (None, "") else None
    count = len(cohort)
    check_score(scores["launch"], done.get("score"), f"{key}/receipt")
    digest = hashlib.sha256(json.dumps(sorted(cohort), separators=(",", ":")).encode()).hexdigest()
    if (done.get("n", count) != count or done.get("cohort_sha256", digest) != digest
            or done.get("key", key) != key or done.get("state", "complete") != "complete"):
        raise ValueError(f"{key}: result differs from the completed receipt")
    audit = None
    if key.startswith("flow_"):
        try:
            old, t0 = gate_counts(paths["all"], "all", count)
            new, t1 = gate_counts(launch, "launch_only", count)
            if t0 != t1:
                raise ValueError("first-frame timestamp multisets differ between arms")
            audit = {"all": old, "launch": new, "delta_pp": new["pct"] - old["pct"]}
        except (ValueError, KeyError, OSError) as exc:
            audit = {"error": str(exc)}
    scores["old"] = entry.get("old_score")
    return {"status": "done", "n": count, "scores": scores, "metrics": metrics, "zeros": zeros,
            "audit": audit, "cases": list(rows.values()),
            "paths": {**{a: str(p) for a, p in paths.items()}, "launch": str(launch)}}


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |" for r in rows]


def progress_rollup(cells):
    groups = {}
    for label, keys in (("Phase A", PHASE_A), ("Phase B", PHASE_B), ("全矩阵", CELLS)):
        scores = [cells[k]["scores"] for k in keys if cells[k]["status"] == "done"]
        n = len(scores)
        group = {"completed": n, "planned": len(keys)}
        for arm in ("k0", "all"):
            deltas = [r["launch"] - r[arm] for r in scores]
            group[arm] = {"positive": sum(d > 0 for d in deltas),
                          "mean_delta": math.fsum(deltas) / n if n else None}
        groups[label] = group
    return groups


def md_report(cells, rollup):
    main, diagnostics, audits, cases = [], [], [], []
    for key, cell in cells.items():
        s = cell["scores"]
        header = [key, cell["status"], cell.get("n", "—"), fnum(s.get("k0")),
                  fnum(s.get("old")), fnum(s.get("all")), fnum(s.get("launch"))]
        if cell["status"] != "done":
            main.append(header + ["—"] * 7)
            continue
        def delta(arm):
            return fnum(s["launch"] - s[arm], True)
        def zero(arm):
            z = cell["zeros"][arm]
            return f"{z['new']} / {z['rescued']}"
        main.append(header + [delta("k0"), delta("all")] +
                    [fnum(cell["metrics"]["k0"][name], True) for name in METRICS] + [zero("k0")])
        for arm in ("all", "v0"):
            if arm not in s:
                diagnostics.append([key, arm] + ["NA"] * 7)
                continue
            diagnostics.append([key, arm, fnum(s[arm]), delta(arm)] +
                               [fnum(cell["metrics"][arm][name], True) for name in METRICS] + [zero(arm)])
        aud = cell["audit"]
        if aud:
            if "error" in aud:
                audits.append([key, "NA", "NA", "NA", aud["error"]])
            else:
                def show(arm):
                    a = aud[arm]
                    return f"{a['gated']}/{a['n']} ({a['pct']:.2f}%)"
                audits.append([key, show("all"), show("launch"), fnum(aud["delta_pp"], True), "通过"])
        cases.extend(cell["cases"])
    lines = ["# B4096 launch_only 闭环汇总", "",
             "总分取聚合 parquet 的官方 final_score（0–100）。主表的子指标为 launch_only 相对 K0 的逐场景配对均值变化；新增归零和救回同样相对 K0。", ""]
    lines += table(["格", "状态", "N", "K0", "旧 S10-G vmin=0", "B4096 all", "B4096 launch_only",
                    "Δ vs K0", "Δ vs all", "ΔNC", "ΔDAC", "ΔProg", "ΔTTC", "新增零 / 救回"], main)
    lines += ["", "各格等权，正格数与均值只统计已有完整配对总分的格。", ""]
    lines += table(["范围", "完成 / 计划", "正格数 vs K0", "平均 Δ vs K0", "正格数 vs all", "平均 Δ vs all"], [
        [label, f"{g['completed']}/{g['planned']}",
         f"{g['k0']['positive']}/{g['completed']}" if g["completed"] else "NA",
         fnum(g["k0"]["mean_delta"], True),
         f"{g['all']['positive']}/{g['completed']}" if g["completed"] else "NA", fnum(g["all"]["mean_delta"], True)]
        for label, g in rollup.items()
    ])
    lines += ["", "## 同一 B4096 权重的对照", "",
              "all 为 vmin=1.5；v0 为 B4096 vmin=0。各列变化均相对该行对照。NA 表示缺少可核验的数据。", ""]
    lines += table(["格", "对照", "对照总分", "Δ总分", "ΔNC", "ΔDAC", "ΔProg", "ΔTTC", "新增零 / 救回"], diagnostics)
    lines += ["", "## Flow 首帧跳过比例", "",
              "分子是 speed_gated 为真的首帧记录数，分母是配对场景数。核对同一批场景、audit 数量与两臂首帧时间戳集合（含重数）。", ""]
    lines += table(["格", "all", "launch_only", "变化（百分点）", "核验"], audits)
    lines += ["", "## A / B 定点案例", "",
              "Prog 为 ego_is_making_progress（0–100）。逐例按场景配对。NA 表示缺记录。", ""]
    case_rows = []
    for row in sorted(cases, key=lambda r: (r["group"],r["token"],r["cell"],r["log"])):
        s, p = row["scores"], row["progress"]
        case_rows.append([row["group"], row["token"], row["cell"]] +
                         [fnum(s.get(a)) for a in ("k0", "v0", "all", "launch")] +
                         [fnum(p.get(a)) for a in ("k0", "v0", "all", "launch")])
    for token, keys in A.items():
        for key in sorted(keys):
            if not any(r["cell"] == key and r["token"] == token for r in cases):
                status = "未匹配" if cells[key]["status"] == "done" else cells[key]["status"]
                case_rows.append(["A", token, key, status] + ["NA"] * 7)
    for token in B:
        if not any(r["token"] == token for r in cases):
            case_rows.append(["B", token, "已完成格中尚未匹配"] + ["NA"] * 8)
    lines += table(["组", "token", "格", "K0", "B4096 v0", "all", "launch_only", "K0 Prog", "v0 Prog", "all Prog", "launch Prog"], case_rows)
    for key, cell in cells.items():
        if cell.get("error"):
            lines.extend(["", f"- {key}：{cell['error']}"])
    return "\n".join(lines) + "\n"


def publish_link(link, target):
    temp = link.parent / (".link-" + uuid4().hex)
    temp.symlink_to(target)
    os.replace(temp, link)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("OUT", DEFAULT_OUT)))
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    args = parser.parse_args()
    out = args.out.resolve()
    analyzer = args.repo.resolve() / "scripts/analyze_reactive_failures.py"
    if not analyzer.is_file():
        parser.error(f"Missing analyzer: {analyzer}")
    archives = out / "diagnosis" / "snapshots"
    archives.mkdir(parents=True, exist_ok=True)
    with (archives.parent / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inputs = read(out / "inputs.json")
        cells = {}
        stage = Path(tempfile.mkdtemp(prefix=".build-", dir=archives))
        try:
            for key in CELLS:
                entry = inputs.get(key, {})
                receipt = out / "cells" / key / "done.json"
                scores = {a: entry.get(a + "_score") for a in ("k0","old","all")}
                cells[key] = {"status": "pending", "scores": scores}
                if receipt.is_file():
                    try:
                        cells[key] = summarize_cell(key, entry, read(receipt), stage / key, analyzer)
                    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
                        cells[key] = {"status": "ERROR", "scores": scores, "error": str(exc)}
            rollup = progress_rollup(cells)
            report = md_report(cells, rollup)
            (stage / "summary.md").write_text(report, encoding="utf-8")
            (stage / "summary.json").write_text(json.dumps({"cells": cells, "rollup": rollup}, indent=2, ensure_ascii=False, allow_nan=False) +
                                                "\n", encoding="utf-8")
            dest = archives / uuid4().hex
            stage.rename(dest)
            publish_link(archives.parent / "current", Path("snapshots") / dest.name)
            for name in ("summary.md", "summary.json"):
                publish_link(out / name, Path("diagnosis/current") / name)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    print(report)
    return int(any(c["status"] == "ERROR" or "error" in (c.get("audit") or {}) for c in cells.values()))


if __name__ == "__main__":
    raise SystemExit(main())
