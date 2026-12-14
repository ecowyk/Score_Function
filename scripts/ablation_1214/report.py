"""Read only paired nuPlan aggregates and publish the 1214 ablation summaries."""
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

METRICS = {
    "NC": "no_ego_at_fault_collisions",
    "DAC": "drivable_area_compliance",
    "Prog": "ego_is_making_progress",
    "TTC": "time_to_collision_within_bound",
    "Comfort": "ego_is_comfortable",
    "Route": "ego_progress_along_expert_route",
}
VARIANTS = ("dp_native_frozen_nbr", "dp_native_joint", "ours")
SCOPES = {"all_frames": "全帧", "first_frame": "各场景首帧",
          "unavailable": "无记录", "disabled": "未启用"}
ZERO_TOL = 1e-6  # On the 0–100 scale, as in analyze_reactive_failures.py.


def _smoke(path):
    return "smoke" in str(path).lower() or "smoke" in str(path.resolve()).lower()


def official_parquet(run, aggregate_dir=None):
    """Never recursively select a smoke test, stale attempt, or another run's result."""
    root = Path(run)
    folder = root / (aggregate_dir or "aggregator_metric")
    if _smoke(folder) or root.resolve() not in folder.resolve().parents:
        raise ValueError(f"Invalid aggregate directory (smoke or outside run): {folder}")
    choices = [p for p in folder.glob("*.parquet") if not _smoke(p) and p.is_file()]
    if len(choices) != 1 or choices[0].resolve().parent != folder.resolve():
        raise ValueError(f"{folder}: expected one local non-smoke aggregate, found {len(choices)}")
    return choices[0]


def read_aggregate(run, n):
    """Return the Hydra config, indexed 0–100 values, runner identities and official score."""
    import pandas as pd

    from scripts.evaluate_native_score_queue import read_completed_run

    if type(n) is not int or n < 1:
        raise ValueError("Positive cohort size required")
    run = Path(run)
    if _smoke(run):
        raise ValueError(f"Refusing smoke benchmark: {run}")
    cfg, runner_keys = read_completed_run(run, n)
    runner = run / cfg.get("runner_report_file", "runner_report.parquet")
    if _smoke(runner) or run.resolve() not in runner.resolve().parents:
        raise ValueError(f"Invalid runner path: {runner}")
    path = official_parquet(run, cfg.get("aggregator_save_path"))
    frame = pd.read_parquet(path)
    columns = ["score", *METRICS.values()]
    missing = set(columns + ["scenario", "log_name", "num_scenarios"]) - set(frame)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    final = frame.loc[frame.scenario.eq("final_score")]
    detail = frame.loc[frame.log_name.notna()]
    if (len(final) != 1 or not final.log_name.isna().all() or final.num_scenarios.isna().any()
            or final.iloc[0].num_scenarios != n or len(detail) != n):
        raise ValueError(f"{path}: incomplete or ambiguous final_score for {n} scenarios")
    if any(not isinstance(x, str) or not x.strip()
           for field in ("scenario", "log_name") for x in detail[field]):
        raise ValueError(f"{path}: invalid scenario identifiers")
    values = detail.set_index(["log_name", "scenario"])[columns].sort_index().astype(float)
    if list(values.index) != runner_keys:
        raise ValueError(f"{path}: aggregate and runner identities differ")
    final_score = float(final.iloc[0].score)
    if not 0 <= final_score <= 1 or not ((values >= 0) & (values <= 1)).all().all():
        raise ValueError(f"{path}: nonfinite or out-of-range score or submetric")
    return cfg, values * 100.0, runner_keys, 100.0 * final_score


def metrics(k0_dir, run_dir, n):
    """Official score on 0–100. Pair all six metrics and zero transitions by log + token."""
    k0_dir, run_dir = Path(k0_dir), Path(run_dir)
    _, base, _, k0_score = read_aggregate(k0_dir, n)
    if k0_dir == run_dir:
        score, row = k0_score, base
    else:
        _, row, _, score = read_aggregate(run_dir, n)
    if not base.index.equals(row.index):
        raise ValueError(f"Scenario identities differ between {k0_dir} and {run_dir}")
    old_zero, zero = base.score <= ZERO_TOL, row.score <= ZERO_TOL
    diff = row - base
    return dict(score=score, k0_score=k0_score, delta=score - k0_score,
                submetrics={k: float(row[c].mean()) for k, c in METRICS.items()},
                submetric_deltas={k: float(diff[c].mean()) for k, c in METRICS.items()},
                new_zeros=int((zero & ~old_zero).sum()), rescued=int((old_zero & ~zero).sum()))


def _atomic(path, text):
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp as f:
            f.write(text)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _table(header, rows):
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"
    return [line(header), line(["---"] + ["---:"] * (len(header) - 1)),
            *[line(r) for r in rows], ""]


def _skip(audit, n):
    scope = audit["scope"]
    if scope in ("unavailable", "disabled"):
        return SCOPES[scope]
    f, s, rate = audit["frames"], audit["skipped"], audit["skip_rate"]
    if (scope not in SCOPES or type(f) is not int or f < n or (scope == "first_frame" and f != n)
            or type(s) is not int or not 0 <= s <= f or not math.isclose(rate, s / f, abs_tol=1e-9)):
        raise ValueError(f"Invalid frame audit: {audit}")
    return f"{SCOPES[scope]} {s}/{f} ({100 * rate:.2f}%)"


def _xy(audit):
    return ["—" if audit.get(field) is None else f"{audit[field]:.4f}"
            for field in ("ego_xy_m", "neighbor_xy_m")]


def _summary(task, rows, vmins):
    if task not in ("sweep", "native"):
        raise ValueError(f"Invalid task: {task}")
    by_id = {(r["key"], r["variant"], r["vmin"]): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate cell, variant and threshold")
    cells = list(dict.fromkeys(r["key"] for r in rows))
    for row in rows:
        key, m = row["key"], row["metrics"]
        base = by_id.get((key, "k0", None))
        if (not base or base["n"] != row["n"] or m["k0_score"] != base["metrics"]["score"]
                or not math.isclose(m["score"] - m["k0_score"], m["delta"], abs_tol=1e-9)):
            raise ValueError(f"{key}: inconsistent K0 pairing")
        reference = by_id.get((key, "ours", 1.5))
        if task == "sweep":
            row["delta_vs_1_5"] = m["score"] - reference["metrics"]["score"] if reference else None
    return dict(task=task, seed=20260922, thresholds_mps=vmins, score_scale=100,
                zero_tolerance=ZERO_TOL, metric_columns=METRICS, skip_rate_unit="fraction",
                displacement_unit="m", cells=cells, rows=rows), by_id


def write_report(out, task, rows, vmins):
    """Write both snapshots from validated rows only. Missing arms never count as zero."""
    sweep = task == "sweep"
    thresholds = list(dict.fromkeys([1.5, *vmins])) if sweep else list(vmins)
    data, idx = _summary(task, [dict(r) for r in rows], thresholds)
    cells = data["cells"]
    title = "B4096-WSD 速度门控阈值扫描" if sweep else "DP Native Score 与独立 Score · test14-hard NR"
    lines = [f"# {title}", "",
             "seed=20260922，K=20，γ=0.1，σ=0.1，H=10，速度单位为 m/s。"
             "总分取 nuPlan 官方 final_score，分数与差值采用百分制。待测表示尚未核验完成。", ""]
    if sweep:
        heading = ["格", "场景数", "K0", "v=1.5", "Δ vs K0"]
        for v in thresholds[1:]:
            heading += [f"v={v}", "Δ vs K0", "Δ vs 1.5"]
        table = []
        for key in cells:
            base = idx[key, "k0", None]
            line = [key, base["n"], f"{base['metrics']['score']:.4f}"]
            for v in thresholds:
                row = idx.get((key, "ours", v))
                if not row:
                    line += ["待测", "—"] + ([] if v == 1.5 else ["—"])
                    continue
                line += [f"{row['metrics']['score']:.4f}", f"{row['metrics']['delta']:+.4f}"]
                if v != 1.5:
                    delta = row["delta_vs_1_5"]
                    line += ["—" if delta is None else f"{delta:+.4f}"]
            table.append(line)
        lines += _table(heading, table)

    lines += ["六项子指标为同场景相对 K0 的平均变化。新增归零和救回分别统计正分降至零、"
              "零分升至正分的场景数，零分容差为 10⁻⁶ 分。跳过率为该统计范围内跳过帧数除以记录帧数。"
              "首帧统计与全帧统计不可直接比较，无记录不作零值处理。", ""]
    if not sweep:
        lines += ["DP K0 直接执行原始轨迹。每次规划在同一次 DP 采样上比较两种原生更新的首步自车轨迹，"
                  "报告归一化坐标下的最大绝对误差。各闭环轨迹执行后，后续观测可能不同。", "",
                  "位移为精修前后 80 个未来点的平均 XY 距离（米）。自车按所有规划帧平均，周车按各帧有效周车数加权，"
                  "跳过帧计零位移。无有效周车时记为 —。最终仅执行自车轨迹。"
                  "位移不能直接解释计算开销或安全性。训练目标、训练调度、网络结构和目标分布同时变化，"
                  "四组对照只能评估组合效果，不能归因于单个因素。", ""]
    for v in thresholds:
        lines += [f"## vmin = {v} m/s", ""]
        header = ["格" if sweep else "方法", "分数", "Δ vs K0", *["Δ" + k for k in METRICS],
                  "新增归零", "救回", "跳过率"]
        if not sweep:
            header += ["自车 XY (m)", "周车 XY (m)", "首步检查次数", "首步最大误差"]
        table = []
        for key in cells:
            for variant in (("ours",) if sweep else ("k0", *VARIANTS)):
                name = key if sweep else {"k0": "DP K0", "ours": "Ours B4096-WSD"}.get(variant, variant)
                row = idx.get((key, variant, None if variant == "k0" else v))
                if row is None:
                    table.append([name, "待测"] + ["—"] * (len(header) - 2))
                    continue
                m, a = row["metrics"], row["audit"]
                line = [name, f"{m['score']:.4f}", f"{m['delta']:+.4f}",
                        *[f"{m['submetric_deltas'][k]:+.4f}" for k in METRICS],
                        m["new_zeros"], m["rescued"], _skip(a, row["n"])]
                if not sweep:
                    error = a.get("max_step1_error")
                    line += _xy(a) + [a.get("step1_checks", "—"),
                                      "—" if error is None else f"{error:.3g}"]
                table.append(line)
        lines += _table(header, table)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _atomic(out / "SUMMARY.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic(out / "SUMMARY.md", "\n".join(lines) + "\n")
