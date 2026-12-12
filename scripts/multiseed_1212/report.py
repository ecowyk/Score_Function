"""Summarize validated nuPlan K0/K20 pairs with inference seed as the replicate."""
import csv
import io
import math
import os
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from scripts.launch_gate_1210.inputs1210 import COHORTS

COUNTS = {f"{planner}_{split}_{mode}": n for planner in ("dp", "flow")
          for split, n in COHORTS.items() for mode in ("R", "NR")}
PAIR_FIELDS = ("task", "key", "seed", "n", "k0_score", "score", "delta", "k0", "run")


def _publish(path, text):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _csv(rows, fields):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _index(rows, tasks, seeds, cells):
    for values in (tasks, seeds, cells):
        if not values or len(set(values)) != len(values):
            raise ValueError("Expected nonempty, distinct tasks, seeds and cells")
    if not set(cells) <= COUNTS.keys() or any(type(s) is not int for s in seeds):
        raise ValueError("Invalid nuPlan cells or seeds")
    pairs = {}
    for row in rows:
        task, key, seed = row["task"], row["key"], row["seed"]
        ident = (task, key, seed)
        if task not in tasks or key not in cells or type(seed) is not int or seed not in seeds:
            raise ValueError(f"Unexpected pair {ident}")
        if ident in pairs:
            raise ValueError(f"Duplicate pair {ident}")
        if type(row["n"]) is not int or row["n"] != COUNTS[key]:
            raise ValueError(f"Wrong scenario count for {ident}")
        if any(not Path(row[k]).is_absolute() for k in ("k0", "run")):
            raise ValueError(f"Missing absolute run paths for {ident}")
        for score in (row["k0_score"], row["score"]):
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"Invalid score for {ident}")
        pairs[ident] = dict(row, delta=row["score"] - row["k0_score"])
    return pairs


def _summarize(task, name, group, seeds, pairs):
    # Never combine cells from different seeds to fill gaps in a macro average.
    values = {}
    for seed in seeds:
        if all((task, key, seed) in pairs for key in group):
            values[seed] = [mean(pairs[task, key, seed][k] for key in group)
                            for k in ("k0_score", "score", "delta")]
    result = dict(task=task, key=name, cells=len(group), seed_count=len(values), target=len(seeds),
                  complete=len(values) == len(seeds), seeds=" ".join(map(str, values)),
                  positive=sum(v[2] > 0 for v in values.values()))
    for i, label in enumerate(("k0", "k20", "delta")):
        data = [v[i] for v in values.values()]
        result[label + "_mean"] = mean(data) if data else None
        result[label + "_sd"] = stdev(data) if len(data) > 1 else None
    return result


def _display(row, metric):
    avg, sd = row[metric + "_mean"], row[metric + "_sd"]
    if avg is None:
        return "—"
    value = f"{avg:+.4f}" if metric == "delta" else f"{avg:.4f}"
    return value + (f" ± {sd:.4f}" if sd is not None else " ± —")


def write_report(out: Path, rows: list[dict], tasks: list[str], seeds: list[int], cells: list[str]):
    """Atomically replace each report using only complete pairs, including on restart."""
    out = Path(out)
    pairs = _index(rows, tasks, seeds, cells)
    ordered = [pairs[t, k, s] for t in tasks for k in cells for s in seeds if (t, k, s) in pairs]
    target = len(tasks) * len(seeds) * len(cells)
    status = "已完成" if len(ordered) == target else "未完成，以下为阶段性结果"
    lines = ["# nuPlan 多推理种子配对评测", "", f"**{status}** · 已配对 {len(ordered)}/{target} 组。",
             "", "推理种子为 " + "、".join(map(str, seeds)) + "。分数按 0–100 计，越高越好。",
             "每格先在同一推理种子下计算 Δ = K20 − K0，再跨种子报告均值 ± 样本标准差。"
             "只有一对时不估计标准差。正收益统计 Δ > 0 的种子数。",
             "宏平均按格等权。只有同一种子下该组全部格子都已配对，才计入该组统计。"]
    groups = [("overall", cells)] + [(m, [k for k in cells if k.endswith("_" + m)])
                                    for m in ("R", "NR")] + [(k, [k]) for k in cells]
    stats = []
    for task in tasks:
        lines += ["", f"## `{task}`", "", "| 分组 | 配对种子 | K0 | K20 | Δ | 正收益 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, group in groups:
            if not group:
                continue
            row = _summarize(task, name, group, seeds, pairs)
            stats.append(row)
            n = row["seed_count"]
            label = f"`{name}`" if name in COUNTS else f"{name} 宏平均（{len(group)} 格）"
            positive = f"{row['positive']}/{n}" if n else "—"
            lines.append(f"| {label} | {n}/{len(seeds)} | {_display(row, 'k0')} | "
                         f"{_display(row, 'k20')} | {_display(row, 'delta')} | {positive} |")
    out.mkdir(parents=True, exist_ok=True)
    _publish(out / "pairs.csv", _csv(ordered, PAIR_FIELDS))
    _publish(out / "stats.csv", _csv(stats, list(stats[0])))
    _publish(out / "SUMMARY.md", "\n".join(lines) + "\n")
