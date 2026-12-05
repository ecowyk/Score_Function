#!/usr/bin/env python3
"""Paired nuPlan sub-metric and zero-score failure diagnosis (K0 vs refined).

Designed for diagnosing Reactive (and Non-Reactive) degradations—especially
scenarios that drop to 0.0 due to nuPlan multiplicative gating metrics
(collisions, drivable area, driving direction, making progress).

Usage examples:
  # 1. Discover existing aggregator parquet files under an experiment root:
  python scripts/analyze_reactive_failures.py --discover /home/data/wyk/dataset/nuplan/exp/dp_flow_R_gamma_20261125

  # 2. Analyze one K0 vs K20 pair (pass simulation directories or .parquet files):
  python scripts/analyze_reactive_failures.py \
      --pair "DP_hard_R_g01::/path/to/dp_k0::/path/to/dp_k20" \
      --output-dir /tmp/reactive_failure_analysis

  # 3. Analyze multiple pairs in one run:
  python scripts/analyze_reactive_failures.py \
      --pair "DP_hard_R_g01::/path/dp_k0::/path/dp_k20_g01" \
      --pair "Flow_hard_R_g01::/path/flow_k0::/path/flow_k20_g01" \
      --pair "Flow_hard_R_g0025::/path/flow_k0::/path/flow_k20_g0025" \
      --output-dir /path/to/analysis_out
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any


IDENTITY_COLUMNS = {
    "scenario",
    "log_name",
    "scenario_type",
    "planner_name",
    "num_scenarios",
}

# Official nuPlan closed-loop multiplicative gates: if any is 0.0, scenario score becomes 0.0.
MULTIPLIER_GATES = (
    "no_ego_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_is_making_progress",
)

WEIGHTED_SUBMETRICS = (
    "time_to_collision_within_bound",
    "ego_progress_along_expert_route",
    "speed_limit_compliance",
    "ego_is_comfortable",
)


def _is_finite_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _is_missing_text(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() == "nan"


def resolve_aggregator_parquet(path: Path) -> Path:
    """Resolve a simulation directory or parquet file to its aggregator parquet."""
    target = Path(path).expanduser().resolve()
    if target.is_file():
        return target
    if not target.is_dir():
        raise FileNotFoundError(f"Path does not exist: {target}")
    candidates = sorted((target / "aggregator_metric").glob("*.parquet"))
    if not candidates:
        candidates = sorted(target.glob("*.parquet"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly 1 aggregator parquet under {target}, found {len(candidates)}: "
            f"{[str(p) for p in candidates]}"
        )
    return candidates[0]


def load_aggregator_records(path: Path) -> tuple[list[dict[str, Any]], float | None, Path]:
    """Load per-scenario rows and official final_score (0-100) from a nuPlan parquet."""
    parquet_path = resolve_aggregator_parquet(path)
    import pandas as pd

    frame = pd.read_parquet(parquet_path)
    if "scenario" not in frame.columns or "score" not in frame.columns:
        raise ValueError(f"{parquet_path}: missing required 'scenario' or 'score' columns")

    final_score_100: float | None = None
    final_rows = frame.loc[frame["scenario"].astype(str) == "final_score"]
    if len(final_rows) == 1 and _is_finite_number(final_rows.iloc[0]["score"]):
        final_score_100 = 100.0 * float(final_rows.iloc[0]["score"])

    if "log_name" in frame.columns:
        detail = frame.loc[frame["log_name"].notna()].copy()
    else:
        detail = frame.loc[frame["scenario"].astype(str) != "final_score"].copy()

    records = detail.to_dict(orient="records")
    return records, final_score_100, parquet_path


def _record_key(record: dict[str, Any]) -> tuple[str, str]:
    scenario = str(record["scenario"])
    log_name = "" if _is_missing_text(record.get("log_name")) else str(record["log_name"])
    return (log_name, scenario)


def _metric_columns(
    base_records: list[dict[str, Any]],
    refined_records: list[dict[str, Any]],
) -> list[str]:
    common = set(base_records[0].keys()) & set(refined_records[0].keys()) if (
        base_records and refined_records
    ) else set()
    numeric_cols: list[str] = []
    for col in sorted(common - IDENTITY_COLUMNS - {"score"}):
        if any(_is_finite_number(r.get(col)) for r in base_records) and any(
            _is_finite_number(r.get(col)) for r in refined_records
        ):
            numeric_cols.append(col)
    preferred = [c for c in (*MULTIPLIER_GATES, *WEIGHTED_SUBMETRICS) if c in numeric_cols]
    extras = [c for c in numeric_cols if c not in preferred]
    return preferred + extras


def _triggered_gates(
    base_row: dict[str, Any],
    refined_row: dict[str, Any],
    zero_tol: float = 1e-6,
) -> list[str]:
    """Identify multiplicative gates that are ~0 in refined (marking newly broken ones)."""
    triggers: list[str] = []
    for gate in MULTIPLIER_GATES:
        if gate not in refined_row or not _is_finite_number(refined_row[gate]):
            continue
        r_val = float(refined_row[gate])
        b_val = float(base_row[gate]) if _is_finite_number(base_row.get(gate)) else None
        if r_val <= zero_tol:
            if b_val is not None and b_val > zero_tol:
                triggers.append(f"{gate}(NEW:{b_val:.2f}->0)")
            else:
                triggers.append(f"{gate}(0)")
        elif b_val is not None and r_val < b_val - 1e-4:
            # Partial penalty (e.g. 0.5 for minor at-fault collision)
            triggers.append(f"{gate}({b_val:.2f}->{r_val:.2f})")
    return triggers


def _rescued_gates(
    base_row: dict[str, Any],
    refined_row: dict[str, Any],
    zero_tol: float = 1e-6,
) -> list[str]:
    """Identify multiplicative gates that were 0 in K0 and became >0 after refinement."""
    rescued: list[str] = []
    for gate in MULTIPLIER_GATES:
        if gate not in base_row or gate not in refined_row:
            continue
        if not (_is_finite_number(base_row[gate]) and _is_finite_number(refined_row[gate])):
            continue
        b_val = float(base_row[gate])
        r_val = float(refined_row[gate])
        if b_val <= zero_tol < r_val:
            rescued.append(f"{gate}(0->{r_val:.2f})")
    return rescued


def analyze_paired_records(
    base_records: list[dict[str, Any]],
    refined_records: list[dict[str, Any]],
    *,
    label: str = "pair",
    base_final_score_100: float | None = None,
    refined_final_score_100: float | None = None,
    top_k_degraded: int = 20,
    top_k_improved: int = 10,
    tie_tol_100: float = 1e-6,
    zero_tol_100: float = 1e-6,
) -> dict[str, Any]:
    """Run paired scenario-level diagnosis on two lists of nuPlan scenario dicts."""
    if not base_records or not refined_records:
        raise ValueError("Both base_records and refined_records must be non-empty")

    base_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in base_records:
        key = _record_key(row)
        if key in base_map:
            raise ValueError(f"Duplicate base scenario key: {key}")
        base_map[key] = row

    refined_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in refined_records:
        key = _record_key(row)
        if key in refined_map:
            raise ValueError(f"Duplicate refined scenario key: {key}")
        refined_map[key] = row

    if set(base_map.keys()) != set(refined_map.keys()):
        only_base = sorted(set(base_map) - set(refined_map))
        only_ref = sorted(set(refined_map) - set(base_map))
        raise ValueError(
            f"Scenario mismatch for {label}: "
            f"{len(only_base)} only in K0, {len(only_ref)} only in refined"
        )

    keys = sorted(base_map.keys())
    n = len(keys)
    metric_cols = _metric_columns(base_records, refined_records)

    paired_rows: list[dict[str, Any]] = []
    submetric_sums_base: dict[str, float] = defaultdict(float)
    submetric_sums_ref: dict[str, float] = defaultdict(float)
    submetric_counts: dict[str, int] = defaultdict(int)
    by_type: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    improved_count = 0
    degraded_count = 0
    tied_count = 0
    pos_contrib_sum = 0.0
    neg_contrib_sum = 0.0

    new_zero_cases: list[dict[str, Any]] = []
    rescued_zero_cases: list[dict[str, Any]] = []
    severe_drop_cases: list[dict[str, Any]] = []
    new_zero_gate_counts: Counter[str] = Counter()
    rescued_gate_counts: Counter[str] = Counter()

    for key in keys:
        b = base_map[key]
        r = refined_map[key]
        k0 = 100.0 * float(b["score"])
        k20 = 100.0 * float(r["score"])
        delta = k20 - k0
        scenario_type = (
            "unknown"
            if _is_missing_text(b.get("scenario_type"))
            else str(b.get("scenario_type"))
        )

        if delta > tie_tol_100:
            improved_count += 1
            pos_contrib_sum += delta
        elif delta < -tie_tol_100:
            degraded_count += 1
            neg_contrib_sum += delta
        else:
            tied_count += 1

        by_type[scenario_type].append((k0, k20, delta))

        sub_deltas: dict[str, dict[str, float]] = {}
        for col in metric_cols:
            if _is_finite_number(b.get(col)) and _is_finite_number(r.get(col)):
                bv = 100.0 * float(b[col])
                rv = 100.0 * float(r[col])
                submetric_sums_base[col] += bv
                submetric_sums_ref[col] += rv
                submetric_counts[col] += 1
                sub_deltas[col] = {"k0": bv, "k20": rv, "delta": rv - bv}

        gates_hit = _triggered_gates(b, r)
        gates_rescued = _rescued_gates(b, r)

        item = {
            "log_name": key[0],
            "scenario": key[1],
            "scenario_type": scenario_type,
            "k0": k0,
            "k20": k20,
            "delta": delta,
            "contribution_to_mean": delta / n,
            "gates_hit": gates_hit,
            "gates_rescued": gates_rescued,
            "submetrics": sub_deltas,
        }
        paired_rows.append(item)

        if k0 > zero_tol_100 and k20 <= zero_tol_100:
            new_zero_cases.append(item)
            for gate in MULTIPLIER_GATES:
                if (
                    gate in r
                    and _is_finite_number(r[gate])
                    and float(r[gate]) <= 1e-6
                ):
                    new_zero_gate_counts[gate] += 1
        elif k0 <= zero_tol_100 and k20 > zero_tol_100:
            rescued_zero_cases.append(item)
            for gate in MULTIPLIER_GATES:
                if (
                    gate in b
                    and gate in r
                    and _is_finite_number(b[gate])
                    and _is_finite_number(r[gate])
                    and float(b[gate]) <= 1e-6 < float(r[gate])
                ):
                    rescued_gate_counts[gate] += 1

        if delta <= -20.0:
            severe_drop_cases.append(item)

    mean_k0 = sum(row["k0"] for row in paired_rows) / n
    mean_k20 = sum(row["k20"] for row in paired_rows) / n
    mean_delta = mean_k20 - mean_k0

    degraded_sorted = sorted(paired_rows, key=lambda x: (x["delta"], x["scenario"]))
    improved_sorted = sorted(paired_rows, key=lambda x: (-x["delta"], x["scenario"]))
    new_zero_cases.sort(key=lambda x: (x["delta"], x["scenario"]))
    rescued_zero_cases.sort(key=lambda x: (-x["delta"], x["scenario"]))
    severe_drop_cases.sort(key=lambda x: (x["delta"], x["scenario"]))

    submetric_summary = []
    for col in metric_cols:
        cnt = submetric_counts[col]
        if cnt == 0:
            continue
        b_mean = submetric_sums_base[col] / cnt
        r_mean = submetric_sums_ref[col] / cnt
        submetric_summary.append(
            {
                "metric": col,
                "is_gate": col in MULTIPLIER_GATES,
                "count": cnt,
                "k0_mean": b_mean,
                "k20_mean": r_mean,
                "delta": r_mean - b_mean,
            }
        )

    scenario_type_summary = []
    for stype, vals in by_type.items():
        m = len(vals)
        b_m = sum(v[0] for v in vals) / m
        r_m = sum(v[1] for v in vals) / m
        d_m = sum(v[2] for v in vals) / m
        scenario_type_summary.append(
            {
                "scenario_type": stype,
                "count": m,
                "k0_mean": b_m,
                "k20_mean": r_m,
                "delta_mean": d_m,
                "total_contribution": sum(v[2] for v in vals) / n,
            }
        )
    scenario_type_summary.sort(key=lambda x: x["total_contribution"])

    new_zero_total_drop = sum(c["delta"] for c in new_zero_cases) / n
    rescued_zero_total_gain = sum(c["delta"] for c in rescued_zero_cases) / n
    severe_drop_total = sum(c["delta"] for c in severe_drop_cases) / n

    return {
        "label": label,
        "num_scenarios": n,
        "scenario_mean_k0": mean_k0,
        "scenario_mean_k20": mean_k20,
        "scenario_mean_delta": mean_delta,
        "official_final_score_k0": base_final_score_100,
        "official_final_score_k20": refined_final_score_100,
        "official_final_delta": (
            None
            if (base_final_score_100 is None or refined_final_score_100 is None)
            else refined_final_score_100 - base_final_score_100
        ),
        "counts": {
            "improved": improved_count,
            "degraded": degraded_count,
            "tied": tied_count,
        },
        "mean_contribution_decomposition": {
            "positive_contribution": pos_contrib_sum / n,
            "negative_contribution": neg_contrib_sum / n,
            "net_delta": (pos_contrib_sum + neg_contrib_sum) / n,
            "new_zero_count": len(new_zero_cases),
            "new_zero_contribution": new_zero_total_drop,
            "rescued_zero_count": len(rescued_zero_cases),
            "rescued_zero_contribution": rescued_zero_total_gain,
            "severe_drop_ge20_count": len(severe_drop_cases),
            "severe_drop_ge20_contribution": severe_drop_total,
        },
        "new_zero_gate_counts": dict(new_zero_gate_counts.most_common()),
        "rescued_zero_gate_counts": dict(rescued_gate_counts.most_common()),
        "submetric_summary": submetric_summary,
        "scenario_type_summary": scenario_type_summary,
        "new_zero_cases": new_zero_cases,
        "rescued_zero_cases": rescued_zero_cases,
        "top_degraded": degraded_sorted[:top_k_degraded],
        "top_improved": improved_sorted[:top_k_improved],
        "all_paired_rows": degraded_sorted,
    }


def _format_top_submetric_changes(item: dict[str, Any], max_items: int = 4) -> str:
    changes = [
        (abs(v["delta"]), col, v["k0"], v["k20"], v["delta"])
        for col, v in item["submetrics"].items()
        if abs(v["delta"]) > 0.05
    ]
    changes.sort(key=lambda x: -x[0])
    if not changes:
        return "-"
    parts = []
    for _, col, k0, k20, d in changes[:max_items]:
        short = (
            col.replace("no_ego_at_fault_collisions", "collision")
            .replace("drivable_area_compliance", "drivable")
            .replace("driving_direction_compliance", "direction")
            .replace("ego_is_making_progress", "making_prog")
            .replace("ego_progress_along_expert_route", "route_prog")
            .replace("time_to_collision_within_bound", "TTC")
            .replace("speed_limit_compliance", "speed_lim")
            .replace("ego_is_comfortable", "comfort")
        )
        parts.append(f"{short}: {k0:.1f}->{k20:.1f} ({d:+.1f})")
    return "; ".join(parts)


def render_markdown_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Reactive Failure Diagnosis: {result['label']}")
    lines.append("")
    decomp = result["mean_contribution_decomposition"]
    counts = result["counts"]
    lines.append("## 1. Overall Summary")
    lines.append("")
    lines.append(f"- Scenarios matched: **{result['num_scenarios']}**")
    lines.append(
        f"- Unweighted scenario mean: **{result['scenario_mean_k0']:.4f} -> "
        f"{result['scenario_mean_k20']:.4f}** (Δ = **{result['scenario_mean_delta']:+.4f}**)"
    )
    if result["official_final_score_k0"] is not None and result["official_final_score_k20"] is not None:
        lines.append(
            f"- Official `final_score`: **{result['official_final_score_k0']:.4f} -> "
            f"{result['official_final_score_k20']:.4f}** (Δ = **{result['official_final_delta']:+.4f}**)"
        )
    lines.append(
        f"- Win / Loss / Tie: **{counts['improved']} improved / {counts['degraded']} degraded / "
        f"{counts['tied']} tied**"
    )
    lines.append(
        f"- Contribution decomposition: positive **{decomp['positive_contribution']:+.4f}**, "
        f"negative **{decomp['negative_contribution']:+.4f}**"
    )
    lines.append(
        f"- Newly zeroed scenarios (`K0>0 -> K20=0`): **{decomp['new_zero_count']}** cases, "
        f"total mean impact **{decomp['new_zero_contribution']:+.4f}**"
    )
    lines.append(
        f"- Rescued zero scenarios (`K0=0 -> K20>0`): **{decomp['rescued_zero_count']}** cases, "
        f"total mean impact **{decomp['rescued_zero_contribution']:+.4f}**"
    )
    lines.append(
        f"- Severe drops (`Δ <= -20`): **{decomp['severe_drop_ge20_count']}** cases, "
        f"total mean impact **{decomp['severe_drop_ge20_contribution']:+.4f}**"
    )
    lines.append("")

    lines.append("## 2. Sub-Metric Means (0-100 scale)")
    lines.append("")
    lines.append("| Metric | Gate? | K0 | K20 | Δ |")
    lines.append("|---|:---:|---:|---:|---:|")
    for row in result["submetric_summary"]:
        gate_mark = "YES" if row["is_gate"] else ""
        lines.append(
            f"| `{row['metric']}` | {gate_mark} | {row['k0_mean']:.2f} | "
            f"{row['k20_mean']:.2f} | {row['delta']:+.2f} |"
        )
    lines.append("")

    lines.append("## 3. Newly Zeroed Scenarios (`K0 > 0 -> K20 = 0`)")
    lines.append("")
    if result["new_zero_gate_counts"]:
        lines.append(
            "Gate trigger counts across newly zeroed scenarios: "
            + ", ".join(f"`{k}`: **{v}**" for k, v in result["new_zero_gate_counts"].items())
        )
        lines.append("")
    if result["new_zero_cases"]:
        lines.append("| # | Token | Scenario Type | K0 | K20 | Δ | Triggered Gates |")
        lines.append("|---:|---|---|---:|---:|---:|---|")
        for idx, item in enumerate(result["new_zero_cases"], 1):
            gates = ", ".join(item["gates_hit"]) or "(check raw submetrics)"
            lines.append(
                f"| {idx} | `{item['scenario']}` | `{item['scenario_type']}` | "
                f"{item['k0']:.2f} | {item['k20']:.2f} | {item['delta']:+.2f} | {gates} |"
            )
    else:
        lines.append("None.")
    lines.append("")

    lines.append("## 4. Top Degraded Scenarios")
    lines.append("")
    lines.append("| # | Token | Scenario Type | K0 | K20 | Δ | Key Sub-Metric Changes |")
    lines.append("|---:|---|---|---:|---:|---:|---|")
    for idx, item in enumerate(result["top_degraded"], 1):
        lines.append(
            f"| {idx} | `{item['scenario']}` | `{item['scenario_type']}` | "
            f"{item['k0']:.2f} | {item['k20']:.2f} | {item['delta']:+.2f} | "
            f"{_format_top_submetric_changes(item)} |"
        )
    lines.append("")

    lines.append("## 5. Top Improved Scenarios")
    lines.append("")
    lines.append("| # | Token | Scenario Type | K0 | K20 | Δ | Key Sub-Metric Changes |")
    lines.append("|---:|---|---|---:|---:|---:|---|")
    for idx, item in enumerate(result["top_improved"], 1):
        lines.append(
            f"| {idx} | `{item['scenario']}` | `{item['scenario_type']}` | "
            f"{item['k0']:.2f} | {item['k20']:.2f} | {item['delta']:+.2f} | "
            f"{_format_top_submetric_changes(item)} |"
        )
    lines.append("")

    lines.append("## 6. Breakdown by Scenario Type (sorted by mean contribution)")
    lines.append("")
    lines.append("| Scenario Type | N | K0 | K20 | Type Δ | Mean Contrib |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in result["scenario_type_summary"]:
        lines.append(
            f"| `{row['scenario_type']}` | {row['count']} | {row['k0_mean']:.2f} | "
            f"{row['k20_mean']:.2f} | {row['delta_mean']:+.2f} | {row['total_contribution']:+.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_pair_outputs(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in result["label"])
    md_path = output_dir / f"{safe}_report.md"
    json_path = output_dir / f"{safe}_summary.json"
    csv_path = output_dir / f"{safe}_paired.csv"

    md_path.write_text(render_markdown_report(result), encoding="utf-8")

    compact = {k: v for k, v in result.items() if k != "all_paired_rows"}
    json_path.write_text(json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metric_cols = [m["metric"] for m in result["submetric_summary"]]
    fieldnames = [
        "log_name",
        "scenario",
        "scenario_type",
        "k0",
        "k20",
        "delta",
        "gates_hit",
        "gates_rescued",
    ]
    for col in metric_cols:
        fieldnames.extend([f"{col}_k0", f"{col}_k20", f"{col}_delta"])

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result["all_paired_rows"]:
            flat = {
                "log_name": row["log_name"],
                "scenario": row["scenario"],
                "scenario_type": row["scenario_type"],
                "k0": f"{row['k0']:.6f}",
                "k20": f"{row['k20']:.6f}",
                "delta": f"{row['delta']:.6f}",
                "gates_hit": "; ".join(row["gates_hit"]),
                "gates_rescued": "; ".join(row["gates_rescued"]),
            }
            for col in metric_cols:
                sub = row["submetrics"].get(col)
                if sub is not None:
                    flat[f"{col}_k0"] = f"{sub['k0']:.6f}"
                    flat[f"{col}_k20"] = f"{sub['k20']:.6f}"
                    flat[f"{col}_delta"] = f"{sub['delta']:.6f}"
            writer.writerow(flat)


def discover_aggregator_parquets(search_root: Path) -> list[dict[str, Any]]:
    """Find nuPlan aggregator parquet files under search_root and read final scores."""
    import pandas as pd

    root = Path(search_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Search root does not exist: {root}")
    found: list[dict[str, Any]] = []
    for pq in sorted(root.rglob("aggregator_metric/*.parquet")):
        try:
            frame = pd.read_parquet(pq)
            final = frame.loc[frame["scenario"].astype(str) == "final_score"]
            score_100 = 100.0 * float(final.iloc[0]["score"]) if len(final) == 1 else None
            num_scenarios = (
                int(final.iloc[0]["num_scenarios"])
                if len(final) == 1 and "num_scenarios" in final.columns
                else int(frame["log_name"].notna().sum()) if "log_name" in frame.columns else len(frame)
            )
            found.append(
                {
                    "run_dir": str(pq.parent.parent),
                    "parquet": str(pq),
                    "final_score_100": score_100,
                    "num_scenarios": num_scenarios,
                }
            )
        except Exception as exc:
            found.append(
                {
                    "run_dir": str(pq.parent.parent),
                    "parquet": str(pq),
                    "error": str(exc),
                }
            )
    return found


def parse_pair_spec(spec: str) -> tuple[str, Path, Path]:
    parts = spec.split("::")
    if len(parts) != 3 or not all(p.strip() for p in parts):
        raise ValueError(
            f"Invalid --pair '{spec}'. Expected 'LABEL::K0_PATH::K20_PATH'."
        )
    return parts[0].strip(), Path(parts[1].strip()), Path(parts[2].strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--discover",
        type=Path,
        default=None,
        help="Scan a directory tree for aggregator_metric/*.parquet files and print scores.",
    )
    parser.add_argument(
        "--pair",
        action="append",
        default=[],
        help="Repeatable pair spec 'LABEL::K0_DIR_OR_PARQUET::K20_DIR_OR_PARQUET'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to save Markdown, JSON, and CSV reports.",
    )
    parser.add_argument("--top-degraded", type=int, default=20)
    parser.add_argument("--top-improved", type=int, default=10)
    args = parser.parse_args(argv)

    if args.discover is not None:
        items = discover_aggregator_parquets(args.discover)
        print(f"Found {len(items)} aggregator parquet file(s) under {args.discover}:")
        for item in items:
            if "error" in item:
                print(f"  [ERROR] {item['parquet']}: {item['error']}")
            else:
                score_str = (
                    f"{item['final_score_100']:.4f}"
                    if item["final_score_100"] is not None
                    else "N/A"
                )
                print(f"  {score_str:>8}  (N={item['num_scenarios']:>3})  {item['run_dir']}")
        if not args.pair:
            return 0

    if not args.pair:
        parser.error("Provide at least one --pair or --discover.")

    results: list[dict[str, Any]] = []
    for spec in args.pair:
        label, k0_path, k20_path = parse_pair_spec(spec)
        base_records, base_final, base_pq = load_aggregator_records(k0_path)
        ref_records, ref_final, ref_pq = load_aggregator_records(k20_path)
        result = analyze_paired_records(
            base_records,
            ref_records,
            label=label,
            base_final_score_100=base_final,
            refined_final_score_100=ref_final,
            top_k_degraded=args.top_degraded,
            top_k_improved=args.top_improved,
        )
        result["sources"] = {"k0_parquet": str(base_pq), "k20_parquet": str(ref_pq)}
        results.append(result)
        report_md = render_markdown_report(result)
        print(report_md)
        if args.output_dir is not None:
            write_pair_outputs(result, args.output_dir)

    if args.output_dir is not None and results:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        overview_lines = [
            "# Reactive Failure Diagnosis Overview",
            "",
            "| Label | N | K0 | K20 | Δ | +Contrib | -Contrib | New-Zero (cnt / impact) | Rescued-Zero (cnt / impact) | New-Zero Gates |",
            "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
        for res in results:
            d = res["mean_contribution_decomposition"]
            k0 = res["official_final_score_k0"] if res["official_final_score_k0"] is not None else res["scenario_mean_k0"]
            k20 = res["official_final_score_k20"] if res["official_final_score_k20"] is not None else res["scenario_mean_k20"]
            delta = k20 - k0
            gates = ", ".join(f"{k}:{v}" for k, v in res["new_zero_gate_counts"].items()) or "-"
            overview_lines.append(
                f"| `{res['label']}` | {res['num_scenarios']} | {k0:.4f} | {k20:.4f} | "
                f"{delta:+.4f} | {d['positive_contribution']:+.4f} | {d['negative_contribution']:+.4f} | "
                f"{d['new_zero_count']} ({d['new_zero_contribution']:+.4f}) | "
                f"{d['rescued_zero_count']} ({d['rescued_zero_contribution']:+.4f}) | {gates} |"
            )
        (args.output_dir / "overview.md").write_text("\n".join(overview_lines) + "\n", encoding="utf-8")
        (args.output_dir / "overview.json").write_text(
            json.dumps(
                [{k: v for k, v in r.items() if k != "all_paired_rows"} for r in results],
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Saved reports to {args.output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
