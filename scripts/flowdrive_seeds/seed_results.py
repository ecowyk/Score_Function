"""Paired score points on the 0–100 scale. One observation per sampler seed."""
from __future__ import annotations

import csv
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile, TemporaryDirectory

import fd_metrics
from fd_k20 import PAPER

ARMS = ("k0", "gated", "ungated")
CONTRASTS = {"gated_delta": ("gated", "k0"), "ungated_delta": ("ungated", "k0"),
             "gated_minus_ungated": ("gated", "ungated")}
SEED_FIELDS = [
    "key", "seed", "count", *ARMS, *CONTRASTS, "mismatches",
    "gated_new_zero", "gated_rescued_zero", "ungated_new_zero", "ungated_rescued_zero",
    "gated_skip_rate", "ungated_skip_rate", "paper_k0_reference", "k0_path", "gated_path", "ungated_path",
]
SUMMARY_FIELDS = ["key", "n", "n_ungated", "count", "seeds", "ungated_seeds", "paper_k0_reference",
                  "k0_for_ungated_mean", "gated_for_ungated_mean"]
for _col in (*ARMS, *CONTRASTS):
    SUMMARY_FIELDS.extend(_col + "_" + suffix for suffix in ("mean", "std", "min", "max"))
    if _col in CONTRASTS:
        SUMMARY_FIELDS.extend(_col + "_" + suffix for suffix in ("wins", "ties", "losses", "win_rate"))
SUMMARY_FIELDS.extend(["mismatches", "mismatch_seeds"])


@contextmanager
def _atomic(path):
    tmp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                delete=False) as dest:
            tmp = Path(dest.name)
            yield dest
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _csv(path, fields, rows):
    with _atomic(path) as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def _identity(key, seed):
    if key not in PAPER or type(seed) is not int or seed < 0:
        raise ValueError(f"Invalid cell or sampler seed: {key}, {seed}")


def make_record(root: Path, key: str, seed: int, arms: dict) -> dict:
    """Pair gated K20 first, adding ungated comparisons as phase two progresses."""
    _identity(key, seed)
    if set(arms) not in (set(ARMS[:2]), set(ARMS)):
        raise ValueError("Each record needs measured K0 and gated K20")
    info = {arm: arms[arm][1] for arm in arms}
    digests = {arm: arms[arm][2] for arm in arms}
    tokens = set(info["k0"]["details"])
    for arm in arms:
        if info[arm]["mode"] != key.split("_")[1] or set(digests[arm]) != tokens:
            raise ValueError(f"{key}/{seed}/{arm}: mode or first-frame coverage mismatch")
    # A token with three different raw hashes is counted once.
    mismatch = sorted(t for t in tokens if len({digests[a][t] for a in arms}) > 1)
    gates = [gate for gate in ARMS[1:] if gate in arms]
    folder = Path(root) / "pairs" / key / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        # Stage all contrasts before any of them becomes visible to a reader.
        comparisons = {
            gate: fd_metrics.paired(info["k0"], info[gate], work / f"{gate}_vs_k0.csv")
            for gate in gates
        }
        if "ungated" in arms:
            comparisons["gated_minus_ungated"] = fd_metrics.paired_gates(
                info["ungated"], info["gated"], work / "gated_minus_ungated.csv")
        record = dict(key=key, seed=seed, count=len(tokens), paper_k0_reference=PAPER[key],
                      mismatches=len(mismatch), mismatch_tokens=mismatch, paired=comparisons)
        for arm in arms:
            record[arm] = info[arm]["score"]
            record[arm + "_path"] = str(arms[arm][0])
        for gate in gates:
            for field in ("delta", "new_zero", "rescued_zero"):
                record[gate + "_" + field] = comparisons[gate][field]
            record[gate + "_skip_rate"] = info[gate].get("skip_rate")
        if "ungated" in arms:
            record["gated_minus_ungated"] = comparisons["gated_minus_ungated"]["delta"]
        (work / "record.json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n",
                                         encoding="utf-8")
        for path in work.glob("*.csv"):
            path.replace(folder / path.name)
        (work / "record.json").replace(folder / "record.json")
    if mismatch:
        print(f"WARNING {key} seed {seed}: {len(mismatch)} raw first-frame mismatches, "
              f"seed retained. See {folder / 'record.json'}", flush=True)
    return record


def _cell(key, rows):
    counts = {row["count"] for row in rows}
    seeds = [row["seed"] for row in rows]
    if len(counts) != 1 or rows[0]["count"] < 1 or len(seeds) != len(set(seeds)):
        raise ValueError(f"{key}: differing cohort sizes or duplicate sampler seed")
    triples = [row for row in rows if row.get("ungated") is not None]
    for row in rows:
        arms = ARMS if row.get("ungated") is not None else ARMS[:2]
        if not 0 <= row["mismatches"] <= row["count"] or not all(0 <= row[a] <= 100 for a in arms):
            raise ValueError(f"{key}: invalid score or mismatch count")
        for col, (right, left) in CONTRASTS.items():
            if right not in arms or left not in arms:
                if row.get(col) is not None:
                    raise ValueError(f"{key}: {col} before the ungated arm")
                continue
            if not math.isclose(row[col], row[right] - row[left], abs_tol=fd_metrics.EPS):
                raise ValueError(f"{key}: inconsistent paired {col} for seed {row['seed']}")
    out = dict(n=len(rows), seeds=seeds, count=rows[0]["count"], paper_k0_reference=PAPER[key],
               n_ungated=len(triples), ungated_seeds=[row["seed"] for row in triples],
               k0_for_ungated_mean=mean(r["k0"] for r in triples) if triples else None,
               gated_for_ungated_mean=mean(r["gated"] for r in triples) if triples else None,
               mismatches=sum(row["mismatches"] for row in rows),
               mismatch_seeds=[row["seed"] for row in rows if row["mismatches"]])
    for col in (*ARMS, *CONTRASTS):
        # Compute sample SD from individual paired deltas, never from arm SDs.
        sample = triples if col in ("ungated", "ungated_delta", "gated_minus_ungated") else rows
        values = [row[col] for row in sample]
        out[col + "_mean"] = mean(values) if values else None
        out[col + "_std"] = stdev(values) if len(values) > 1 else None
        out[col + "_min"] = min(values, default=None)
        out[col + "_max"] = max(values, default=None)
        if col in CONTRASTS:
            wins = sum(v > fd_metrics.EPS for v in values)
            losses = sum(v < -fd_metrics.EPS for v in values)
            out[col + "_wins"] = wins
            out[col + "_losses"] = losses
            out[col + "_ties"] = len(values) - wins - losses
            out[col + "_win_rate"] = wins / len(values) if values else None
    return out


def summarize(root: Path, records: list[dict]) -> dict:
    """Each (cell, seed) appears once, with the latest validated arms available."""
    groups = {key: [] for key in PAPER}
    for record in records:
        _identity(record["key"], record["seed"])
        groups[record["key"]].append(record)
    summary = {key: _cell(key, rows) for key, rows in groups.items() if rows}
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    _csv(root / "per_seed.csv", SEED_FIELDS, records)
    _csv(root / "summary.csv", SUMMARY_FIELDS, (dict(row, key=k) for k, row in summary.items()))
    with _atomic(root / "summary.json") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def display(summary):
    print("Cell       n_on n_off   K0 mean   gated ungated   gated-K0 (SD) W   ungated-K0 (SD) W   on-off  raw diffs")
    for key, row in summary.items():
        def delta(col):
            if row[col + "_mean"] is None:
                return f"{'--':>17}"
            std = row[col + "_std"]
            spread = "--" if std is None else f"{std:.2f}"
            return f"{row[col + '_mean']:+6.2f} ({spread:>5}) {row[col + '_wins']:2d}"

        off = f"{row['ungated_mean']:.3f}" if row["n_ungated"] else "--"
        diff = f"{row['gated_minus_ungated_mean']:+.3f}" if row["n_ungated"] else "--"
        print(f"{key:10} {row['n']:4} {row['n_ungated']:5}  {row['k0_mean']:8.3f} {row['gated_mean']:7.3f} "
              f"{off:>7} {delta('gated_delta')}  {delta('ungated_delta')}  "
              f"{diff:>7} {row['mismatches']:7d}")
        if row["mismatch_seeds"]:
            print(f"  WARNING raw proposals differ, retained seeds {row['mismatch_seeds']}")
