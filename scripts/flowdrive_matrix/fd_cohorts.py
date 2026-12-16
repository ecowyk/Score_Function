"""Bind FlowDrive to the exact archived nuPlan (log, scenario) pairs used by DP."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from .fd_metrics import _pairs, _rows
else:
    from fd_metrics import _pairs, _rows

HERE = Path(__file__).resolve().parent
MANIFESTS = ("friday_relay_1211", "b4096_vmin0_rest8_1210", "b4096_launch_gate_1210")
# FlowDrive 06f941e and Diffusion-Planner a3a621f have identical scenario filters.
# The random YAML selects by type, so only historical K0 reports identify its 261 scenes.
SPLITS = {
    "hard": ("test14-hard", 272, "7379aed686f3c0b4dc5d9f45237c1d94f79229199b1e416ea513298b76e9da0b"),
    "random": ("test14-random", 261, None),
    "val": ("val14", 1118, "e898725176ccc451a6e19cf045366f44d8371ff452ac6d0d67facd977218cb56"),
}


def _yaml(path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _filter(split):
    name, count, expected = SPLITS[split]
    base = _yaml(HERE / "splits" / f"{name}.yaml")
    if (base.get("_target_") != "nuplan.planning.scenario_builder.scenario_filter.ScenarioFilter"
            or len(set(base.get("scenario_types") or [])) != 14
            or base.get("timestamp_threshold_s") != 15 or base.get("shuffle") is not False
            or base.get("remove_invalid_goals") is not True):
        raise ValueError(f"{name}: unexpected scenario filter settings")
    tokens = base.get("scenario_tokens")
    if expected:
        if (not isinstance(tokens, list) or len(set(tokens)) != count or len(tokens) != count
                or hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest() != expected):
            raise ValueError(f"{name}: official split token count or SHA-256 mismatch")
    elif tokens is not None or base.get("num_scenarios_per_type") != 20:
        raise ValueError(f"{name}: expected the original dynamic filter")
    return base


def _archive_path(run, configured):
    """Never follow a stale Hydra path into another simulation's reports."""
    if not isinstance(configured, str) or not configured.strip():
        return None
    value = configured.replace("${output_dir}", str(run))
    if "${" in value:
        return None
    path = (run / value).resolve()
    return path if run in path.parents else None


def _read_reference(run, split, base):
    name, count, _ = SPLITS[split]
    config = run / "code/hydra/config.yaml"
    cfg = _yaml(config) if config.is_file() else {}
    report = run / "runner_report.parquet"
    if not report.is_file():
        report = _archive_path(run, cfg.get("runner_report_file")) or report
    folder = run / "aggregator_metric"
    files = list(folder.glob("*.parquet"))
    if not files:
        folder = _archive_path(run, cfg.get("aggregator_save_path")) or folder
        files = list(folder.glob("*.parquet"))
    if not report.is_file() or not files:
        raise FileNotFoundError(f"{run}: missing runner report {report} or aggregate in {folder}")
    if len(files) != 1:
        raise ValueError(f"{run}: ambiguous aggregates in {folder}")
    runner, aggregate = _rows(report), _rows(files[0])
    if len(runner) != count or any(r.get("succeeded") is not True for r in runner):
        raise ValueError(f"{run}: need {count} successful {name} runner rows, found {len(runner)} rows")
    tokens = [r.get("scenario_name") for r in runner]
    if (any(not isinstance(t, str) or not re.fullmatch("[0-9a-f]{16}", t) for t in tokens)
            or len(set(tokens)) != count):
        raise ValueError(f"{run}: missing, malformed or duplicate {name} runner token")
    expected = set(base["scenario_tokens"] or tokens)
    if expected != set(tokens):
        raise ValueError(f"{run}: {name} K0 differs from official split "
                         f"({len(expected - set(tokens))} missing, {len(set(tokens) - expected)} extra)")
    final = [r for r in aggregate if r.get("scenario") == "final_score"]
    if (len(final) != 1 or final[0].get("log_name") is not None
            or final[0].get("num_scenarios") != count):
        raise ValueError(f"{run}: invalid {name} final_score row or count")
    details = [r for r in aggregate if r.get("log_name") is not None]
    pairs = _pairs(runner, "scenario_name", expected)
    if pairs != _pairs(details, "scenario", expected):
        raise ValueError(f"{run}: {name} runner and aggregate log/token mismatch")

    # Replace val14's splitter interpolation and freeze the dynamic test14-random cohort.
    filt = dict(base, scenario_tokens=[t for _, t in pairs], log_names=sorted({log for log, _ in pairs}),
                shuffle=False, num_scenarios_per_type=None, limit_total_scenarios=None)
    root = (cfg.get("scenario_builder") or {}).get("data_root")
    data_root = ""
    if isinstance(root, str) and "${" not in root and Path(root).is_absolute() and Path(root).is_dir():
        data_root = str(Path(root).resolve())
    return dict(pairs=pairs, filter=filt, reference=str(run), data_root=data_root)


def load_cohorts(exp: Path, manifest: Path | None = None) -> dict:
    """Read K0 identities, never redraw random scenes or silently switch an explicit manifest."""
    exp = Path(exp).resolve()
    paths = [Path(manifest).resolve()] if manifest is not None else [
        exp / folder / "inputs.json" for folder in MANIFESTS]
    sources = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in paths if p.is_file()]
    if not sources:
        raise FileNotFoundError(f"No archived K0 inputs.json found among {paths}")
    result = {}
    for split, (name, count, _) in SPLITS.items():
        base, found, missing = _filter(split), {}, []
        for mode in ("NR", "R"):
            for family in ("dp", "flow"):
                key = f"{family}_{split}_{mode}"
                for path, rows in sources:
                    row = rows.get(key)
                    value = row.get("k0") if row else None
                    if not isinstance(value, str) or not value.strip():
                        continue
                    run = (path.parent / value).resolve()
                    try:
                        found[mode] = _read_reference(run, split, base)
                    except FileNotFoundError as exc:
                        missing.append(str(exc))
                        continue
                    break
                if mode in found:
                    break
        if not found:
            raise FileNotFoundError(f"{name}: need one archived DP or Flow K0 with {count} pairs "
                                    f"in {paths}. Missing archives: {missing}")
        if len(found) == 2 and found["NR"]["pairs"] != found["R"]["pairs"]:
            raise ValueError(f"{name}: NR/R (log, token) pairs differ between "
                             f"{found['NR']['reference']} and {found['R']['reference']}")
        for mode in ("NR", "R"):
            # The same scenario identities apply to both modes, never reuse the reported scores.
            result[f"{split}_{mode}"] = deepcopy(found.get(mode) or next(iter(found.values())))
    return result
