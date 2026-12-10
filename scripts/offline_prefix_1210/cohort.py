"""Choose paired Flow K0 logs from the launch-gate experiment's verified history."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from scripts.analyze_reactive_failures import load_aggregator_records
from scripts.launch_gate_1210 import inputs1210 as historical


@dataclass(frozen=True)
class Case:
    cell: str
    role: str
    token: str
    log_name: str
    scenario_type: str
    path: Path
    run_dir: Path
    all_dir: Path
    history_duration: float
    times_s: Tuple[float, ...]
    k0_score: float
    all_score: float


# The DAC split and the reactive examples intentionally include the same token
# in different simulations. The all-vs-K0 scores are context, never frame labels.
UNIFORM = (0.0, 4.0, 8.0, 12.0)
DAC_TIMES = tuple(float(t) for t in range(0, 15, 2))
COHORT = {
    "flow_random_NR": (
        ("K20_all_DAC_loss", "0409c3", DAC_TIMES),
        ("K20_all_DAC_loss", "281b1f", DAC_TIMES),
        ("K20_all_DAC_loss", "38e301b3cbad5707", DAC_TIMES),
    ),
    "flow_hard_R": (
        ("ungated_collision_rescue", "beba883bb6285cee", (0.0, 2.0, 3.0, 5.0)),
        ("all_protects_restart", "7d365cae2cd45ad8", (0.0, 8.5, 9.4, 10.5)),
    ),
    "flow_random_R": (
        ("ungated_collision_rescue", "38e301b3cbad5707", (0.0, 3.0, 5.0, 7.0)),
        ("all_protects_collision", "a88f9e60e43c5ebc", (0.0, 1.0, 1.5, 3.0)),
    ),
}


def _arm_rows(run, cell, arm):
    family, split, kind = cell.split("_")
    cfg = historical._cfg(run / "code/hydra/config.yaml")
    if historical._labels(run, cfg) != (family, arm, kind):
        raise ValueError(f"{cell}/{arm}: archived Hydra planner, seed, CFG or refinement mismatch in {run}")
    raw, final, _ = load_aggregator_records(run)
    rows = {(str(r["log_name"]), str(r["scenario"])): r for r in raw}
    expected = historical.LEDGER[cell][0 if arm == "k0" else 2]
    if (len(raw) != historical.COHORTS[split] or len(rows) != len(raw)
            or final is None or abs(final - expected) > 0.0000501):
        raise ValueError(f"{cell}/{arm}: invalid cohort or official score {final!r} in {run}")
    for row in raw:
        if not math.isfinite(float(row["score"])):
            raise ValueError(f"{cell}/{arm}: non-finite per-scenario score")
    return rows, cfg


def _token_key(rows, prefix):
    matches = [key for key in rows if key[1].startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous/missing scenario prefix {prefix}: {matches}")
    return matches[0]


def _pick(keys, cell, role):
    # Deterministic choice independent of K15, trajectory corrections or scan order.
    return min(keys, key=lambda k: hashlib.sha256(
        ("|".join((cell, role) + k)).encode("utf-8")).digest())


def _log_path(root, row):
    name, token, kind = (str(row[k]) for k in ("log_name", "scenario", "scenario_type"))
    if any(Path(x).name != x or x in {"", ".", ".."} for x in (name, token, kind)):
        raise ValueError(f"Unexpected scenario identity: {(name, token, kind)}")
    # Layout from nuPlan's SimulationLogCallback. Match the planner directory
    # as a wildcard because historical wrappers used different display names.
    hits = [p for suffix in (".msgpack.xz", ".pkl.xz")
            for p in root.glob(f"*/{kind}/{name}/{token}/{token}{suffix}") if p.is_file()]
    if len(hits) != 1:
        raise ValueError(f"Need one K0 log for {kind}/{name}/{token} in {root}; found {hits}")
    return hits[0]


def select_cases(exp: Path, cells=None):
    """Select pinned failures, genuine all-vs-K0 gains, and ordinary matched controls."""
    exp = Path(exp).resolve()
    manifest = exp / "b4096_launch_gate_1210/inputs.json"
    if manifest.is_file():
        sources = json.loads(manifest.read_text(encoding="utf-8"))
    elif exp == historical.EXP:
        sources = historical.discover()
    else:
        raise FileNotFoundError(f"Missing archived input manifest {manifest}")
    cases = []
    for cell in (COHORT if cells is None else cells):
        k0_dir = Path(sources[cell]["k0"])
        all_dir = Path(sources[cell]["all"])
        k0, cfg = _arm_rows(k0_dir, cell, "k0")
        refined, _ = _arm_rows(all_dir, cell, "all")
        duration = float(cfg["simulation_history_buffer_duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"{cell}: invalid K0 simulation_history_buffer_duration={duration}")
        if k0.keys() != refined.keys():
            raise ValueError(f"{cell}: K0/all scenario keys differ")
        for key in k0:
            if k0[key]["scenario_type"] != refined[key]["scenario_type"]:
                raise ValueError(f"{cell}: scenario type mismatch for {key}")
        picks = []
        for role, prefix, times in COHORT[cell]:
            key = _token_key(k0, prefix)
            if role == "K20_all_DAC_loss":
                metric = "drivable_area_compliance"
                if not (float(k0[key][metric]) > 0 and float(refined[key][metric]) == 0):
                    raise ValueError(f"{cell}: archived DAC loss not confirmed for {key}")
            picks.append((role, key, times))
        rest = set(k0) - {key for _, key, _ in picks}
        rescues = [key for key in rest if float(k0[key]["score"]) == 0
                   and float(refined[key]["score"]) > 0]
        if rescues:
            picks.append(("K20_all_score_rescue", _pick(rescues, cell, "rescue"), UNIFORM))
        stable = [key for key in rest if min(float(k0[key]["score"]), float(refined[key]["score"])) >= .7
                  and abs(float(k0[key]["score"]) - float(refined[key]["score"])) <= .05]
        sample_types = {k0[key]["scenario_type"] for _, key, _ in picks}
        turns = [key for key in stable if "turn" in k0[key]["scenario_type"]]
        matched_turns = [key for key in turns if k0[key]["scenario_type"] in sample_types]
        if not stable:
            raise ValueError(f"{cell}: no paired successful control with both scores >=70 and difference <=5")
        controls = matched_turns or turns or stable
        label = "stable_turn_type_control" if turns else "stable_control"
        picks.append((label, _pick(controls, cell, "control"), UNIFORM))
        for role, key, times in picks:
            row = k0[key]
            cases.append(Case(cell, role, key[1], key[0], row["scenario_type"],
                              _log_path(k0_dir / "simulation_log", row), k0_dir, all_dir, duration, times,
                              float(row["score"]) * 100, float(refined[key]["score"]) * 100))
    return cases
