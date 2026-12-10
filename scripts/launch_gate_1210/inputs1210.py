"""Read-only, provenance-based lookup of the December nuPlan reference runs."""
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(os.environ.get("LAUNCH1210_ROOT", "/home/data/wyk")).resolve()
EXP = Path(os.environ.get("LAUNCH1210_EXP", ROOT / "dataset/nuplan/exp")).resolve()
OUT = Path(os.environ.get("LAUNCH1210_OUT", EXP / "b4096_launch_gate_1210")).resolve()
REPO = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score"
CFG = (WEIGHTS / "config.json").resolve()
CKPT = (WEIGHTS / "final_ema.pt").resolve()
ORDER = [
    "flow_hard_R", "flow_random_R", "dp_hard_R", "dp_random_R", "flow_random_NR",
    "dp_hard_NR", "flow_hard_NR", "dp_random_NR", "dp_val_R", "dp_val_NR",
    "flow_val_R", "flow_val_NR",
]
# K0, old B2048 S10-G K20, and B4096 K20 with the original all-speed gate.
# Pinned handoff 1cabd7c, docs/handoff_progress_and_plan_20261209.md lines 80–93.
LEDGER = {
    "dp_val_R": (82.8089, 82.8728, 83.3342),
    "dp_val_NR": (89.3719, 90.2533, 89.8145),
    "dp_random_R": (83.2410, 83.7486, 84.9655),
    "dp_random_NR": (89.2111, 90.2874, 89.4822),
    "dp_hard_R": (68.9618, 68.3225, 70.1269),
    "dp_hard_NR": (75.3152, 77.2965, 76.9619),
    "flow_val_R": (81.5160, 82.8623, 82.9285),
    "flow_val_NR": (87.6915, 88.8268, 88.4877),
    "flow_random_R": (83.4872, 83.0449, 83.5264),
    "flow_random_NR": (87.1852, 87.4049, 86.5997),
    "flow_hard_R": (68.2937, 67.9283, 68.6434),
    "flow_hard_NR": (73.4474, 74.9508, 76.1454),
}
V0_PUBLISHED = {"dp_hard_R": 69.8511, "dp_random_R": 83.9287,
                "flow_hard_R": 68.0551, "flow_random_R": 82.5630}
COHORTS = {"hard": 272, "random": 261, "val": 1118}
SEED = 20260922
FLOW_TARGETS = {"flow_score_cfg18.planner.FlowScorePlanner", "flow_score.planner.FlowScorePlanner"}
DP_TARGET = "score_function.planner.planner.ScoreFunctionPlanner"
SKIP = {"simulation_log", "simulation_logs", "aggregator_metric", "metrics", "metric", "code",
        "refinement_audit", "logs", ".git", "models", "tb", "nuplan", "traces"}


@lru_cache(maxsize=256)
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _match(actual, reported):
    return abs(actual - reported) <= 0.0000501


def _under_exp(path):
    return path == EXP or EXP in path.parents


def _runs_from_value(value, base, runs):
    if isinstance(value, dict):
        for item in value.values():
            _runs_from_value(item, base, runs)
    elif isinstance(value, list):
        for item in value:
            _runs_from_value(item, base, runs)
    elif isinstance(value, str) and 1 < len(value) < 1500 and "/" in value and "\n" not in value:
        ref = Path(value)
        for path in ([ref] if ref.is_absolute() else [base / ref, EXP / ref]):
            path = path.resolve()
            if not _under_exp(path):
                continue
            if path.suffix == ".parquet":
                path = path.parent.parent if path.parent.name == "aggregator_metric" else path.parent
            elif path.name == "config.yaml" and path.parent.name == "hydra":
                path = path.parents[2]
            if (path / "code/hydra/config.yaml").is_file():
                runs.add(path)
            elif path.is_dir() and path != EXP and path.parent != EXP:
                runs.update(p.parent for p in path.glob("*/code") if (p / "hydra/config.yaml").is_file())


def _inventory():
    runs, links, recorded = set(), set(), set()
    roots = {EXP / n for n in (
        "overnight_vmin_1208", "reactive_diag_b4096_s05g_20261208",
        "dp_flow_R_b4096_20261202", "decision_eval_1209",
        "reactive_diag_b4096_vmin15_20261208",
    )}
    for pattern in ("*vmin*1208*", "*vmin*20261208*", "*b4096*1208*"):
        roots.update(EXP.glob(pattern))
    for root in sorted(roots):
        if not root.is_dir() or root.resolve() == OUT:
            continue
        for cur, dirs, files in os.walk(root):
            here = Path(cur)
            if "code" in dirs and (here / "code/hydra/config.yaml").is_file():
                runs.add(here.resolve())
                dirs[:] = []
                continue
            dirs[:] = [s for s in dirs if s not in SKIP and not s.endswith("_smoke")]
            for name in files:
                if name.lower() in {"results.json", "overview.json"} or name.endswith("_summary.json"):
                    data = read_json(here / name)
                    explicit = set()
                    _runs_from_value(data, here, explicit)
                    runs.update(explicit)
                    recorded.update(explicit)
                    entries = data if isinstance(data, list) else [data]
                    for item in entries:
                        src = item.get("sources", {}) if isinstance(item, dict) else {}
                        k0_refs, k20_refs = set(), set()
                        _runs_from_value(src.get("k0_parquet"), here, k0_refs)
                        _runs_from_value(src.get("k20_parquet"), here, k20_refs)
                        if len(k0_refs) == len(k20_refs) == 1:
                            links.add((k0_refs.pop(), k20_refs.pop()))
    # Direct output locations of the official DP launcher, plus frozen v4 native entries
    # and the seed-matrix K0 for DP hard/random NR (omitted from v4).
    v4 = EXP / "baselines8_flowcfg18_seed20260922_1028_v4"
    for cell in ORDER:
        family, split, sim = cell.split("_")
        variant = "flow_planner" if family == "flow" else "diffusion_planner"
        candidate = v4 / f"{split}_{sim}" / variant / "native"
        if (candidate / "code/hydra/config.yaml").is_file():
            runs.add(candidate.resolve())
    # The DP seed matrix stores result_dir per completed job. These two native
    # runs predate v4, which contains only Flow in the hard/random NR cells.
    for split in ("hard", "random"):
        receipt = EXP / "score_G_seed_k_1015_v1" / "jobs" / f"{split}_NR_seed{SEED}_K0.json"
        if receipt.is_file():
            job = read_json(receipt)
            if job.get("state") == "complete":
                from_receipt = set()
                _runs_from_value(job.get("result_dir"), receipt.parent, from_receipt)
                runs.update(from_receipt)
                recorded.update(from_receipt)
    sims = EXP / "exp/simulation"
    for challenge in ("closed_loop_reactive_agents", "closed_loop_nonreactive_agents"):
        for folder in ("test14-hard", "test14-random", "val14"):
            directory = sims / challenge / "score_function" / folder
            for cs in directory.glob("*/code/hydra/config.yaml"):
                runs.add(cs.parents[2].resolve())
    plan = v4 / "plan.json"
    cohorts = read_json(plan).get("cohorts", {}) if plan.exists() else {}
    return sorted(runs), cohorts, links, recorded


@lru_cache(maxsize=128)
def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_file(a, b):
    x, y = Path(a).resolve(), Path(b).resolve()
    return x == y or (x.is_file() and y.is_file() and x.stat().st_size == y.stat().st_size
                      and _hash(x) == _hash(y))


def _cfg(path):
    import yaml
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid saved Hydra YAML: {exc}") from exc
    # Most archived run configs are resolved. Resolve only the metadata this reader
    # needs if a native Hydra launch persisted interpolations elsewhere in the tree.
    fields = ["seed", "runner_report_file", "observation._target_", "ego_controller._target_"]
    for name, pl in (cfg.get("planner") or {}).items():
        if isinstance(pl, dict):
            fields.extend(f"planner.{name}.{k}" for k in pl if k not in
                          ("past_trajectory_sampling", "future_trajectory_sampling"))
    for name, agg in (cfg.get("metric_aggregator") or {}).items():
        if isinstance(agg, dict):
            fields.append(f"metric_aggregator.{name}.challenge_name")
    source = None
    for field in fields:
        parent = cfg
        parts = field.split(".")
        for part in parts[:-1]:
            parent = parent.get(part, {}) if isinstance(parent, dict) else {}
        value = parent.get(parts[-1]) if isinstance(parent, dict) else None
        if isinstance(value, str) and "${" in value:
            from hydra.core.utils import setup_globals
            from omegaconf import OmegaConf
            if source is None:
                setup_globals()
                source = OmegaConf.load(path)
            parent[parts[-1]] = OmegaConf.select(source, field)
    return cfg


def _labels(run, cfg):
    """Return resolved planner family, arm and type of environment, independently of run name."""
    planners = cfg.get("planner", {})
    if not isinstance(planners, dict) or len(planners) != 1:
        return None
    planner = next(iter(planners.values()))
    if not isinstance(planner, dict):
        return None
    target = planner.get("_target_")
    if target != DP_TARGET and target not in FLOW_TARGETS:
        return None
    dp = target == DP_TARGET
    if not dp and (cfg.get("seed") != SEED or planner.get("evaluation_seed") != SEED or planner.get("cfg_weight") != 1.8):
        return None
    settings = {}
    if dp:
        saved = planner.get("score_config")
        if not saved or not Path(saved).is_file():
            raise ValueError("missing archived DP score_config")
        settings = read_json(Path(saved))
        if (planner.get("reference_seed") if planner.get("reference_seed") is not None
                else settings.get("reference_seed")) != SEED:
            return None
    refine = dict(settings.get("refinement", {}))
    refine.update({k: v for k, v in planner.items() if v is not None})
    steps = refine.get("steps")
    if steps == 0:
        arm = "k0"
    elif steps == 20 and refine.get("gamma") == .1 and refine.get("heading_projection", True) is True:
        path = planner.get("score_checkpoint")
        if not path or not _same_file(path, CKPT):
            return None
        if not dp:
            saved = planner.get("score_config")
            if not saved or not Path(saved).is_file():
                raise ValueError("missing archived Flow score_config")
            settings = read_json(Path(saved))
        sigma = settings.get("training", {}).get("sigma")
        if sigma != .1 or (not dp and planner.get("sigma", .1) != .1):
            return None
        if refine.get("min_progress_ratio", 0) != 0 or refine.get("near_horizon_ramp_steps", 0) != 0:
            return None
        vmin = refine.get("min_speed_mps", 0)
        if vmin == 0:
            arm = "v0"
        elif (vmin == 1.5 and refine.get("speed_horizon_steps", 10) == 10
              and refine.get("speed_gate_mode", "all") == "all"):
            arm = "all"
        else:
            return None
    else:
        return None
    known = {"closed_loop_nonreactive_agents": "NR", "closed_loop_reactive_agents": "R"}
    names = {a.get("challenge_name") for a in (cfg.get("metric_aggregator") or {}).values() if isinstance(a, dict)}
    names.discard(None)
    if len(names) == 1 and next(iter(names)) in known:
        kind = known[next(iter(names))]
    else:
        observation = (cfg.get("observation") or {}).get("_target_", "").rsplit(".", 1)[-1]
        if observation not in ("TracksObservation", "IDMAgents"):
            raise ValueError("cannot verify closed-loop observation/challenge")
        kind = "R" if observation == "IDMAgents" else "NR"
    if cfg.get("ego_controller", {}).get("_target_", "").endswith(".LogPlaybackController"):
        return None
    return "dp" if dp else "flow", arm, kind


def _read_result(run):
    import pandas as pd
    reports = list((run / "aggregator_metric").glob("*.parquet"))
    if len(reports) != 1:
        raise ValueError(f"expected one aggregate, found {len(reports)}")
    data = pd.read_parquet(reports[0], columns=["scenario", "log_name", "num_scenarios", "score"])
    final = data.loc[data.scenario.eq("final_score")]
    detail = data.loc[data.log_name.notna()]
    if (len(final) != 1 or final.iloc[0].num_scenarios != len(detail)
            or detail.scenario.isna().any() or not detail.score.map(lambda x: math.isfinite(float(x))).all()):
        raise ValueError("incomplete or non-finite aggregator output")
    keys = frozenset(zip(detail.log_name.astype(str), detail.scenario.astype(str)))
    if len(keys) != len(detail):
        raise ValueError("duplicate aggregator scenario identity")
    return keys, 100 * float(final.iloc[0].score)


def _runner_keys(run, cfg):
    import pandas as pd
    name = cfg.get("runner_report_file", "runner_report.parquet")
    if not isinstance(name, str):
        raise ValueError("invalid runner_report_file")
    path = Path(name) if Path(name).is_absolute() else run / name
    df = pd.read_parquet(path, columns=["scenario_name", "log_name", "succeeded"])
    keys = frozenset(zip(df.log_name.astype(str), df.scenario_name.astype(str)))
    if (len(keys) != len(df) or not df.succeeded.eq(True).fillna(False).all()
            or df[["scenario_name", "log_name"]].isna().any().any()):
        raise ValueError("duplicate or failed runner rows")
    return keys


def discover():
    """Return unique on-disk reference run directories and 0..100 official scores."""
    runs, cohorts, links, recorded = _inventory()
    by_arm = defaultdict(list)
    errors = []
    for run in runs:
        if not (run / "code/hydra/config.yaml").is_file():
            continue
        try:
            cfg = _cfg(run / "code/hydra/config.yaml")
            labels = _labels(run, cfg)
            if labels is None:
                continue
            family, arm, kind = labels
            keys, score = _read_result(run)
            split = next((s for s, n in COHORTS.items() if len(keys) == n), None)
            if split is None:
                continue
            key = f"{family}_{split}_{kind}"
            k0, _, all_score = LEDGER[key]
            anchor = {"k0": k0, "all": all_score, "v0": V0_PUBLISHED.get(key)}[arm]
            if anchor is not None and not _match(score, anchor):
                continue
            cohort = cohorts.get(f"{split}_{kind}")
            if cohort is not None and keys != frozenset(tuple(x) for x in cohort):
                raise ValueError(f"scenario identities differ from v4 {split}_{kind}")
            if keys != _runner_keys(run, cfg):
                raise ValueError("aggregator/runner scene identities differ")
            by_arm[key, arm].append((run, score, keys, cfg))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            errors.append(f"{run}: {exc}")
    result = {}
    problems = []
    for key in ORDER:
        chosen = {}
        references = {arm: {r[0]: r for r in by_arm[key, arm]} for arm in ("k0", "all", "v0")}
        def bound(arm):
            return {(x, y) for x, y in links if x in references["k0"] and y in references[arm]}
        matched = bound("all")
        if len(matched) > 1:
            problems.append(f"{key}: ambiguous archived (K0, all) pairs: {sorted(matched)}")
            continue
        if matched:
            k0_path, all_path = matched.pop()
            chosen = {"k0": references["k0"][k0_path], "all": references["all"][all_path]}
        for arm in ("k0", "all", "v0"):
            if arm in chosen:
                continue
            available = references[arm]
            paths = set(available)
            v0_links = bound("v0")
            if arm == "k0":
                linked_k0s = {x for x, _ in v0_links}
                family, split, kind = key.split("_")
                variant = "flow_planner" if family == "flow" else "diffusion_planner"
                canonical = EXP / "baselines8_flowcfg18_seed20260922_1028_v4" / f"{split}_{kind}" / variant / "native"
                paths = linked_k0s or (paths & recorded) or (paths & {canonical}) or paths
            elif arm == "v0":
                exact = {y for x, y in v0_links if "k0" in chosen and x == chosen["k0"][0]}
                paths = exact or {y for _, y in v0_links} or (paths & recorded) or paths
            else:
                paths = (paths & recorded) or paths
            if not paths and arm == "v0":
                print(f"{key}: no verified B4096 vmin=0 reference", file=sys.stderr)
                continue
            if len(paths) != 1:
                problems.append(f"{key}/{arm}: expected a unique run, got {len(paths)}: {sorted(paths)}")
            else:
                chosen[arm] = available[paths.pop()]
        if "k0" not in chosen or "all" not in chosen:
            continue
        ref, all_run = chosen["k0"], chosen["all"]
        if any(r[2] != ref[2] for r in chosen.values()):
            problems.append(f"{key}: the selected arms have different (log_name, scenario) keys")
        def native(row):
            planner = next(iter(row[3]["planner"].values()))
            if key.startswith("flow_"):
                return tuple(Path(planner[n]).resolve() for n in ("config_path", "checkpoint_path"))
            cfg = read_json(Path(planner["score_config"]))
            opts = cfg["paths"]
            base = Path(planner.get("root") or opts["root"])
            return tuple((base / opts[n]).resolve() for n in ("planner_args", "planner_checkpoint"))
        expected_assets = native(ref)
        for arm, row in chosen.items():
            same_native = all(_same_file(a, b) for a, b in zip(native(row), expected_assets))
            if not same_native:
                problems.append(f"{key}/{arm}: native planner checkpoint or model config differs from K0")
        result[key] = {"k0": str(ref[0]), "all": str(all_run[0]),
                       "v0": str(chosen["v0"][0]) if "v0" in chosen else None,
                       "k0_score": ref[1], "all_score": all_run[1], "old_score": LEDGER[key][1]}
    if problems:
        raise RuntimeError("Reference discovery failed:\n" + "\n".join(problems)
                           + "\nIncomplete candidate diagnostics:\n" + "\n".join(errors[:30]))
    return result


if __name__ == "__main__":
    print(json.dumps(discover(), indent=2))
