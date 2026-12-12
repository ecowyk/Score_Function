"""Five paired inference seeds on the 12 archived nuPlan cohorts, frozen B4096-WSD."""
import math
import os
from dataclasses import dataclass
from pathlib import Path

from scripts.friday_relay_1211 import relay
from scripts.launch_gate_1210 import inputs1210 as assets
from scripts.vmin0_rest8_1210.queue_vmin0 import match_simulation, output_paths_safe

import evaluate_flow_reactive_ramp as flow
import evaluate_native_score_queue as shared

TASK = "b4096_wsd"
SEEDS = tuple(range(20260920, 20260925))
ANCHOR = relay.SEED
CELLS = relay.EVAL_CELLS
SCORE = next(s["run_root"] for s in relay.prepare_task_specs(8) if s["name"] == TASK) / "score"
CONFIG, WEIGHTS = SCORE / "config.json", SCORE / "final_ema.pt"
INPUTS = relay.OUT / "inputs.json"
OUT = relay.EXP / "b4096_wsd_multiseed_1212"
OLD = relay.EXP / "score_G_seed_k_1015_v1/jobs"
read = relay.read_json


def require(ok, why):
    if not ok:
        raise ValueError(why)


def same_score(x, y):
    return math.isclose(float(x), float(y), abs_tol=0.00011, rel_tol=0)


def weights():
    from score_function.utils.checkpoint import load_selected
    from score_function.utils.config import load_config
    from score_function.utils.planner_utils import planner_identity

    cfg = load_config(CONFIG, relay.ROOT)
    _, state = load_selected(cfg, WEIGHTS, "cpu")
    tr = cfg["training"]
    require(state["config"] == read(CONFIG) and state["weight_kind"] == "ema"
            and state.get("criterion") == "final_epoch_ema_export"
            and (state["epoch"], state["step"], state["sigma_score"]) == (150, 34650, 0.1)
            and cfg["model"].get("num_blocks", 1) == 1
            and tr["batch_size"] == 4096 and tr["lr_schedule"] == "cosine_decay"
            and Path(tr["init_from_checkpoint"]).resolve() == (relay.B4096_SRC / "last.pt").resolve()
            and state["planner"] == planner_identity(cfg),
            "Require the original S10-G-B4096-WSD E150 final EMA and frozen DP")
    return state["planner"]


def fingerprints():
    return dict(config_sha256=relay.file_hash(CONFIG), checkpoint_sha256=relay.file_hash(WEIGHTS),
                inputs_sha256=relay.file_hash(INPUTS))


def planner(cfg):
    require(len(cfg["planner"]) == 1, "Expected exactly one planner")
    return next(iter(cfg["planner"].values()))


def dp_control(cfg, seed, identity):
    from score_function.utils.config import load_config
    from score_function.utils.planner_utils import planner_identity

    p = planner(cfg)
    raw = load_config(p["score_config"], p.get("root"))
    actual_seed = p.get("reference_seed")
    if actual_seed is None:
        actual_seed = raw["reference_seed"]
    steps = p.get("steps")
    if steps is None:
        steps = raw["refinement"]["steps"]
    require(p["_target_"] == relay.DP_TARGET and type(steps) is int and steps == 0
            and type(actual_seed) is int and actual_seed == seed
            and p.get("device", "cuda") == "cuda" and planner_identity(raw) == identity,
            f"Wrong DP K0, planner assets or reference_seed for {seed}")


@dataclass
class Cell:
    key: str
    ref: Path
    base: dict
    keys: list
    k0: float
    native: tuple
    resources: dict


def reference(key, row, identity):
    """Read the official control once. Its actual scenario keys define all ten arms."""
    family, split, mode = key.split("_")
    ref = Path(row["k0"]).resolve(strict=True)
    base, _, keys, score = shared.read_result(ref, assets.COHORTS[split])
    require(assets._labels(ref, base) == (family, "k0", mode)
            and same_score(score, row["k0_score"]) and same_score(score, assets.LEDGER[key][0]),
            f"{key}: invalid 20260922 K0 archive")
    p = planner(base)
    native, resources = (), {}
    if family == "dp":
        dp_control(base, ANCHOR, identity)
        # Reuse the proven Ray resource profile, never the old K20 weights.
        previous = relay.OUT / "eval" / TASK / key / "done.json"
        try:
            resources = shared.load_saved_config(Path(read(previous)["run"]))
        except (OSError, KeyError, TypeError, ValueError):
            # The seed-22 WSD archive is optional. Missing scheduling data only
            # changes the worker profile, never the model or paired scenarios.
            if (Path(row["all"]) / "code/hydra/config.yaml").is_file():
                resources = shared.load_saved_config(Path(row["all"]))
    else:
        def asset(field, variable, filename):
            original = Path(p[field])
            if original.is_file():
                return original.resolve()
            default = Path(os.environ["FLOW_CODE"]) / "checkpoints" / filename
            return Path(os.environ.get(variable, default)).resolve(strict=True)

        native = (asset("config_path", "FLOW_CONFIG", "model_config.yaml"),
                  asset("checkpoint_path", "FLOW_CHECKPOINT", "model.pth"))
        flow.validate_reference_k0(base, ANCHOR, 1.8, *native, reference_dir=ref)
    return Cell(key, ref, base, keys, score, native, resources)


def build(cell, seed, k, run, workers):
    require(seed in SEEDS and k in (0, 20), "Unknown seed or arm")
    run = Path(run).resolve()
    if cell.key.startswith("flow_"):
        if k == 0:
            cfg = flow.flow_queue.make_config(dict(cell.base, seed=seed), *cell.native, run,
                                              cell.keys, 0, CONFIG, WEIGHTS, cfg_weight=1.8)
            flow.validate_reference_k0(cfg, seed, 1.8, *cell.native)
        else:
            cfg = flow.make_projected_config(
                cell.base, *cell.native, run, cell.keys, CONFIG, WEIGHTS, cfg_weight=1.8,
                steps=20, gamma=0.1, sigma=0.1, ramp_steps=0, ramp_mode="linear",
                min_progress_ratio=0.0, min_speed_mps=1.5, speed_horizon_steps=10,
                speed_gate_mode="all", workers=workers, seed=seed,
            )
        cfg.update(number_of_gpus_allocated_per_simulation=0.125,
                   number_of_cpus_allocated_per_simulation=2, max_callback_workers=4)
        cfg["scenario_builder"]["max_workers"] = min(16, workers * 2)
        cfg["worker"]["threads_per_node"] = min(120, workers * 15)
    else:
        # Preserve the archived simulator seed. DP varies only its per-timestamp noise.
        cfg = shared.execution_config(cell.base, run, workers)
        for name in ("number_of_gpus_allocated_per_simulation", "number_of_cpus_allocated_per_simulation",
                     "max_callback_workers", "disable_callback_parallelization"):
            if name in cell.resources:
                cfg[name] = cell.resources[name]
        for group, name in (("scenario_builder", "max_workers"), ("worker", "threads_per_node")):
            value = cell.resources.get(group, {}).get(name)
            if value is not None:
                cfg[group][name] = max(1, int(value * workers / 8))
        # DP initializes its score module even on the no-op K0 path.
        planner(cfg).update(relay.EVAL_PARAMS, steps=k, reference_seed=seed,
                            score_config=str(CONFIG), score_checkpoint=str(WEIGHTS),
                            root=str(relay.ROOT), device="cuda", trace_dir=None)
        cfg["scenario_filter"].update(
            scenario_tokens=sorted({t for _, t in cell.keys}),
            log_names=sorted({log for log, _ in cell.keys}),
            shuffle=False, num_scenarios_per_type=None, limit_total_scenarios=None,
        )
    output_paths_safe(cfg, run)
    return cfg


def validate(cell, seed, k, run, workers):
    expected = build(cell, seed, k, run, workers)
    cfg, _, _, score = shared.validate_reuse(run, expected, cell.keys)
    match_simulation(shared, cell.base, cfg)
    if cell.key.startswith("flow_") and k:
        flow.check_flexible_audits(
            run, len(cell.keys), expected_epoch=150, expected_steps=20, expected_gamma=0.1,
            expected_sigma=0.1, expected_ramp_steps=0, expected_ramp_mode="linear",
            expected_min_progress_ratio=0.0, expected_min_speed_mps=1.5,
            expected_speed_horizon_steps=10, expected_speed_gate_mode="all",
            expected_seed=seed, expected_cfg_weight=1.8,
        )
    require(0 <= score <= 100, f"Invalid score at {run}")
    return score


def archived(cell, seed, k, identity, hashes, workers):
    """Use only verified 20260922 pairs and previous DP NR K0 controls."""
    if seed == ANCHOR and k == 0:
        return cell.ref, cell.k0
    if seed == ANCHOR:
        path = relay.OUT / "eval" / TASK / cell.key / "done.json"
        if not path.is_file():
            return None
        doc = read(path)
        require(doc["state"] == "complete" and doc["task"] == TASK and doc["key"] == cell.key
                and doc["epoch"] == 150 and doc["n"] == len(cell.keys)
                and doc["fingerprints"] == hashes and Path(doc["k0"]).resolve() == cell.ref
                and same_score(doc["k0_score"], cell.k0), f"Incompatible Friday receipt: {path}")
        run = Path(doc["run"]).resolve(strict=True)
        score = validate(cell, seed, k, run, workers)
        require(same_score(score, doc["score"]), f"Changed Friday score: {path}")
        return run, score
    if k or cell.key not in ("dp_random_NR", "dp_hard_NR"):
        return None
    setting = cell.key[3:]
    label = f"{setting}_seed{seed}_K0"
    path = OLD / f"{label}.json"
    if not path.is_file():
        return None
    doc = read(path)
    require(doc["state"] == "complete" and doc["id"] == label and doc["setting"] == setting
            and doc["seed"] == seed and doc["K"] == 0, f"Invalid legacy control receipt: {path}")
    run = Path(doc["result_dir"]).resolve(strict=True)
    cfg, _, keys, score = shared.read_result(run, len(cell.keys))
    dp_control(cfg, seed, identity)
    lhs, rhs = shared.evaluation_signature(cfg), shared.evaluation_signature(cell.base)
    for signature in (lhs, rhs):
        p = next(iter(signature.pop("planner").values()))
        signature["sampling"] = [p.get(field) for field in
                                 ("past_trajectory_sampling", "future_trajectory_sampling")]
    require(lhs == rhs and keys == cell.keys and [list(x) for x in keys] == doc["scenario_keys"]
            and same_score(score, 100 * doc["metrics"]["score"]), f"Unpaired DP archive: {path}")
    return run, score
