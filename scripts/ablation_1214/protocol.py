"""Read-only Friday anchors and fresh, paired 1214 evaluation configurations."""
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from score_function.utils.speed_gate import validate_speed_gate
from scripts import evaluate_flow_reactive_ramp as flow
from scripts import evaluate_native_score_queue as shared
from scripts.ablation_1214.report import read_aggregate
from scripts.friday_relay_1211 import relay
from scripts.launch_gate_1210 import inputs1210 as assets
from scripts.vmin0_rest8_1210.queue_vmin0 import match_simulation
from scripts.vmin0_rest8_1210.queue_vmin0 import output_paths_safe as _safe

TASK = "b4096_wsd"
SEED = 20260922
CELLS = relay.EVAL_CELLS
SCORE = relay.ROOT / "outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score"
CONFIG, WEIGHTS = SCORE / "config.json", SCORE / "final_ema.pt"
# relay.load_inputs() may write a manifest into a live directory. Never call it here.
INPUTS = relay.OUT / "inputs.json"
DP_TARGET = "scripts.ablation_1214.dp.AblationDP"
FLOW_TARGET = "scripts.ablation_1214.flow.AuditedFlow"
read = relay.read_json


def require(ok, why):
    if not ok:
        raise ValueError(why)


def same_score(x, y):
    return math.isclose(float(x), float(y), abs_tol=0.00011, rel_tol=0)


def weights():
    """Strictly bind E150, including DP checkpoint, source and normalization identity."""
    from score_function.utils.checkpoint import load_selected
    from score_function.utils.config import load_config
    from score_function.utils.planner_utils import planner_identity

    cfg = load_config(CONFIG, relay.ROOT)
    _, state = load_selected(cfg, WEIGHTS, "cpu")
    tr, model = cfg["training"], cfg["model"]
    require(state["config"] == read(CONFIG) and state["weight_kind"] == "ema"
            and state.get("criterion") == "final_epoch_ema_export"
            and (state["epoch"], state["step"], state["sigma_score"]) == (150, 34650, 0.1)
            and model.get("num_blocks", 1) == 1 and model["parameterization"] == "score"
            and not model.get("neighbor_future", False)
            and tr["batch_size"] == 4096 and tr["lr_schedule"] == "cosine_decay"
            and Path(tr["init_from_checkpoint"]).resolve() == (relay.B4096_SRC / "last.pt").resolve()
            and state["planner"] == planner_identity(cfg),
            f"Require S10-G-B4096-WSD E150 final EMA and original frozen DP: {WEIGHTS}")
    return state["planner"]


def fingerprints():
    return dict(config_sha256=relay.file_hash(CONFIG), checkpoint_sha256=relay.file_hash(WEIGHTS),
                inputs_sha256=relay.file_hash(INPUTS))


def planner(cfg):
    require(len(cfg["planner"]) == 1, "Expected exactly one planner")
    return next(iter(cfg["planner"].values()))


def output_paths_safe(cfg, run):
    run = Path(run).resolve()
    _safe(cfg, run)
    for field_name in ("frame_dir", "trace_dir", "audit_dir"):
        path = planner(cfg).get(field_name)
        if path is not None:
            require(run in Path(path).resolve().parents, f"{field_name} outside {run}")


@dataclass
class Cell:
    key: str
    ref: Path
    base: dict
    keys: list
    k0: float
    native: tuple
    wsd: Path
    wsd_score: float
    resources: dict = field(default_factory=dict)


def reference(key, row, identity, hashes):
    """Bind K0 to the E150 receipt. The manifest's 'all' entry predates cooldown."""
    require(key in CELLS, f"Unknown cell {key}")
    family, split, mode = key.split("_")
    ref = Path(row["k0"]).resolve(strict=True)
    cfg, _, keys, k0 = read_aggregate(ref, assets.COHORTS[split])
    require(assets._labels(ref, cfg) == (family, "k0", mode)
            and same_score(k0, row["k0_score"]) and same_score(k0, assets.LEDGER[key][0]),
            f"{key}: invalid 20260922 K0 archive")
    p = planner(cfg)
    native = ()
    if family == "dp":
        from score_function.utils.config import load_config
        from score_function.utils.planner_utils import planner_identity

        raw = load_config(p["score_config"], p.get("root"))
        require(p.get("device", "cuda") == "cuda" and planner_identity(raw) == identity,
                f"{key}: different frozen DP assets or device")
    else:
        def asset(field_name, variable, name):
            original = Path(p[field_name])
            if original.is_file():
                return original.resolve()
            default = Path(os.environ.get("FLOW_CODE", relay.ROOT / "Flow-Planner")) / "checkpoints" / name
            return Path(os.environ.get(variable, default)).resolve(strict=True)

        native = (asset("config_path", "FLOW_CONFIG", "model_config.yaml"),
                  asset("checkpoint_path", "FLOW_CHECKPOINT", "model.pth"))
        flow.validate_reference_k0(cfg, SEED, 1.8, *native, reference_dir=ref)

    receipt = relay.OUT / "eval" / TASK / key / "done.json"
    doc = read(receipt)
    require(doc["state"] == "complete" and doc["task"] == TASK and doc["key"] == key
            and doc["epoch"] == 150 and doc["n"] == len(keys) and doc["fingerprints"] == hashes
            and Path(doc["k0"]).resolve() == ref and same_score(doc["k0_score"], k0),
            f"Incompatible WSD receipt: {receipt}")
    wsd = Path(doc["run"]).resolve(strict=True)
    cell = Cell(key, ref, cfg, keys, k0, native, wsd, float(doc["score"]))
    expected = _build(cell, 1.5, "ours", wsd, 8, False, archived=True)
    previous, score = _validate(cell, 1.5, wsd, expected)
    require(same_score(score, doc["score"]), f"Changed WSD result: {wsd}")
    cell.wsd_score = score
    cell.resources = previous
    return cell


def _build(cell, vmin, variant, run, workers, paired_check, *, archived):
    require(type(workers) is int and workers >= 1, "Expected positive GPU count")
    native_only = ("k0", "dp_native_frozen_nbr", "dp_native_joint")
    if variant != "ours":
        require(cell.key == "dp_hard_NR" and variant in native_only,
                f"Invalid {variant} for {cell.key}")
        paired_check = True
    if paired_check:
        require(cell.key == "dp_hard_NR", "Four-way checks require DP test14-hard NR")
    run = Path(run).resolve()
    vmin, _, _ = validate_speed_gate(0.0 if variant == "k0" and vmin is None else vmin, 10)
    if variant == "k0":
        # One no-op K0 control serves every vmin, including the ungated comparison.
        vmin = 0.0
    if cell.key.startswith("flow_"):
        cfg = flow.make_projected_config(
            cell.base, *cell.native, run, cell.keys, CONFIG, WEIGHTS, cfg_weight=1.8,
            steps=20, gamma=0.1, sigma=0.1, ramp_steps=0, ramp_mode="linear",
            min_progress_ratio=0.0, min_speed_mps=vmin, speed_horizon_steps=10,
            speed_gate_mode="all", workers=workers, seed=SEED,
        )
        cfg.update(number_of_gpus_allocated_per_simulation=0.125,
                   number_of_cpus_allocated_per_simulation=2, max_callback_workers=4)
        cfg["scenario_builder"]["max_workers"] = min(16, workers * 2)
        cfg["worker"]["threads_per_node"] = min(120, workers * 15)
        if not archived:
            planner(cfg).update(_target_=FLOW_TARGET, frame_dir=str(run / "frames"))
    else:
        # Preserve the simulator seed. DP sets its own per-timestamp seed via reference_seed.
        cfg = shared.execution_config(cell.base, run, workers)
        for name in ("number_of_gpus_allocated_per_simulation", "number_of_cpus_allocated_per_simulation",
                     "max_callback_workers", "disable_callback_parallelization"):
            if name in cell.resources:
                cfg[name] = cell.resources[name]
        for group, name in (("scenario_builder", "max_workers"), ("worker", "threads_per_node")):
            value = cell.resources.get(group, {}).get(name)
            if value is not None:
                cfg[group][name] = max(1, int(value * workers / 8))
        p = planner(cfg)
        p.update(relay.EVAL_PARAMS, steps=0 if variant == "k0" else 20,
                 min_speed_mps=vmin, score_config=str(CONFIG), score_checkpoint=str(WEIGHTS),
                 reference_seed=SEED, root=str(relay.ROOT), device="cuda", trace_dir=None)
        if not archived:
            p.update(_target_=DP_TARGET, variant=variant, paired_check=paired_check, frame_dir=str(run / "frames"))
        cfg["scenario_filter"].update(
            scenario_tokens=sorted({t for _, t in cell.keys}),
            log_names=sorted({log for log, _ in cell.keys}),
            shuffle=False, num_scenarios_per_type=None, limit_total_scenarios=None,
        )
    output_paths_safe(cfg, run)
    return cfg


def build(cell, vmin, variant, run, workers, paired_check=False):
    return _build(cell, vmin, variant, run, workers, paired_check, archived=False)


def _validate(cell, vmin, run, expected):
    cfg, _, keys, score = read_aggregate(run, len(cell.keys))
    output_paths_safe(cfg, run)
    require(keys == cell.keys, f"Scenario cohort differs from K0: {run}")
    require(shared.evaluation_signature(cfg) == shared.evaluation_signature(expected),
            f"Model or evaluation settings changed: {run}")
    match_simulation(shared, cell.base, cfg)
    if cell.key.startswith("flow_"):
        flow.check_flexible_audits(
            run, len(keys), expected_epoch=150, expected_steps=20, expected_gamma=0.1,
            expected_sigma=0.1, expected_ramp_steps=0, expected_ramp_mode="linear",
            expected_min_progress_ratio=0.0, expected_min_speed_mps=vmin,
            expected_speed_horizon_steps=10, expected_speed_gate_mode="all",
            expected_seed=SEED, expected_cfg_weight=1.8,
        )
    return cfg, score


def validate(cell, vmin, variant, run, workers, paired_check=False):
    expected = build(cell, vmin, variant, run, workers, paired_check)
    _, score = _validate(cell, vmin, Path(run).resolve(), expected)
    return score
