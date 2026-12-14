"""Read-only asset checks. Never run Friday's coordinator or any training entry point."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from scripts.ablation_1214 import protocol as p
from scripts.friday_relay_1211 import relay


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def runtime(cell, ids):
    py, env = relay.eval_runtime(cell.key, ids, p.CONFIG, p.WEIGHTS)
    env.update(PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0")
    if cell.native:
        env.update(FLOW_CONFIG=str(cell.native[0]), FLOW_CHECKPOINT=str(cell.native[1]))
    entry = Path(env["NUPLAN_DEVKIT_ROOT"]) / "nuplan/planning/script/run_simulation.py"
    if not entry.is_file() or not py.is_file():
        raise FileNotFoundError(f"Missing simulation entry or Python: {entry}, {py}")
    return py, env, Path(env["FLOW_CODE"]) if cell.native else relay.REPO, entry


def probe_native():
    """Obtain the schedule from the actual EMA model and exercise its DiT on CPU."""
    import torch

    from score_function.utils.config import load_config
    from score_function.utils.planner_utils import load_frozen_planner
    from scripts.ablation_1214.native import check_step_one, get_schedule

    cfg = load_config(p.CONFIG, relay.ROOT)
    model, args = load_frozen_planner(cfg, "cpu")
    schedule = get_schedule(model)
    # Synthetic inputs test the official x_start interface, never benchmark outcomes.
    m = args.predicted_neighbor_num
    inputs = {
        "ego_current_state": torch.tensor([[0., 0., 1., 0.]]),
        "neighbor_agents_past": torch.zeros(1, m, 1, 4),
        "route_lanes": torch.zeros(1, args.route_num, args.lane_len, 4),
    }
    inputs["neighbor_agents_past"][0, 0, 0, 2] = 1.
    inputs["neighbor_current_mask"] = ~inputs["neighbor_agents_past"][:, :, -1].ne(0).any(-1)
    inputs["route_lanes"][0, 0, :, 0] = 1.
    prediction = torch.zeros(1, 1 + m, args.future_len, 4)
    prediction[..., 2] = 1.
    prediction[:, 0, :, 0] = torch.arange(1, 81) * .25
    err = check_step_one(model, args.state_normalizer, inputs,
                         {"encoding": torch.zeros(1, 107, args.hidden_dim)}, prediction, schedule)
    print(f"[CPU] frozen DP {schedule} synthetic step-1 max_abs={err}", flush=True)
    return schedule


def validate_env(cells, ids):
    """Prove target imports in each planner's own environment, with CUDA hidden."""
    for family in ("dp", "flow"):
        cell = next((c for c in cells.values() if c.key.startswith(family + "_")), None)
        if cell is None:
            continue
        py, env, cwd, _ = runtime(cell, ids)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = "import os, pyarrow, hydra\n"
        if cell.native:
            code += """
from scripts.ablation_1214.flow import AuditedFlow
from flow_planner.planner import FlowPlanner
from evaluate_flow_score_queue import verify_flow_source, load_flow_sampling, native_preflight
verify_flow_source(os.environ["FLOW_CODE"])
load_flow_sampling(os.environ["FLOW_CONFIG"], 1.8)
native_preflight(os.environ["FLOW_CONFIG"], os.environ["FLOW_CHECKPOINT"], 1.8)
"""
        else:
            code += "from scripts.ablation_1214.dp import AblationDP"
        subprocess.run([str(py), "-c", code], env=env, cwd=cwd, check=True)


def prepare(tasks, ids):
    hashes = p.fingerprints()
    identity = p.weights()
    inputs = p.read(p.INPUTS)
    keys = p.CELLS if "sweep" in tasks else ("dp_hard_NR",)
    cells = {key: p.reference(key, inputs[key], identity, hashes) for key in keys}
    if "sweep" in tasks:
        p.require(len({c.native for c in cells.values() if c.native}) == 1,
                  "Different Flow-CLI assets across cohorts")
    validate_env(cells, ids)
    schedule = probe_native() if "native" in tasks else None
    p.require(hashes == p.fingerprints(), "Inputs changed during preflight")
    return cells, hashes, schedule


def sources():
    return {f.name: relay.file_hash(f) for f in sorted(Path(__file__).parent.glob("*.py"))}


def manifest(task, cells, hashes, schedule):
    result = dict(
        task=task, seed=20260922, checkpoint=str(p.WEIGHTS), inputs=str(p.INPUTS),
        fingerprints=hashes, K=20, gamma=0.1, sigma=0.1, heading_projection=True,
        speed_gate_mode="all", speed_horizon_steps=10, min_progress_ratio=0.,
        near_horizon_ramp_steps=0, flow_cfg=1.8 if task == "sweep" else None,
        order=list(cells), cohorts={
            key: dict(n=len(c.keys), scenarios_sha256=digest(c.keys), k0=str(c.ref),
                      k0_score=c.k0, archived_wsd_1_5=str(c.wsd), archived_score=c.wsd_score)
            for key, c in cells.items()},
        source_sha256=sources(),
        flow_assets={str(path): relay.file_hash(path)
                     for path in {a for c in cells.values() for a in c.native}},
    )
    if task == "native":
        result.update(schedule, decoder="x_start", schedule_source="frozen DP decoder.sde.marginal_prob",
                      init="one official DP draw per observed frame, four same-sample candidates",
                      closed_loop="execute selected ego only; later states may differ across rollouts",
                      step1_tolerance=1e-6, control="fresh K0, gate disabled")
    return result


def verify_assets(manifest, cell):
    p.require(sources() == manifest["source_sha256"], "Ablation code changed after preflight")
    p.require(p.fingerprints() == manifest["fingerprints"], "WSD or inputs changed")
    for path in cell.native:
        p.require(relay.file_hash(path) == manifest["flow_assets"][str(path)],
                  f"Flow asset changed: {path}")
