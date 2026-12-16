"""Original UrbanDriver, PlanTF E24, PDM-Open and PLUTO w/o refine.

Per-family overrides (absolute paths) are code for the native checkout,
source for a K0 plan.json, simulation directory or YAML, and checkpoint for
the native weights. An optional checkpoint_sha256 may further pin those bytes.
Defaults under /home/data/wyk are tuplan_garage (urban and pdm), planTF and
pluto. We use archived K0 planner settings only. No archived score config,
scenario filter, output directory, results, or worker options are imported.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

VARIANTS = {"urban": "urban_driver", "plantf": "plantf_epoch24",
            "pdm": "pdm_open", "pluto": "pluto_wo_refine"}
CHECKOUTS = {"urban": "tuplan_garage", "plantf": "planTF", "pdm": "tuplan_garage", "pluto": "pluto"}
HARD = {
    "urban": "exp/simulation/closed_loop_nonreactive_agents/urbandriver/test14-hard/raw_8gpu_*",
    "plantf": "plantf_last_hard_NR_*/full",
    "pdm": "native_score_queue_*/pdm_open/raw",
    "pluto": "pluto_score_queue_*/pluto_wo_refine/raw",
}
ML = "nuplan.planning.simulation.planner.ml_planner.ml_planner.MLPlanner"
URBAN = "nuplan.planning.training.modeling.models.urban_driver_open_loop_model.UrbanDriverOpenLoopModel"
PDM = "tuplan_garage.planning.simulation.planner.pdm_planner.pdm_open_planner.PDMOpenPlanner"
PDM_MODEL = "tuplan_garage.planning.training.modeling.models.pdm_open_model.PDMOpenModel"
PLANTF = "src.planners.imitation_planner.ImitationPlanner"
# scripts/download_pluto_checkpoint.py, pluto_1M_aux_cil.ckpt
PLUTO_SHA = "ce60d7c854d10b310c4e1705099d799a6ea008baa4288e668626f4a2f22943e1"


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fd:
        for chunk in iter(lambda: fd.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _config_path(directory):
    for rel in ("plan.json", "code/hydra/config.yaml", "launch/config.yaml", "config.yaml"):
        if (directory / rel).is_file():
            return directory / rel
    raise FileNotFoundError(f"No K0 plan.json or Hydra config.yaml in {directory}")


def _source(name, root, code, explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        return _config_path(path) if path.is_dir() else path
    exp = Path(os.environ.get("NUPLAN_EXP_ROOT") or root / "dataset/nuplan/exp")
    # Prefer the known successful random-baseline matrix. Later archives are
    # accepted only if they actually contain that variant's native arm.
    known = exp / "random_baselines_1025_v1/plan.json"
    for path in [known] + sorted(exp.glob("*baseline*/plan.json"), reverse=True):
        if path.is_file() and VARIANTS[name] in _read(path).get("configs", {}):
            return path
    dirs = sorted(exp.glob(HARD[name]), reverse=True)
    if name == "pdm":
        for path in sorted(exp.glob("native_score_queue_*/summary.json"), reverse=True):
            raw = _read(path).get("pdm_open", {}).get("raw_dir")
            if raw:
                dirs.append(Path(raw))
        dirs.extend(sorted(exp.glob("baseline_smoke/pdm_open_*"), reverse=True))
    for directory in dirs:
        if (directory / "code/hydra/config.yaml").is_file():
            return directory / "code/hydra/config.yaml"
    devkit = Path(os.environ.get("NUPLAN_DEVKIT_ROOT") or root / "nuplan-devkit")
    return {
        "plantf": code / "config/planner/planTF.yaml",
        "urban": devkit / "nuplan/planning/script/config/common/model/urban_driver_open_loop_model.yaml",
        "pdm": code / "tuplan_garage/planning/script/config/simulation/planner/pdm_open_planner.yaml",
        "pluto": code / "config/planner/pluto_planner.yaml",
    }[name]


def _settings(name, path):
    if path.suffix == ".json":
        doc = _read(path)
        if "configs" not in doc:
            return doc, doc.get("hashes", {})
        arms = doc["configs"].get(VARIANTS[name], {})
        for key in ("0", "K0", "k0"):
            if key in arms:
                return arms[key], doc.get("hashes", {})
        raise ValueError(f"No {VARIANTS[name]} K0 in {path}")
    from hydra.core.utils import setup_globals
    from omegaconf import OmegaConf

    setup_globals()
    cfg = OmegaConf.load(path)
    # Only resolve the chosen planner, avoiding unrelated Hydra run resolvers.
    if "planner" in cfg:
        return dict(planner=OmegaConf.to_container(cfg.planner, resolve=True),
                    simulation_history_buffer_duration=cfg.get("simulation_history_buffer_duration", 2.0)), {}
    return OmegaConf.to_container(cfg, resolve=True), {}


def _extract(name, cfg):
    """Drop historical wrappers and all their score-related arguments."""
    node = cfg.get("planner", cfg)
    if name == "urban" and node.get("_target_") == URBAN:
        return dict(_target_=ML, _convert_="all", model_config=node)
    if len(node) != 1:
        raise ValueError(f"Require exactly one {name} planner")
    key, native = next(iter(node.items()))
    if key.endswith("_score"):
        if native.get("steps") != 0:
            raise ValueError(f"Require {name} K0 source")
        if key == "urban_driver_score" and name == "urban":
            return dict(_target_=ML, _convert_="all", model_config=native["model_config"],
                        checkpoint_path=native["checkpoint_path"])
        if key == "pluto_score" and name == "pluto":
            return dict(model_config=native["model_config"], checkpoint_path=native["checkpoint_path"])
        if key in ("native_score", "plantf_score"):
            return _extract(name, native["native_planner_config"])
    if name == "pluto" and key == "pluto_planner":
        # Only the model is used. Never instantiate PlutoPlanner or its rule evaluator.
        return dict(model_config=native["planner"], checkpoint_path=native.get("planner_ckpt"))
    wanted = {"urban": "ml_planner", "plantf": "imitation_planner", "pdm": "pdm_open_planner"}
    if wanted.get(name) != key:
        raise ValueError(f"Unexpected {name} planner {key}")
    return native


def _validate(name, cfg):
    if name in ("urban", "pdm"):
        if name == "urban":
            model = cfg["model_config"]
            targets = (ML, URBAN)
            sampling = model["target_params"]["future_trajectory_sampling"]
        else:
            model = cfg["model"]
            targets = (PDM, PDM_MODEL)
            sampling = model["trajectory_sampling"]
        if ((cfg.get("_target_"), model.get("_target_")) != targets
                or sampling.get("num_poses") != 16
                or sampling.get("time_horizon") not in (None, 8)
                or sampling.get("interval_length") not in (None, .5)
                or (sampling.get("time_horizon") is None and sampling.get("interval_length") is None)):
            raise ValueError(f"Require native {name} with 16 poses over 8 seconds")
        return
    if name == "plantf":
        if cfg.get("_target_") != PLANTF or cfg.get("replan_interval", 1) != 1:
            raise ValueError("Require original PlanTF planner, replan_interval=1")
        model = cfg["planner"]
        target = "src.models.planTF.planning_model.PlanningModel"
        builder = "src.feature_builders.nuplan_feature_builder.NuplanFeatureBuilder"
    elif name == "pluto":
        model = cfg["model_config"]
        target = "src.models.pluto.pluto_model.PlanningModel"
        builder = "src.feature_builders.pluto_feature_builder.PlutoFeatureBuilder"
        if model["feature_builder"].get("build_reference_line") is not True:
            raise ValueError("PLUTO w/o refine requires reference line inputs")
    else:
        raise ValueError(name)
    feature = model["feature_builder"]
    if (model.get("_target_") != target or model.get("future_steps") != 80
            or model.get("history_steps") != 21 or feature.get("_target_") != builder
            or feature.get("future_horizon") != 8 or feature.get("history_horizon") != 2
            or feature.get("sample_interval") != .1):
        raise ValueError(f"Require native {name} with 80 poses over 8 seconds and 21 observations")


def _checkpoint(name, code, old, explicit):
    if explicit:
        return Path(explicit).expanduser().resolve()
    if old and old != "???":
        return (code / old).resolve()
    filename = {"plantf": "last.ckpt", "urban": "urbandriver_checkpoint.ckpt",
                "pluto": "pluto_1M_aux_cil.ckpt", "pdm": "pdm_open_checkpoint.ckpt"}[name]
    default = code / "checkpoints" / filename
    if default.is_file():
        return default.resolve()
    matches = sorted(code.rglob("pdm_open*.ckpt" if name == "pdm" else filename))
    if len(matches) > 1:
        raise ValueError(f"Ambiguous {name} weights, specify checkpoint. Found {matches}")
    return (matches[0] if matches else default).resolve()


def prepare(name: str, root: Path, overrides: dict) -> dict:
    root = Path(root).resolve()
    code = Path(overrides.get("code") or root / CHECKOUTS[name]).expanduser().resolve()
    if not code.is_dir():
        raise FileNotFoundError(f"Missing {name} checkout {code}, set code")
    source = _source(name, root, code, overrides.get("source")).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"No {name} K0 archive or official YAML at {source}, set source")
    cfg, hashes = _settings(name, source)
    native = _extract(name, cfg)
    _validate(name, native)
    key = "planner_ckpt" if name == "plantf" else "checkpoint_path"
    old = native.get(key)
    checkpoint = _checkpoint(name, code, old, overrides.get("checkpoint"))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {name} native weights {checkpoint}, set checkpoint")
    sha = _digest(checkpoint)
    known = [hashes.get(old), hashes.get(str(checkpoint)), overrides.get("checkpoint_sha256")]
    if name == "pluto":
        known.append(PLUTO_SHA)
    if source.name == "config.yaml":
        for directory in list(source.parents)[:5]:
            protocol = directory / "protocol.json"
            if protocol.is_file():
                record = _read(protocol)
                known.append(record.get("hashes", {}).get(old))
                if old and record.get("checkpoint") == old:
                    known.append(record.get("checkpoint_sha256"))
    if any(expected and expected != sha for expected in known):
        raise ValueError(f"{name} checkpoint SHA-256 mismatch for {checkpoint}")
    native[key] = str(checkpoint)
    paths = [str(code)]
    if name in ("plantf", "pluto") and (root / "tuplan_garage").is_dir():
        paths.append(str(root / "tuplan_garage"))
    return dict(paths=paths, source=str(source), source_sha256=_digest(source),
                history=max(2.0, float(cfg.get("simulation_history_buffer_duration") or 2.0)),
                native=native, native_poses=16 if name in ("urban", "pdm") else 80,
                checkpoint=str(checkpoint), checkpoint_sha256=sha, variant=VARIANTS[name])


def planner(name: str, out: Path, assets: dict) -> dict:
    if assets["variant"] != VARIANTS[name]:
        raise ValueError(f"Wrong source variant for {name}")
    return dict(_target_="legacy.native_only", _recursive_=False, _convert_="all",
                name=name, config=assets["native"])


@lru_cache(maxsize=1)
def _verify_epoch(path):
    # last.ckpt is also used for incomplete jobs. Check the actual Lightning metadata.
    from urban_driver_score.runtime import load_cpu

    state = load_cpu(path)
    if state.get("epoch") != 24 or state.get("global_step", -1) < 179674:
        raise ValueError(f"Require completed PlanTF epoch 24 at step >=179674: {path}")


def native_only(name, config):
    """Called in initialize after the simulation worker has been assigned a GPU."""
    _validate(name, config)
    if name == "pluto":
        from pluto_score.planner import PlutoWithoutRefinementPlanner

        return PlutoWithoutRefinementPlanner(config["model_config"], config["checkpoint_path"], device="cuda")
    from omegaconf import OmegaConf

    if name == "plantf":
        from hydra.utils import instantiate

        _verify_epoch(config["planner_ckpt"])
        return instantiate(OmegaConf.create(config))
    from nuplan.planning.script.builders.planner_builder import build_planners

    key = "ml_planner" if name == "urban" else "pdm_open_planner"
    return build_planners(OmegaConf.create({key: config}), None)[0]


def rebuild(name, native_planner, poses, current_input):
    """Keep the planner-specific t0 convention of the original 80-knot forecasts."""
    if name == "pluto":
        from pluto_score.planner import trajectory_from_local_poses

        return trajectory_from_local_poses(poses, current_input)
    if name != "plantf":
        raise ValueError(f"Unexpected 80-knot planner {name}")
    import numpy as np
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from src.planners.planner_utils import global_trajectory_to_states

    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (80, 3) or not np.isfinite(poses).all():
        raise ValueError("Require finite PlanTF local poses (80,3)")
    history = current_input.history.ego_states
    ego = history[-1]
    states = global_trajectory_to_states(
        global_trajectory=native_planner._get_global_trajectory(poses, ego),
        ego_history=history, future_horizon=8., step_interval=.1, include_ego_state=True)
    if len(states) != 81 or states[0] is not ego:
        raise ValueError("PlanTF must preserve the observed ego state followed by 80 predictions")
    return InterpolatedTrajectory(states)
