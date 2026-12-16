"""Worker-local trajectory adapter for the five native planners."""
from __future__ import annotations

import random
from contextlib import contextmanager
from pathlib import Path
import json
from dataclasses import replace
from hydra.utils import instantiate
from omegaconf import OmegaConf

import numpy as np
import torch
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from r1_assets import sha
from transfer import names, SHAPES
from r1_protocol import SEED, METHOD, check_grid, write, require
from score_function.model.refinement import refine_ego
from score_function.utils.normalizer import normalize_ego_future, denormalize_ego_future
from urban_driver_score.geometry import sample_native, physical_to_poses, relative_features
from urban_driver_score.runtime import load_conditions, load_score

@contextmanager
def score_rng():
    py, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


def load_wsd(assets, device):
    from diffusion_planner.data_process.data_processor import DataProcessor
    config, weights = Path(assets["config"]), Path(assets["weights"])
    require([sha(config), sha(weights)] == assets["score_sha"], "Score checkpoint/config changed")
    cfg, state, branch, args = load_score(str(config), str(weights), device)
    tr = cfg["training"]
    require(state["config"] == json.loads(config.read_text())
            and state["criterion"] == "final_epoch_ema_export"
            and (state["epoch"], state["step"], state["sigma_score"]) == (150, 34650, 0.1)
            and cfg["model"].get("num_blocks", 1) == 1
            and tr["batch_size"] == 4096 and tr["lr_schedule"] == "cosine_decay"
            and str(tr.get("init_from_checkpoint", "")).endswith("/S10-G-b4096/score/last.pt")
            and branch.future_len == 80 and tuple(branch.temporal_pos.shape) == (1, 80, 192),
            "Expected S10-G-B4096-WSD E150 final EMA, full 80-step table")
    encoder, route = load_conditions(cfg, args, device)
    return branch, args, encoder, route, DataProcessor(args)


def refine(physical, branch, normalizer, scene, route):
    initial = normalize_ego_future(physical, normalizer)
    x, trace = refine_ego(branch, initial, scene, route, normalizer,
                          record_trace=False, **METHOD)
    gated = bool(trace["speed_gated"])
    require(trace["completed_steps"] == (0 if gated else 20), "Unexpected MDI step count")
    if gated:
        return physical, trace
    result = denormalize_ego_future(x, normalizer)
    require(result.shape == (1, 80, 4) and torch.isfinite(result).all().item(), "Invalid Score result")
    return result, trace


def capture(trajectory, ego, size):
    states = trajectory.get_sampled_trajectory()
    times = [int(s.time_point.time_us) for s in states]
    check_grid(times, int(ego.time_point.time_us), size)
    poses = np.asarray([s.rear_axle.serialize() for s in states], dtype=np.float64)
    require(poses.shape == (size+1, 3) and np.isfinite(poses).all(), "Bad rear-axle SE2 poses")
    return {"times": times, "poses": poses.tolist()}


def features(native, ego, size):
    if size == 16:
        return sample_native(native, ego)
    return relative_features(capture(native, ego, size)["poses"][1:], ego.rear_axle.serialize())


def seed_native():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class TransferPlanner(AbstractPlanner):
    requires_scenario = True

    def __init__(self, scenario, family, native_json, checkpoint_sha, steps, audit_dir, score):
        require(family in SHAPES and steps in (0, 20), "Unsupported native planner or K")
        self.token = scenario.scenario_name
        self.family, self.steps = family, steps
        self.native_json, self.ckpt, self.score = native_json, checkpoint_sha, dict(score)
        self.audit = Path(audit_dir) / f"{self.token}.json"
        self.frames = self.skipped = self.updates = 0

    def name(self):
        return names(self.family)[int(bool(self.steps))]

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        require(torch.cuda.is_available(), "No GPU on simulation worker")
        self.roadblocks = tuple(initialization.route_roadblock_ids)
        self.map_api = initialization.map_api
        seed_native()
        self.native = instantiate(OmegaConf.create(json.loads(self.native_json)))
        self.native.initialize(initialization)
        if self.steps:
            with score_rng():
                self.branch, self.args, self.encoder, self.route, self.processor = load_wsd(self.score, "cuda")
        self.frames = self.skipped = self.updates = 0
        seed_native()

    def apply_mdi(self, native, request, lights):
        history = request.history
        initial = features(native, history.ego_states[-1], SHAPES[self.family])
        physical = torch.as_tensor(initial, device="cuda").unsqueeze(0)
        obs = self.processor.observation_adapter(history, list(lights), self.map_api, list(self.roadblocks), "cuda")
        obs = self.args.observation_normalizer(obs)
        scene = self.encoder(obs)["encoding"]
        route = self.route(obs["route_lanes"])
        require(tuple(scene.shape) == (1, 107, 192) and tuple(route.shape) == (1, 192), "Bad DP context")
        out, trace = refine(physical, self.branch, self.args.state_normalizer, scene, route)
        if trace["speed_gated"]:
            return native, trace
        poses = physical_to_poses(out[0].cpu().numpy())
        if self.family in ("plantf", "pluto"):
            from legacy import rebuild
            return rebuild(self.family, self.native, poses, request), trace
        return InterpolatedTrajectory(transform_predictions_to_states(
            poses, history.ego_states, 8.0, 0.1)), trace

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input):
        lights = list(current_input.traffic_light_data or [])
        request = replace(current_input, traffic_light_data=list(lights))
        native = self.native.compute_planner_trajectory(request)
        final, gated, speed = native, False, None
        if self.steps:
            with score_rng():
                final, trace = self.apply_mdi(native, request, lights)
            gated = bool(trace["speed_gated"])
            speed = float(trace["initial_planned_speed_mps"][0])
            require(gated == (speed < METHOD["min_speed_mps"]) and (final is native) == gated,
                    "Incorrect gate or native forwarding")
            self.skipped += int(gated)
            self.updates += int(trace["completed_steps"])
        if not self.frames:
            ego = current_input.history.ego_states[-1]
            size = SHAPES[self.family]
            self.first = dict(token=self.token, family=self.family, k=self.steps, seed=SEED, gated=gated,
                              method=METHOD, speed=speed, executed=0 if gated else self.steps,
                              checkpoint=self.ckpt, score_sha=self.score["score_sha"], unchanged=final is native,
                              native=capture(native, ego, size), output_size=size if final is native else 80)
            if final is not native:
                capture(final, ego, 80)
            write(self.audit, self.first)
        self.frames += 1
        return final

    def generate_planner_report(self, clear_stats=True):
        report = super().generate_planner_report(clear_stats)
        if self.frames:
            write(self.audit, dict(self.first, frames=self.frames, skipped=self.skipped, updates=self.updates))
        return report
