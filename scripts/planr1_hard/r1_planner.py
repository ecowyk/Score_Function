"""Run Plan-R1 pretraining only. K0 forwards the native object, K20 refines ego only."""
from __future__ import annotations

import random
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from r1_assets import SHA256, sha
from r1_metrics import PLANNERS
from r1_native.planner import PlanR1Planner
from r1_native.policy import PlanR1
from r1_native.token_builder import TokenBuilder
from r1_protocol import SEED, METHOD, TOKEN_SHA, check_grid, write, require
from score_function.model.refinement import refine_ego
from score_function.utils.normalizer import normalize_ego_future, denormalize_ego_future
from urban_driver_score.geometry import sample_native, physical_to_poses
from urban_driver_score.runtime import load_conditions, load_cpu, load_score

TOKEN = Path(__file__).resolve().parent / "r1_native/tokens_1024.pt"


def load_native(assets, device):
    # Lightning stores the training and prediction heads together. Only the
    # prediction modules participate in the published pre-training ablation.
    require(sha(TOKEN) == TOKEN_SHA, "Unexpected motion-token vocabulary")
    require(sha(Path(assets["checkpoint"])) == assets["ckpt_sha"] == SHA256, "Plan-R1 checkpoint changed")
    saved = load_cpu(assets["checkpoint"])
    hp = saved.get("hyper_parameters", {})
    for key, expected in dict(mode="pred", interval=5, num_tokens=1024, num_historical_steps=20,
                              num_future_steps=80, num_hops=4, num_heads=8, agent_radius=60,
                              polygon_radius=30, pred_top_k=1).items():
        require(hp.get(key, expected) == expected, f"Unexpected Plan-R1 {key}: {hp.get(key)}")
    model = PlanR1(str(TOKEN))
    weights = {k: v for k, v in saved["state_dict"].items() if k.startswith("pred_")}
    model.load_state_dict(weights, strict=True)
    model.to(device).eval().requires_grad_(False)
    builder = TokenBuilder(str(TOKEN), interval=5, num_historical_steps=20, mode="pred")
    return PlanR1Planner(model, builder)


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
    import json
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


@torch.no_grad()
def check_models(assets):
    native = load_native(assets, "cpu")
    print("Plan-R1 IL | pred_top_k=1 |", sum(p.numel() for p in native.model.parameters()), "prediction parameters")
    branch, args, _, _, _ = load_wsd(assets, "cpu")
    scene, route = torch.zeros(1, 107, 192), torch.zeros(1, 192)
    for moving in (False, True):
        test = torch.zeros(1, 80, 4)
        test[..., 2] = 1
        if moving:
            test[0, :, 0] = torch.arange(1, 81)*0.3
        out, trace = refine(test, branch, args.state_normalizer, scene, route)
        require(bool(trace["speed_gated"]) != moving and (moving or test is out), "Speed gate mismatch")
    print("WSD E150 | 80 poses | checked stationary bypass and 20 moving steps")


def capture(trajectory, ego, size):
    states = trajectory.get_sampled_trajectory()
    times = [int(s.time_point.time_us) for s in states]
    check_grid(times, int(ego.time_point.time_us), size)
    poses = np.asarray([s.rear_axle.serialize() for s in states], dtype=np.float64)
    require(poses.shape == (size+1, 3) and np.isfinite(poses).all(), "Bad rear-axle SE2 poses")
    return {"times": times, "poses": poses.tolist()}


class PlanR1Hard(AbstractPlanner):
    requires_scenario = True

    def __init__(self, scenario, assets, steps, audit_dir):
        require(steps in (0, 20), "Only K0/K20")
        self.steps = steps
        self.assets = dict(assets)
        self.token = scenario.scenario_name
        self.audit = Path(audit_dir) / f"{self.token}.json"
        self.frames = self.skipped = 0

    def name(self):
        return PLANNERS[int(bool(self.steps))]

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        # No GPU work while the driver constructs all 272 runners.
        require(torch.cuda.is_available(), "GPU missing on simulation worker")
        self.init = initialization
        self.native = load_native(self.assets, "cuda")
        self.native.initialize(initialization)
        if self.steps:
            with score_rng():
                self.branch, self.args, self.encoder, self.route, self.processor = load_wsd(self.assets, "cuda")
        self.frames = self.skipped = 0
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

    def apply_mdi(self, native, history, lights):
        physical = torch.as_tensor(sample_native(native, history.ego_states[-1]), device="cuda").unsqueeze(0)
        obs = self.processor.observation_adapter(history, list(lights), self.init.map_api,
                                                 list(self.init.route_roadblock_ids), "cuda")
        obs = self.args.observation_normalizer(obs)
        scene = self.encoder(obs)["encoding"]
        route = self.route(obs["route_lanes"])
        require(tuple(scene.shape) == (1, 107, 192) and tuple(route.shape) == (1, 192), "Bad DP context")
        out, trace = refine(physical, self.branch, self.args.state_normalizer, scene, route)
        if trace["speed_gated"]:
            return native, trace
        poses = physical_to_poses(out[0].cpu().numpy())
        return InterpolatedTrajectory(transform_predictions_to_states(
            poses, history.ego_states, 8.0, 0.1)), trace

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input):
        lights = list(current_input.traffic_light_data or [])
        history = current_input.history
        require(len(history.ego_states) >= 21 and len(history.observation_buffer) >= 21,
                "Plan-R1 requires 2 s of history and the current frame")
        request = SimpleNamespace(history=history, traffic_light_data=list(lights),
                                  iteration=current_input.iteration)
        native = self.native.compute_planner_trajectory(request)
        final, gated, speed = native, False, None
        if self.steps:
            with score_rng():
                final, trace = self.apply_mdi(native, history, lights)
            gated = bool(trace["speed_gated"])
            speed = float(trace["initial_planned_speed_mps"][0])
            self.skipped += int(gated)
        if self.frames == 0:
            ego = history.ego_states[-1]
            self.first = dict(token=self.token, k=self.steps, seed=SEED, gated=gated, speed=speed,
                              executed=0 if gated else self.steps, checkpoint=self.assets["ckpt_sha"],
                              native=capture(native, ego, 16), output_size=16 if final is native else 80)
            if final is not native:
                capture(final, ego, 80)
            write(self.audit, self.first)
        self.frames += 1
        return final

    def generate_planner_report(self, clear_stats=True):
        report = super().generate_planner_report(clear_stats)
        if self.frames:
            write(self.audit, dict(self.first, frames=self.frames, skipped=self.skipped))
        return report
