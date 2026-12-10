"""Keep native UrbanDriver inference; refine only its finished ego trajectory."""

import json
import logging
import math
from pathlib import Path
from uuid import uuid4

import torch
from omegaconf import OmegaConf

from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from score_function.model.refinement import refine_ego
from score_function.utils.normalizer import denormalize_ego_future, normalize_ego_future
from score_function.utils.progress_projection import validate_min_progress_ratio
from score_function.utils.speed_gate import validate_speed_gate, validate_speed_gate_mode
from score_function.utils.temporal_weights import validate_temporal_ramp
from urban_driver_score.geometry import physical_to_poses, sample_native

LOG = logging.getLogger(__name__)


class UrbanDriverScorePlanner(AbstractPlanner):
    native_pose_count = 16

    def __init__(self, model_config, checkpoint_path, score_config, score_checkpoint,
                 steps=20, gamma=.1, sigma=.1, heading_projection=True,
                 audit_dir=None, device="cuda",
                 near_horizon_ramp_steps=0, near_horizon_ramp_mode="linear",
                 min_progress_ratio=0.0,
                 min_speed_mps=0.0, speed_horizon_steps=10, speed_gate_mode="all"):
        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or steps < 0
            or isinstance(gamma, bool)
            or not isinstance(gamma, (int, float))
            or not math.isfinite(gamma)
            or gamma <= 0.0
            or isinstance(sigma, bool)
            or not isinstance(sigma, (int, float))
            or not math.isfinite(sigma)
            or sigma <= 0.0
            or heading_projection is not True
        ):
            raise ValueError(
                "This adapter requires integer steps>=0, finite positive gamma/sigma, and heading_projection=True"
            )
        ramp_steps, ramp_mode = validate_temporal_ramp(
            near_horizon_ramp_steps, near_horizon_ramp_mode, future_len=80
        )
        progress_ratio = validate_min_progress_ratio(min_progress_ratio)
        min_speed, speed_horizon, _ = validate_speed_gate(
            min_speed_mps, speed_horizon_steps, future_len=80
        )
        gate_mode = validate_speed_gate_mode(
            speed_gate_mode, speed_horizon_steps=speed_horizon, future_len=80
        )
        self.model_config = model_config
        self.checkpoint_path = checkpoint_path
        self.score_config, self.score_checkpoint = score_config, score_checkpoint
        self.steps, self.gamma, self.sigma = steps, gamma, sigma
        self.near_horizon_ramp_steps = ramp_steps
        self.near_horizon_ramp_mode = ramp_mode
        self.min_progress_ratio = progress_ratio
        self.min_speed_mps = min_speed
        self.speed_horizon_steps = speed_horizon
        self.speed_gate_mode = gate_mode
        self.audit_dir, self.device = audit_dir, device
        self._native = None

    def name(self):
        return "UrbanDriver_S10G_K20" if self.steps else "UrbanDriver_K0_passthrough"

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        from nuplan.planning.script.builders.planner_builder import build_planners

        # Construct/load only after Ray assigns the worker a GPU. The driver's
        # 272 planner objects contain configuration only, not 272 GPU models.
        native_cfg = OmegaConf.create({"ml_planner": {
            "_target_": "nuplan.planning.simulation.planner.ml_planner.ml_planner.MLPlanner",
            "_convert_": "all", "model_config": self.model_config,
            "checkpoint_path": self.checkpoint_path,
        }})
        self._native = build_planners(native_cfg, None)[0]
        self._native.initialize(initialization)
        if self._native._num_output_dim != 16 or self._native._future_horizon != 8.0:
            raise ValueError("Require the native UrbanDriver 16-pose / 8-second model")
        self._initialization = initialization
        self._audited = False
        if not self.steps:
            return
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this refinement run")
        from diffusion_planner.data_process.data_processor import DataProcessor
        from urban_driver_score.runtime import load_conditions, load_score

        cfg, state, self._score, self._args = load_score(
            self.score_config, self.score_checkpoint, self.device)
        if abs(float(state["sigma_score"]) - float(self.sigma)) > 1e-12:
            raise ValueError(
                f"Configured sigma={self.sigma} does not match checkpoint sigma_score={state['sigma_score']}"
            )
        self._encoder, self._route_encoder = load_conditions(cfg, self._args, self.device)
        self._processor = DataProcessor(self._args)
        self._checkpoint_metadata = {k: state[k] for k in ("epoch", "weight_kind", "sigma_score")}
        LOG.info(
            "UrbanDriver score ready: K=%s gamma=%s sigma=%s; native16 -> score80; no DP sampling",
            self.steps, self.gamma, self.sigma,
        )

    def refine_native(self, native, current_input):
        # Return the *same object* before any interpolation, normalization,
        # condition encoding, score evaluation or trajectory reconstruction.
        if not self.steps:
            return native
        ego = current_input.history.ego_states[-1]
        physical = torch.as_tensor(sample_native(native, ego), device=self.device).unsqueeze(0)
        initial = normalize_ego_future(physical, self._args.state_normalizer)
        init = self._initialization
        raw = self._processor.observation_adapter(
            current_input.history, list(current_input.traffic_light_data or []),
            init.map_api, list(init.route_roadblock_ids), self.device)
        inputs = self._args.observation_normalizer(raw)
        scene = self._encoder(inputs)["encoding"]
        route = self._route_encoder(inputs["route_lanes"])
        if tuple(scene.shape) != (1, 107, 192) or tuple(route.shape) != (1, 192):
            raise ValueError("Unexpected frozen score conditioning shape")
        result, trace = refine_ego(
            self._score, initial, scene, route, self._args.state_normalizer,
            self.sigma, self.gamma, self.steps, heading_projection=True,
            record_trace=not self._audited,
            near_horizon_ramp_steps=self.near_horizon_ramp_steps,
            near_horizon_ramp_mode=self.near_horizon_ramp_mode,
            min_progress_ratio=self.min_progress_ratio,
            min_speed_mps=self.min_speed_mps,
            speed_horizon_steps=self.speed_horizon_steps,
            speed_gate_mode=self.speed_gate_mode)
        speed_gated = bool(trace.get("speed_gated", False))
        if speed_gated:
            if trace["completed_steps"] != 0:
                raise RuntimeError("Speed-gated refinement must execute 0 steps")
            revised = physical
            trajectory = native
        else:
            if trace["completed_steps"] != self.steps:
                raise RuntimeError(f"Refinement did not execute all {self.steps} steps")
            revised = denormalize_ego_future(result, self._args.state_normalizer)
            poses = physical_to_poses(revised[0].detach().cpu().numpy())
            trajectory = self._trajectory_from_poses(poses, current_input)
        if not self._audited and self.audit_dir:
            directory = Path(self.audit_dir)
            directory.mkdir(parents=True, exist_ok=True)
            # One small audit per scenario, rather than tracing every frame.
            audit = dict(self._checkpoint_metadata, K=self.steps, gamma=self.gamma,
                         near_horizon_ramp_steps=self.near_horizon_ramp_steps,
                         near_horizon_ramp_mode=self.near_horizon_ramp_mode,
                         min_progress_ratio=self.min_progress_ratio,
                         progress_projection_applied_steps=trace.get("progress_projection_applied_steps", 0),
                         min_speed_mps=self.min_speed_mps,
                         speed_horizon_steps=self.speed_horizon_steps,
                         speed_gate_mode=self.speed_gate_mode,
                         initial_planned_speed_mps=trace.get("initial_planned_speed_mps"),
                         initial_next_speed_mps=trace.get("initial_next_speed_mps"),
                         speed_gated=speed_gated,
                         timestamp_us=ego.time_point.time_us,
                         native_pose_count=self.native_pose_count, score_pose_count=80,
                         completed_steps=trace["completed_steps"],
                         finite=bool(torch.isfinite(revised).all()),
                         mean_xy_change_m=0.0 if speed_gated else float(torch.linalg.vector_norm(
                             revised[..., :2] - physical[..., :2], dim=-1).mean()),
                         max_heading_unit_error=0.0 if speed_gated else float((torch.linalg.vector_norm(
                             revised[..., 2:], dim=-1) - 1).abs().max()))
            (directory / (uuid4().hex + ".json")).write_text(json.dumps(audit, indent=2) + "\n")
            LOG.info("First-frame refinement audit: %s", audit)
        self._audited = True
        return trajectory

    def _trajectory_from_poses(self, poses, current_input):
        states = transform_predictions_to_states(poses, current_input.history.ego_states, 8., .1)
        return InterpolatedTrajectory(states)

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input):
        native = self._native.compute_planner_trajectory(current_input)
        return self.refine_native(native, current_input)
