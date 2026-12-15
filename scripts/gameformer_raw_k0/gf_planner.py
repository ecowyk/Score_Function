"""GameFormer-Planner ego head to nuPlan. No reference projection or refinement."""
import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from gf_checkpoint import BLOB, verified_bytes
from vendor.GameFormer.predictor import GameFormer
from vendor.Planner.observation import observation_adapter


def load_model(checkpoint_path, device="cpu"):
    # Always load exactly the published state dict, including on GPU workers.
    stream = io.BytesIO(verified_bytes(checkpoint_path))
    state = torch.load(stream, map_location="cpu", weights_only=True)
    model = GameFormer(encoder_layers=3, decoder_levels=2, modalities=6, neighbors=10)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


class GameFormerRawPlanner(AbstractPlanner):
    def __init__(self, checkpoint_path, device, audit_dir):
        self._checkpoint = checkpoint_path
        self._device = device
        self._audit_dir = Path(audit_dir)

    def name(self):
        return "GameFormerRawPlanner"

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        self._map_api = initialization.map_api
        self._route = list(initialization.route_roadblock_ids)
        # Initialize only after the simulation worker receives a device.
        self._model = load_model(self._checkpoint, self._device)
        self._audited = False

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input):
        history = current_input.history
        lights = list(current_input.traffic_light_data or [])
        # Some versions of nuPlan extend the buffer again when a Ray worker
        # deserializes Simulation. The official adapter drops the first frame.
        window = history
        if len(history.ego_state_buffer) > 22:
            window = SimulationHistoryBuffer.initialize_from_list(
                22, history.ego_states, history.observations, history.sample_interval)
        features = observation_adapter(window, lights, self._map_api, self._route, self._device)
        # The second output already includes the neural planner's dynamics layer.
        # The other output is the multi-agent prediction, not an ego selector.
        _, ego_plan = self._model(features)
        poses = ego_plan[0].cpu().numpy()
        if poses.shape != (80, 3) or not np.isfinite(poses).all():
            raise ValueError(f"Invalid GameFormer ego plan, shape={poses.shape}")
        states = transform_predictions_to_states(poses, history.ego_states, 8.0, 0.1)
        if not self._audited:
            start = history.ego_states[-1].time_point.time_us
            times = [s.time_point.time_us for s in states]
            # nuPlan converts absolute float seconds to integer microseconds.
            if len(times) != 81 or any(abs(t - start - i * 100000) > 1 for i, t in enumerate(times)):
                raise ValueError("Unexpected nuPlan time grid for 80 future poses")
            frames = int(features["ego_agent_past"].shape[1])
            if frames != 21:
                raise ValueError(f"Expected 21 GameFormer history frames after preprocessing, got {frames}")
            record = dict(planner_name=self.name(), checkpoint_blob=BLOB, rule_refinement=False,
                          timestamp_us=int(start), history_frames=frames, native_pose_count=len(poses),
                          raw_history_frames=len(history.ego_state_buffer),
                          state_count=len(states), finite=True,
                          trajectory_sha256=hashlib.sha256(poses.tobytes()).hexdigest())
            self._audit_dir.mkdir(parents=True, exist_ok=True)
            (self._audit_dir / (uuid4().hex + ".json")).write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8")
            self._audited = True
        return InterpolatedTrajectory(states)
