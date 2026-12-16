"""Adapted from einsteinguang/flow_drive_planner 06f941e for post_mode=0 only."""
import hashlib
import json
from pathlib import Path
from typing import Deque, Dict, List, Type

import numpy as np
import torch
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.utils.interpolatable_state import InterpolatableState
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.observation.observation_type import Observation, DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput

from fd_checkpoint import BLOB
from flow_drive.model.flow_drive_planner import FlowDrivePlanner
from flow_drive.data_process.data_processor import DataProcessor
from flow_drive.utils.train_utils import load_params, set_seed


def outputs_to_trajectory(
    outputs: torch.Tensor,
    ego_state_history: Deque[EgoState],
    future_horizon: float,
    step_interval: float,
) -> List[InterpolatableState]:
    predictions = outputs[0].detach().cpu().numpy().astype(np.float64)  # [T, 3]
    # transform relative poses to absolute poses
    states = transform_predictions_to_states(
        predictions, ego_state_history, future_horizon, step_interval
    )
    return states


class FlowDriveRaw(AbstractPlanner):
    # Only use the scenario identifier for the first-frame audit.
    requires_scenario = True

    def __init__(self, scenario, checkpoint, audit_dir, post_mode=0):
        if post_mode != 0:
            raise ValueError("Only unstarred FlowDrive is supported")
        self._token = scenario.scenario_name
        self._audit_dir = Path(audit_dir)
        self._master_seed = 520
        self._device = "cuda"
        self._ckpt_path = checkpoint
        self._step_interval = 0.1

    def name(self) -> str:
        return "flow_drive"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._iteration = 0
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids
        self._planner = FlowDrivePlanner(load_params(), self._device, self._ckpt_path)
        self._data_processor = DataProcessor(self._planner.params.data_processing)
        self._future_horizon = self._planner.params.data_processing.future_time_horizon

    def planner_input_to_model_inputs(
        self, planner_input: PlannerInput
    ) -> Dict[str, torch.Tensor]:
        history = planner_input.history
        traffic_light_data = list(planner_input.traffic_light_data)
        model_inputs = self._data_processor.observation_adapter(
            history,
            traffic_light_data,
            self._map_api,
            self._route_roadblock_ids,
            self._device,
        )
        return model_inputs

    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        set_seed(self._master_seed + self._iteration)
        inputs = self.planner_input_to_model_inputs(current_input)
        outputs = self._planner(inputs)
        if tuple(outputs.shape) != (1, 40, 3):
            raise ValueError(f"Expected one 4 s FlowDrive trajectory, got {outputs.shape}")
        states = outputs_to_trajectory(
            outputs, current_input.history.ego_states, self._future_horizon, self._step_interval
        )
        trajectory = InterpolatedTrajectory(trajectory=states)
        if self._iteration == 0:
            ts = [state.time_point.time_us for state in states]
            if (len(ts) != 41 or max(abs(t - ts[0] - i * 100000) for i, t in enumerate(ts)) > 2
                    or not torch.isfinite(outputs).all()):
                raise ValueError(f"{self._token}: bad 4s trajectory or timestamps")
            digest = hashlib.sha256(outputs.detach().cpu().numpy().tobytes()).hexdigest()
            row = dict(token=self._token, checkpoint_blob=BLOB, seed=self._master_seed,
                       steps=len(self._planner.noise_scheduler.timesteps), post_mode=0,
                       poses=outputs.shape[1], states=len(ts), xy_yaw_sha256=digest)
            (self._audit_dir / f"{self._token}.json").write_text(json.dumps(row) + "\n")
        self._iteration += 1
        return trajectory
