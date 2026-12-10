"""Replay the Flow score adapter on a recorded native K0 proposal."""

from pathlib import Path
import hashlib

import numpy as np
import torch

from score_function.model.refinement import (
    compute_planned_segment_speeds_mps,
    compute_planned_speed_mps,
    refine_ego,
)
from score_function.utils.normalizer import denormalize_ego_future, normalize_ego_future
from urban_driver_score.geometry import sample_native
from urban_driver_score.runtime import load_conditions, load_score


PREFIXES = (0, 5, 10, 15, 20)


def _check_native(native, ego):
    states = native.get_sampled_trajectory()
    if len(states) != 81 or states[0].time_us != ego.time_us:
        raise ValueError("Expected the Flow native 81-state trajectory anchored at this frame")
    timestamps = np.array([s.time_us for s in states], dtype=np.int64)
    offsets = timestamps - int(ego.time_us)
    if np.max(np.abs(offsets - np.arange(81) * 100_000)) > 1:
        raise ValueError("Native timestamps disagree with the Flow 80 x 0.1s horizon")
    anchor = np.asarray(ego.rear_axle.serialize(), dtype=np.float64)
    observed = np.asarray(states[0].rear_axle.serialize(), dtype=np.float64)
    dx, dy, dh = observed - anchor
    if (not np.isfinite([dx, dy, dh]).all() or np.hypot(dx, dy) > 1e-5
            or abs(np.arctan2(np.sin(dh), np.cos(dh))) > 1e-6):
        raise ValueError("Native rear-axle pose differs from the recorded history anchor")


class PrefixModel:
    def __init__(self, score_config, score_checkpoint, device="cpu", expected_epoch=1058):
        self.device = str(device)
        cfg, state, self.score, self.args = load_score(
            str(score_config), str(score_checkpoint), self.device)
        if (state.get("epoch") != expected_epoch or state.get("weight_kind") != "ema"
                or float(state["sigma_score"]) != 0.1 or cfg["training"]["batch_size"] != 4096
                or state["config"]["training"]["batch_size"] != 4096):
            raise ValueError("Require B4096, sigma=0.1, EMA, and the specified checkpoint epoch")
        self.metadata = dict(
            epoch=int(state["epoch"]), weight_kind=state["weight_kind"],
            sigma_score=float(state["sigma_score"]), gamma=0.1, batch_size=4096,
            score_config=str(Path(score_config).resolve()),
            score_checkpoint=str(Path(score_checkpoint).resolve()), device=self.device,
        )
        self.encoder, self.route_encoder = load_conditions(cfg, self.args, self.device)
        from diffusion_planner.data_process.data_processor import DataProcessor
        self.processor = DataProcessor(self.args)

    @torch.no_grad()
    def run(self, planner_input, initialization, native):
        """Return ungated prefixes in physical local xy/cos/sin and the deployed all gate."""
        ego = planner_input.history.ego_states[-1]
        _check_native(native, ego)
        # This is the same sampling and encoder path as FlowScorePlanner.refine_native.
        proposal = sample_native(native, ego)
        physical = torch.as_tensor(proposal, device=self.device).unsqueeze(0)
        normalizer = self.args.state_normalizer
        initial = normalize_ego_future(physical, normalizer)
        raw = self.processor.observation_adapter(
            planner_input.history, list(planner_input.traffic_light_data or []),
            initialization.map_api, list(initialization.route_roadblock_ids), self.device)
        inputs = self.args.observation_normalizer(raw)
        scene = self.encoder(inputs)["encoding"]
        route = self.route_encoder(inputs["route_lanes"])
        if tuple(scene.shape) != (1, 107, 192) or tuple(route.shape) != (1, 192):
            raise ValueError(f"Unexpected frozen condition shapes {scene.shape}, {route.shape}")
        near = compute_planned_speed_mps(initial, normalizer, speed_horizon_steps=10)
        _, next_speed = compute_planned_segment_speeds_mps(initial, normalizer, speed_horizon_steps=10)
        gated = bool((~(near >= 1.5)).item())

        final, trace = refine_ego(
            self.score, initial, scene, route, normalizer, sigma=0.1, gamma=0.1,
            steps=20, heading_projection=True, record_trace=True, min_speed_mps=0.0,
            near_horizon_ramp_steps=0, min_progress_ratio=0.0,
        )
        history = trace["trajectories"]
        if trace["completed_steps"] != 20 or len(history) != 21:
            raise ValueError("Missing steps in the ungated K20 trace")
        # The online bypass uses the native physical poses without a normalization round trip.
        prefixes = {0: proposal}
        for k in PREFIXES[1:]:
            z = torch.as_tensor(history[k], dtype=initial.dtype, device=self.device)
            if k == 20 and not torch.equal(z, final):
                raise ValueError("Final recorded trace differs from the K20 result")
            prefixes[k] = denormalize_ego_future(z, normalizer)[0].cpu().numpy()
        info = dict(timestamp_us=int(ego.time_us), v_near_mps=float(near.item()),
                    v_next_mps=float(next_speed.item()), speed_gated_all=gated,
                    proposal_sha256=hashlib.sha256(proposal.tobytes()).hexdigest())
        return prefixes, info
