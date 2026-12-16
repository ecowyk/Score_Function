"""Frozen S10-G-B4096-WSD on FlowDrive's native 4 s grid. No DP trajectory sampling."""
from __future__ import annotations

import hashlib
import json
import random
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from fd_checkpoint import BLOB
from fd_conv_check import set_fast, verify
from fd_horizon import check_horizon
from fd_planner import FlowDriveRaw, outputs_to_trajectory
from flow_drive.utils.train_utils import set_seed
from score_function.model.refinement import compute_planned_speed_mps, refine_ego
from score_function.utils.normalizer import normalize_ego_future, denormalize_ego_future
from score_function.utils.train_utils import file_hash
from urban_driver_score.runtime import load_score, load_conditions


@contextmanager
def preserve_rng():
    # Keep the upstream random stream even if a data adapter uses randomness.
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    py, np_state = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda)


def load_frozen(config, weights, hashes, device, native_4s=False):
    if [file_hash(config), file_hash(weights)] != list(hashes):
        raise ValueError("Score artifacts changed after preflight")
    cfg, state, branch, args = load_score(config, weights, device)
    tr = cfg["training"]
    if not (state["config"] == json.loads(Path(config).read_text())
            and state.get("criterion") == "final_epoch_ema_export"
            and (state["epoch"], state["step"], state["sigma_score"]) == (150, 34650, 0.1)
            and cfg["model"].get("num_blocks", 1) == 1
            and tr["batch_size"] == 4096 and tr["lr_schedule"] == "cosine_decay"
            and str(tr.get("init_from_checkpoint", "")).endswith("/S10-G-b4096/score/last.pt")):
        raise ValueError("Expected single-block S10-G-B4096-WSD E150 final EMA")
    # load_score strictly loaded every parameter at the training horizon.
    check_horizon(cfg, state, branch, native_4s)
    if not native_4s:
        branch.temporal_pos = torch.nn.Parameter(
            branch.temporal_pos.detach()[:, :40, :].clone(), requires_grad=False)
        branch.future_len = 40
        branch.feature_receptive_field = branch.temporal_receptive_field = 40
    set_fast(branch, True)
    encoder, route = load_conditions(cfg, args, device)
    return branch, args, encoder, route


@torch.no_grad()
def refine(outputs, branch, normalizer, scene, route, *, min_speed_mps=1.5, audit_speed=False):
    if tuple(outputs.shape) != (1, 40, 3) or not torch.isfinite(outputs).all():
        raise ValueError("Expected a finite FlowDrive proposal [1,40,3]")
    yaw = outputs[..., 2:3]
    physical = torch.cat((outputs[..., :2], yaw.cos(), yaw.sin()), dim=-1)
    initial = normalize_ego_future(physical, normalizer)
    x, trace = refine_ego(
        branch, initial, scene, route, normalizer, sigma=0.1, gamma=0.1, steps=20,
        heading_projection=True, record_trace=False, min_progress_ratio=0.0,
        near_horizon_ramp_steps=0, min_speed_mps=min_speed_mps, speed_horizon_steps=10,
        speed_gate_mode="all")
    # With the gate off refine_ego skips computing speed. Record it only for the first-frame audit.
    if audit_speed and trace["initial_planned_speed_mps"] is None:
        trace["initial_planned_speed_mps"] = compute_planned_speed_mps(initial, normalizer, 10).tolist()
    gated = trace["speed_gated"]
    if (min_speed_mps == 0 and gated) or trace["completed_steps"] != (0 if gated else 20):
        raise RuntimeError("Unexpected number of MDI steps")
    if gated:
        return outputs, trace  # Exact native tensor, including the original yaw.
    updated = denormalize_ego_future(x, normalizer)
    poses = torch.cat((updated[..., :2], torch.atan2(updated[..., 3:4], updated[..., 2:3])), -1)
    if not torch.isfinite(poses).all():
        raise ValueError("Nonfinite refined poses")
    return poses, trace


@torch.no_grad()
def preflight_score(config, weights, hashes, native_4s=False):
    from diffusion_planner.data_process.data_processor import DataProcessor
    branch, args, _, _ = load_frozen(config, weights, hashes, "cpu", native_4s)
    DataProcessor(args)  # Also check that the worker's DP adapter can be constructed.
    scene, route = torch.zeros(1, 107, 192), torch.zeros(1, 192)
    stationary = torch.zeros(1, 40, 3)
    moving = stationary.clone()
    moving[0, :, 0] = torch.arange(1, 41) * 0.3
    thresholds = (1.5, 0.0) if native_4s else (1.5,)
    for threshold in thresholds:
        for poses, gate in [(stationary, threshold > 0), (moving, False)]:
            refined, trace = refine(poses, branch, args.state_normalizer, scene, route,
                                    min_speed_mps=threshold, audit_speed=True)
            if (trace["speed_gated"] != gate or (trace["initial_planned_speed_mps"][0] < threshold) != gate
                    or refined.shape != poses.shape or (gate and refined is not poses)):
                raise ValueError("Short-horizon Score preflight failed")
    grid = "native T40" if native_4s else "T80 -> prefix40"
    print(f"CHECKED WSD E150 | {grid} | stationary and moving K20 | thresholds {thresholds}")


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


class FlowDriveScore(FlowDriveRaw):
    def __init__(self, scenario, checkpoint, audit_dir, score_config, score_checkpoint, score_hashes,
                 post_mode=0, verify_convolutions=False, native_4s=False, min_speed_mps=1.5):
        super().__init__(scenario, checkpoint, audit_dir, post_mode)
        if type(min_speed_mps) not in (float, int) or min_speed_mps not in (0.0, 1.5):
            raise ValueError("Expected a speed threshold of 1.5 or 0.0 m/s")
        self._min_speed_mps = float(min_speed_mps)
        self._verify_convolutions = verify_convolutions
        self._native_4s = native_4s
        self._score_files = score_config, score_checkpoint, tuple(score_hashes)

    def name(self):
        return "flow_drive_score"

    def initialize(self, initialization):
        self._skipped = 0
        self._route_ids = tuple(initialization.route_roadblock_ids)
        super().initialize(initialization)
        with preserve_rng():
            from diffusion_planner.data_process.data_processor import DataProcessor
            self._branch, self._args, self._encoder, self._route_encoder = load_frozen(
                *self._score_files, self._device, self._native_4s)
            self._dp = DataProcessor(self._args)

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input):
        set_seed(self._master_seed + self._iteration)
        lights = list(current_input.traffic_light_data)
        inputs = self.planner_input_to_model_inputs(
            SimpleNamespace(history=current_input.history, traffic_light_data=lights))
        native = self._planner(inputs)
        with preserve_rng():
            raw = self._dp.observation_adapter(current_input.history, list(lights), self._map_api,
                                               list(self._route_ids), self._device)
            dp = self._args.observation_normalizer(raw)
            scene = self._encoder(dp)["encoding"]
            route = self._route_encoder(dp["route_lanes"])
            if tuple(scene.shape) != (1, 107, 192) or tuple(route.shape) != (1, 192):
                raise ValueError("Unexpected frozen DP context")
            final, trace = refine(native, self._branch, self._args.state_normalizer, scene, route,
                                  min_speed_mps=self._min_speed_mps, audit_speed=self._iteration == 0)
            if self._iteration == 0 and self._verify_convolutions:
                verify(partial(refine, min_speed_mps=self._min_speed_mps), native, self._branch,
                       self._args.state_normalizer, scene, route, trace["speed_gated"], self._audit_dir, self._token)
        states = outputs_to_trajectory(final, current_input.history.ego_states,
                                       self._future_horizon, self._step_interval)
        trajectory = InterpolatedTrajectory(trajectory=states)
        if self._iteration == 0:
            times = [s.time_point.time_us for s in states]
            if len(times) != 41 or any(abs(t - times[0] - i*100000) > 2 for i, t in enumerate(times)):
                raise ValueError("Unexpected output timestamps")
            row = dict(token=self._token, checkpoint_blob=BLOB, seed=self._master_seed,
                       steps=len(self._planner.noise_scheduler.timesteps), post_mode=0, poses=40,
                       states=len(times), xy_yaw_sha256=digest(native), final_sha256=digest(final),
                       score_conv="dilated_cudnn_fp32_v1", score_hashes=self._score_files[2], score_steps=trace["completed_steps"],
                       min_speed_mps=self._min_speed_mps, gated=trace["speed_gated"],
                       speed_mps=trace["initial_planned_speed_mps"][0])
            if self._native_4s:
                row["score_grid"] = "native40"
            (self._audit_dir / f"{self._token}.json").write_text(json.dumps(row, allow_nan=False)+"\n")
        self._skipped += int(trace["speed_gated"])
        self._iteration += 1
        return trajectory

    def generate_planner_report(self, clear_stats=True):
        report = super().generate_planner_report(clear_stats)
        if self._iteration > 0:
            path = self._audit_dir / f"{self._token}.json"
            row = json.loads(path.read_text())
            row.update(frames=self._iteration, skipped=self._skipped)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
        return report
