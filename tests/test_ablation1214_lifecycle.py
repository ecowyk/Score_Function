"""Run real DP and nuPlan callbacks on CPU, with synthetic features and weights."""
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.ablation_1214 import frames, preflight

ROOT = os.environ.get("SCORE_FUNCTION_OFFICIAL_ROOT")


@unittest.skipUnless(ROOT and find_spec("nuplan"), "Set SCORE_FUNCTION_OFFICIAL_ROOT and install nuPlan")
class LifecycleTests(unittest.TestCase):
    def test_real_planner_report_and_k0_vs_official(self):
        from diffusion_planner.model.diffusion_planner import Diffusion_Planner
        from diffusion_planner.planner.planner import DiffusionPlanner
        from diffusion_planner.utils.config import Config
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from test_official_boundary import feature_record, official_arguments
        from test_urban_driver_score import sample_inputs

        from score_function.model.score_branch import build_model
        from score_function.utils.config import load_config
        from score_function.utils.planner_utils import planner_identity
        from score_function.utils.sampling import planner_seed
        from scripts.ablation_1214.dp import AblationDP

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng():
            torch.manual_seed(1214)
            root = Path(tmp)
            args = root / "args.json"
            args.write_text(json.dumps(dict(official_arguments(), route_len=20)))
            model = Diffusion_Planner(Config(str(args), None)).eval()
            ckpt = root / "planner.pth"
            torch.save({"ema_state_dict": {"module." + k: v for k, v in model.state_dict().items()}}, ckpt)
            cfg = load_config(Path(__file__).resolve().parents[1] / "configs/score_function.json", root)
            cfg["paths"].update(planner_dir=ROOT, planner_args=str(args), planner_checkpoint=str(ckpt))
            cfg["model"].update(hidden_dim=24, num_heads=3)
            cfg["training"]["sigma"] = .1
            path = root / "score.json"
            path.write_text(json.dumps(cfg))
            with patch.object(preflight.p, "CONFIG", path), patch.object(preflight.relay, "ROOT", root):
                schedule = preflight.probe_native()
            branch = build_model(cfg, "cpu").eval()
            selected = dict(sigma_score=.1, planner=planner_identity(cfg))
            raw = {k: torch.from_numpy(v)[None] for k, v in feature_record(root)[1].items()
                   if k != "ego_agent_future"}
            raw["neighbor_agents_past"][:, 7:] = 0
            current = sample_inputs()[0]
            current.iteration = SimpleNamespace(index=0)
            init = SimpleNamespace(map_api=SimpleNamespace(map_name="synthetic"), route_roadblock_ids=[])
            past = TrajectorySampling(num_poses=20, time_horizon=2.)
            future = TrajectorySampling(num_poses=80, time_horizon=8.)

            def rollout(planner):
                planner.initialize(init)
                planner.planner_input_to_model_inputs = lambda _: {k: v.clone() for k, v in raw.items()}
                trajectory = planner.compute_trajectory(current)
                report = planner.generate_planner_report()
                self.assertEqual(len(report.compute_trajectory_runtimes), 1)
                return [s.rear_axle.serialize() for s in trajectory.get_sampled_trajectory()]

            ts = current.history.ego_states[-1].time_point.time_us
            with torch.random.fork_rng():
                baseline = DiffusionPlanner(Config(str(args), None), str(ckpt), past, future, True, "cpu")
                initialize = baseline.initialize

                def seed_after_init(data):
                    initialize(data)
                    torch.manual_seed(planner_seed(ts, 20260922))

                baseline.initialize = seed_after_init
                control = rollout(baseline)
            hashes = set()
            for variant in ("k0", "dp_native_frozen_nbr", "dp_native_joint", "ours"):
                out = root / variant
                with patch("score_function.planner.planner.load_selected", return_value=(branch, selected)):
                    planner = AblationDP(
                        frame_dir=str(out / "frames"), variant=variant, paired_check=True,
                        score_config=str(path), score_checkpoint="unused.pt", reference_seed=20260922,
                        past_trajectory_sampling=past, future_trajectory_sampling=future, device="cpu",
                        steps=0 if variant == "k0" else 20, gamma=.1, min_speed_mps=0.,
                        heading_projection=True)
                    trajectory = rollout(planner)
                if variant == "k0":
                    self.assertEqual(trajectory, control)
                audit = frames.aggregate(out, 1, variant, 0., True)
                self.assertEqual(audit["valid_neighbors"], 7)
                self.assertEqual(audit["schedule"], schedule)
                self.assertEqual(audit["step1_checks"], 1)
                hashes.add(audit["first_samples_sha256"])
            self.assertEqual(len(hashes), 1)

    @unittest.skipUnless(find_spec("flow_planner"), "Add official Flow-Planner to PYTHONPATH")
    def test_flow_gate_covers_more_than_the_first_frame(self):
        from hydra.utils import instantiate
        from test_flow_score import FlowScoreTests, native_output, native_trajectory

        fixture = FlowScoreTests()
        fixture.setUp()
        self.addCleanup(fixture.temporary.cleanup)
        folder = Path(fixture.temporary.name)
        options = dict(_target_=preflight.p.FLOW_TARGET, _recursive_=False, _convert_="all",
                       config_path=str(fixture.config_path), checkpoint_path="unused",
                       frame_dir=str(folder / "frames"), audit_dir=str(folder / "refinement_audit"),
                       device="cpu", native_device="cpu", min_speed_mps=3., cfg_weight=1.8,
                       evaluation_seed=20260922, steps=20)
        with patch.object(fixture, "planner", return_value=instantiate(options)):
            planner, current, native = fixture.prepared_refiner()
        planner._frame_log = frames.FrameLog(folder / "frames")
        current.iteration = SimpleNamespace(index=0)
        self.assertIsNot(planner.compute_trajectory(current), native)
        current.iteration.index = 1
        current.history.ego_states.popleft()  # Replace the history with the next consecutive window.
        from nuplan.common.actor_state.ego_state import EgoState
        from nuplan.common.actor_state.state_representation import TimePoint
        ego = current.history.ego_states[-1]
        current.history.ego_states.append(EgoState.build_from_rear_axle(
            ego.rear_axle, ego.dynamic_car_state.rear_axle_velocity_2d,
            ego.dynamic_car_state.rear_axle_acceleration_2d, 0., TimePoint(ego.time_us + 100000),
            ego.car_footprint.vehicle_parameters))
        slow = native_output()
        slow[..., :2] *= .1
        stopped = native_trajectory(current, slow)
        planner._native.compute_planner_trajectory = lambda _: stopped
        self.assertIs(planner.compute_trajectory(current), stopped)
        planner.generate_planner_report()
        self.assertEqual(planner._score.calls, 20)
        self.assertEqual(frames.archived_flow(folder, 1)["skip_rate"], 0.)
        self.assertEqual(frames.aggregate(folder, 1, "ours", 3.)["skip_rate"], .5)
