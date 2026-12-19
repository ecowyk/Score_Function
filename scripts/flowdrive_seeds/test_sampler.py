"""CPU check of original per-frame seeding and upstream noise, without importing the simulator."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_queue as q


class Captured(Exception):
    pass


class SamplerTest(unittest.TestCase):
    def test_flowdrive_sampling(self):
        try:
            import torch
            from hydra.utils import instantiate
            from omegaconf import OmegaConf
        except ImportError as exc:
            self.skipTest(str(exc))
        deps = {
            "nuplan.common.actor_state.ego_state": Obj(EgoState=object),
            "nuplan.common.utils.interpolatable_state": Obj(InterpolatableState=object),
            "nuplan.planning.simulation.trajectory.interpolated_trajectory": Obj(InterpolatedTrajectory=object),
            "nuplan.planning.simulation.observation.observation_type": Obj(Observation=object, DetectionsTracks=object),
            "nuplan.planning.simulation.planner.ml_planner.transform_utils": Obj(transform_predictions_to_states=None),
            "nuplan.planning.simulation.planner.abstract_planner": Obj(AbstractPlanner=object,
                PlannerInitialization=object, PlannerInput=object),
            "flow_drive.model.flow_drive_planner": Obj(FlowDrivePlanner=None),
            "flow_drive.data_process.data_processor": Obj(DataProcessor=None),
            "urban_driver_score.runtime": Obj(load_conditions=None, load_score=None),
        }
        with patch.dict(sys.modules, deps), patch.object(sys, "path", [str(q.m.NATIVE/"vendor"), *sys.path]):
            from flow_drive.utils.train_utils import load_params, get_noise_scheduler
            from flow_drive.utils.infer_utils import sample_action
            from seed_planner import SeedRaw, SeedScore
            params = load_params()
            sampler = get_noise_scheduler(params)
            def draw(_):
                x, history = sample_action(params, lambda t, *args, **kw: torch.zeros_like(t),
                                           {"encoding": torch.zeros(1)}, sampler, torch.zeros(1, 4))
                self.assertEqual(tuple(x.shape), (1, 40, 4))
                self.assertEqual(len(history), 9)
                observed.append(history[0].clone())
                # End after native sampling. Downstream Score runs on the GPU node only.
                raise Captured()
            all_inputs = []
            for master in q.MASTERS:
                for tick in (0, 1, 148):
                    observed = []
                    for arm in ("k0", "gated", "ungated"):
                        opts = dict(sampler_master=master, checkpoint="raw", audit_dir="/unused", post_mode=0,
                                    _target_="seed_planner.SeedRaw" if arm == "k0" else "seed_planner.SeedScore")
                        if arm != "k0":
                            opts.update(score_checkpoint="ema", score_config="cfg", score_hashes=["c", "w"],
                                        native_4s=True, min_speed_mps=q.SPEED[arm])
                        planner = instantiate(OmegaConf.create(opts), scenario=Obj(scenario_name="abc"))
                        planner._iteration = tick
                        planner._planner = draw
                        planner.planner_input_to_model_inputs = lambda _: {}
                        with self.assertRaises(Captured):
                            planner.compute_planner_trajectory(Obj(history=None, traffic_light_data=[]))
                    self.assertEqual(len(observed), 3)
                    self.assertTrue(all(torch.equal(observed[0], x) for x in observed))
                    torch.manual_seed(master + tick)
                    self.assertTrue(torch.equal(observed[0], torch.randn(1, 40, 4)))
                    self.assertFalse(any(torch.equal(observed[0], x) for x in all_inputs))
                    all_inputs.append(observed[0])
