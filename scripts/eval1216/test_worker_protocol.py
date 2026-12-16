"""Exercise the actual gated refine function and worker K0/gate paths with CPU tensors."""
from __future__ import annotations
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import matrix as m


@dataclass
class Request:
    history: object
    traffic_light_data: object


def stub(name, **kwargs):
    mod = ModuleType(name)
    vars(mod).update(kwargs)
    return mod


class WorkerProtocol(unittest.TestCase):
    def test_observations_and_native_identity(self):
        import torch
        modules = {
            "nuplan.planning.simulation.planner.abstract_planner": stub("planner", AbstractPlanner=object),
            "nuplan.planning.simulation.observation.observation_type": stub("obs", DetectionsTracks=object),
            "nuplan.planning.simulation.planner.ml_planner.transform_utils": stub("utils", transform_predictions_to_states=None),
            "nuplan.planning.simulation.trajectory.interpolated_trajectory": stub("trajectory", InterpolatedTrajectory=object),
            "urban_driver_score.runtime": stub("loader", load_conditions=None, load_score=None),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            w = import_module("transfer_planner")
            token = "a"
            original = object()
            final = object()
            marker = SimpleNamespace(scenario_name=token)
            history = SimpleNamespace(ego_states=[None])
            assets = dict(score_sha=["config", "ema"])
            for name in w.SHAPES:
                for k, gate in [(0, False), (20, True), (20, False)]:
                    seen = []
                    def native(request):
                        seen.append(list(request.traffic_light_data))
                        request.traffic_light_data.clear()
                        return original
                    def update(trajectory, request, lights):
                        self.assertIs(trajectory, original)
                        seen.append(lights[:])
                        return (original if gate else final), dict(speed_gated=gate,
                                initial_planned_speed_mps=[0 if gate else 2], completed_steps=0 if gate else k)
                    planner = w.TransferPlanner(marker, name, "{}", "hash", k, tmp, assets)
                    planner.native = SimpleNamespace(compute_planner_trajectory=native)
                    planner.apply_mdi = update
                    from contextlib import nullcontext
                    with patch.object(w, "score_rng", nullcontext), patch.object(w, "capture", return_value={}):
                        result = planner.compute_planner_trajectory(Request(history, iter([123])))
                    self.assertIs(result, original if not k or gate else final)
                    self.assertEqual(seen, [[123]] * (1 + int(bool(k))))
                    self.assertEqual(planner.updates, 0 if gate else k)
                    self.assertEqual(planner.skipped, int(gate))
                    self.assertEqual(m.read(Path(tmp) / "a.json")["unchanged"], gate or not k)

            norm = SimpleNamespace(mean=torch.zeros(1, 4), std=torch.ones(1, 4))
            scene, route = torch.zeros(1, 107, 192), torch.zeros(1, 192)
            for moving in (True, False):
                calls = []
                def score(x, *args, **kwargs):
                    calls.append(True)
                    return torch.zeros_like(x)
                x = torch.zeros(1, 80, 4)
                x[:, :, 2] = 1
                if moving:
                    x[:, :, 0] = .3 * torch.arange(1, 81)
                refined, trace = w.refine(x, score, norm, scene, route)
                self.assertEqual(len(calls), 20 if moving else 0)
                self.assertEqual(trace["speed_gated"], not moving)
                if not moving:
                    self.assertIs(refined, x)
