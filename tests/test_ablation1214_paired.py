"""CPU checks for four matched candidates evaluated from a single joint draw."""

import hashlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_ablation1214_native import RecordingDiT, ToySchedule

from score_function.model.refined_planner import ScoreRefinedPlanner
from score_function.utils.sampling import planner_seed
from scripts.ablation_1214 import native
from scripts.ablation_1214.paired import MatchedRefiner


class SampleOnce(torch.nn.Module):
    def __init__(self, speed):
        super().__init__()
        sde = ToySchedule()
        self.dit = RecordingDiT(sde)
        self.dit.route_encoder = lambda route: route.mean(dim=(1, 2))
        self.decoder = SimpleNamespace(decoder=SimpleNamespace(
            sde=sde, dit=self.dit, _future_len=80, _predicted_neighbor_num=10))
        self.calls = 0
        self.speed = speed

    def forward(self, inputs):
        self.calls += 1
        joint = torch.randn(1, 11, 80, 4)
        joint[:, 0, :, 0] = torch.arange(1, 81) * (self.speed * .1)
        joint[:, 0, :, 1] = 0
        inputs["neighbor_current_mask"] = (inputs["neighbor_agents_past"][:, :10, -1, :4]
                                            .eq(0).all(dim=-1))
        self.output = {"prediction": joint}
        return {"encoding": torch.ones(1, 107, 192)}, self.output


class Score(torch.nn.Module):
    def forward(self, ego, scene, route):
        return torch.ones_like(ego)


def make_source(arm, speed=4., vmin=1.5):
    normalizer = SimpleNamespace(mean=torch.zeros(11, 1, 4), std=torch.ones(11, 1, 4))
    return ScoreRefinedPlanner(SampleOnce(speed), Score(), normalizer, sigma=.1, gamma=.1,
                               steps=0 if arm == "k0" else 20, min_speed_mps=vmin).eval()


def observations():
    past = torch.zeros(1, 32, 21, 11)
    past[:, :3, -1] = 1.
    return dict(ego_current_state=torch.ones(1, 10), neighbor_agents_past=past,
                route_lanes=torch.ones(1, 25, 20, 12))


class PairedTests(unittest.TestCase):
    def evaluate(self, speed, vmin):
        with torch.random.fork_rng(devices=[]):
            seed = planner_seed(1621960740300132, 20260922)
            torch.manual_seed(seed)
            source = make_source("k0", speed, vmin)
            _, baseline = source(observations())
            rng_after_draw = torch.get_rng_state()
            sample = baseline["prediction"]
            sample_hash = hashlib.sha256(sample.numpy().tobytes()).hexdigest()
            valid = torch.tensor([[True] * 3 + [False] * 7])
            mask_hash = hashlib.sha256(valid.numpy().tobytes()).hexdigest()
            traces = {}
            for arm in ("k0", "ours", *native.VARIANTS):
                planner = MatchedRefiner(make_source(arm, speed, vmin), arm).eval()
                torch.manual_seed(seed)
                _, result = planner(observations())
                trace = planner.last_refinement_trace
                traces[arm] = trace
                self.assertEqual(planner.base_model.calls, 1)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng_after_draw))
                self.assertEqual(trace["sample_sha256"], sample_hash)
                self.assertEqual(trace["mask_sha256"], mask_hash)
                self.assertEqual(trace["valid_neighbors"], 3)
                self.assertTrue(torch.equal(result["prediction"][:, 1:], sample[:, 1:]))
                if arm == "k0":
                    self.assertIs(result, planner.base_model.output)
                if arm == "k0" or speed < vmin:
                    self.assertTrue(torch.equal(result["prediction"], sample))
                    self.assertEqual(trace["completed_steps"], 0)
                else:
                    self.assertFalse(torch.equal(result["prediction"][:, 0], sample[:, 0]))
                    self.assertEqual(trace["completed_steps"], 20)
                self.assertEqual(trace["speed_gated"], speed < vmin and arm != "k0")
                # K0 is a single ungated control reused across thresholds. Its two
                # counterfactuals must undergo a real first-step comparison even at rest.
                if speed >= vmin or arm == "k0":
                    self.assertLessEqual(trace["step1_error"], 1e-6)
                else:
                    self.assertIsNone(trace["step1_error"])
                if arm == "ours":
                    torch.manual_seed(seed)
                    _, original = make_source(arm, speed, vmin)(observations())
                    self.assertTrue(torch.equal(result["prediction"], original["prediction"]))
            return traces

    def test_fingerprint_draw_count_and_unchanged_control(self):
        trace = self.evaluate(speed=4., vmin=1.5)
        self.assertEqual(trace[native.FROZEN]["neighbor_xy_m"], 0.)
        self.assertGreater(trace[native.JOINT]["neighbor_xy_m"], 0.)

    def test_all_arms_gate_or_run_together(self):
        trace = self.evaluate(speed=.25, vmin=1.5)
        for value in trace.values():
            self.assertEqual(value["ego_xy_m"], 0.)
            self.assertEqual(value["neighbor_xy_m"], 0.)
        self.evaluate(speed=.25, vmin=0.)

    def test_step_one_mismatch_rejected_even_for_control(self):
        original = native.refine_native

        def broken(*args, **kw):
            out, trace = original(*args, **kw)
            if args[5] == native.JOINT:
                trace["first_ego_norm"] = trace["first_ego_norm"] + .001
            return out, trace

        planner = MatchedRefiner(make_source("k0"), "k0").eval()
        with patch.object(native, "refine_native", broken), torch.random.fork_rng(devices=[]):
            with self.assertRaisesRegex(ValueError, "step-1"):
                planner(observations())
