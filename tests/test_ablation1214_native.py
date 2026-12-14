"""CPU checks for matched-scale, shared-proposal native DP inference."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from score_function.utils.normalizer import normalize_ego_future, project_heading
from scripts.ablation_1214.native import (
    FROZEN,
    JOINT,
    VARIANTS,
    check_step_one,
    get_schedule,
    refine_native,
    solve_schedule,
    valid_neighbor_mask,
)


class ToySchedule:
    """Deliberately non-VP marginal to detect hardcoded beta, t, or alpha."""

    def marginal_prob(self, x, t):
        return x * (1.0 - t[:, None, None, None] / 2), t.square()


class RecordingDiT(torch.nn.Module):
    model_type = "x_start"

    def __init__(self, sde):
        super().__init__()
        self._sde = sde
        self.calls = []

    def forward(self, x, t, cross_c, route_lanes, neighbor_current_mask):
        shape = x.reshape(*x.shape[:2], 81, 4)
        self.calls.append((shape.clone(), t.clone(), cross_c, route_lanes,
                           neighbor_current_mask.clone()))
        # Ego depends on previous neighbor X. Neighbor Y depends on previous ego X.
        # Make the current-token and padding outputs traps for invalid update code.
        clean = torch.zeros_like(shape)
        clean[:, :, 0] = 123
        clean[:, 0, 1:, 0] = shape[:, 1, 1:, 0]
        clean[:, 1, 1:, 0] = 2
        clean[:, 1, 1:, 1] = shape[:, 0, 1:, 0]
        clean[:, :, 1:, 3] = 3
        clean[:, 2:, 1:] = 1000
        return clean.flatten(2)


class NativeMathTests(unittest.TestCase):
    def setUp(self):
        sde = ToySchedule()
        self.dit = RecordingDiT(sde).eval()
        decoder = SimpleNamespace(dit=self.dit, sde=sde, _future_len=80, _predicted_neighbor_num=10)
        self.model = SimpleNamespace(decoder=SimpleNamespace(decoder=decoder), training=False)
        self.schedule = get_schedule(self.model)
        # Unequal per-actor means and scales expose accidental ego broadcasting.
        self.norm = SimpleNamespace(mean=torch.zeros(11, 1, 4), std=torch.ones(11, 1, 4))
        self.norm.mean[:2, 0, 0] = torch.tensor([10., 2.])
        self.norm.std[:2, 0, :2] = torch.tensor([[10., 20.], [3., 7.]])
        past = torch.zeros(1, 32, 21, 11)
        past[:, 0, -1, :4] = torch.tensor([4., 1., 1., 0.])
        past[:, 1, -2, :4] = 1  # Past-only actor, now invalid.
        self.inputs = dict(ego_current_state=torch.ones(1, 10), neighbor_agents_past=past,
                           route_lanes=torch.ones(1, 25, 20, 12))
        self.encoding = {"encoding": torch.ones(1, 107, 192)}
        self.pred = torch.zeros(1, 11, 80, 4)
        self.pred[..., 2] = 1
        self.pred[:, 0, :, 0] = 20
        self.pred[:, 1, :, 0] = 5
        self.pred[:, 2:] = 42  # Masked actor arbitrary physical outputs.

    def refine(self, variant, **kw):
        return refine_native(self.model, self.norm, self.inputs, self.encoding,
                             self.pred, variant, self.schedule, **kw)

    def test_solve_schedule_and_reject_bad_protocol(self):
        t = torch.tensor([self.schedule["t0"]], dtype=torch.float64)
        self.assertTrue(0 < t < 1)
        a, s = ToySchedule().marginal_prob(torch.ones(1, 1, 1, 1), t)
        self.assertLess(abs((s / a).item() - .1), 1e-6)
        self.assertEqual(a.item(), self.schedule["alpha_t0"])
        self.assertEqual(s.item(), self.schedule["sigma_t0"])
        for curve in (lambda t: t / 50, lambda t: (t - .5).square()):
            with self.assertRaises(ValueError):
                solve_schedule(SimpleNamespace(marginal_prob=lambda x, t: (x, curve(t))))
        self.schedule["alpha_t0"] = 1.0
        with self.assertRaisesRegex(ValueError, "SDE"):
            self.refine(JOINT)
        self.dit.model_type = "score"
        with self.assertRaisesRegex(ValueError, "x_start"):
            get_schedule(self.model)

    def test_k0_passthrough_and_speed_gate(self):
        for variant in VARIANTS:
            out, trace = self.refine(variant, steps=0)
            self.assertIs(out, self.pred)
            self.assertEqual(trace["completed_steps"], 0)
        self.pred[:, 0, :10, 0] = 1.0
        out, trace = self.refine(JOINT)
        self.assertIs(out, self.pred)
        self.assertTrue(trace["speed_gated"])
        self.assertEqual(trace["neighbor_xy_m"], 0.0)
        self.assertEqual(self.dit.calls, [])
        _, trace = self.refine(JOINT, min_speed_mps=0.0)
        self.assertEqual(trace["completed_steps"], 20)
        self.pred[:, 0, :10, 0] = 1.5
        _, trace = self.refine(FROZEN, min_speed_mps=1.5)
        self.assertFalse(trace["speed_gated"])

    def test_first_step_matches_and_uses_scaled_future_only(self):
        before = self.pred.clone()
        rng = torch.get_rng_state()
        error = check_step_one(self.model, self.norm, self.inputs, self.encoding, self.pred,
                               self.schedule)
        self.assertLessEqual(error, 1e-6)
        self.assertEqual(len(self.dit.calls), 2)
        x, t, scene, route, mask = self.dit.calls[0]
        self.assertEqual(tuple(x.shape), (1, 11, 81, 4))
        self.assertAlmostEqual(t.item(), self.schedule["t0"], places=6)
        self.assertIs(scene, self.encoding["encoding"])
        self.assertIs(route, self.inputs["route_lanes"])
        self.assertEqual(mask.tolist(), [[False] + [True] * 9])
        self.assertTrue(torch.equal(x[:, 0, 0], self.inputs["ego_current_state"][:, :4]))
        self.assertTrue(torch.equal(x[:, 1:, 0], self.inputs["neighbor_agents_past"][:, :10, -1, :4]))
        alpha = self.schedule["alpha_t0"]
        z = (self.pred - self.norm.mean) / self.norm.std
        torch.testing.assert_close(x[:, :2, 1:], alpha * z[:, :2])
        self.assertTrue((x[:, 2:, 1:] == 0).all())
        for lhs, rhs in zip(self.dit.calls[0], self.dit.calls[1]):
            self.assertTrue(torch.equal(lhs, rhs))
        denoised = torch.zeros_like(z[:, 0])
        denoised[..., 0] = x[:, 1, 1:, 0]
        denoised[..., 3] = 3
        expected = project_heading(.9 * z[:, 0] + .1 * denoised, self.norm, previous_norm=z[:, 0])
        out, trace = self.refine(JOINT, steps=1, return_first=True)
        torch.testing.assert_close(trace["first_ego_norm"], expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(normalize_ego_future(out[:, 0], self.norm), expected,
                                   atol=1e-6, rtol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(self.pred, before))

    def test_joint_synchronous_updates_mask_and_discard(self):
        original = self.pred.clone()
        self.inputs["neighbor_current_mask"] = ~valid_neighbor_mask(self.inputs, self.pred)
        frozen, a = self.refine(FROZEN, steps=2)
        joint, b = self.refine(JOINT, steps=2)
        self.assertEqual(len(self.dit.calls), 4)  # No per-agent extra decoder call.
        x0, x1f, x0j, x1j = [r[0] for r in self.dit.calls]
        self.assertTrue(torch.equal(x0, x0j))
        self.assertTrue(torch.equal(x1f[:, 0], x1j[:, 0]))
        self.assertTrue(torch.equal(x1f[:, 1:], x0[:, 1:]))
        self.assertTrue(torch.equal(x1j[:, 2:], x0[:, 2:]))
        self.assertTrue(torch.equal(x1j[:, :, 0], x0[:, :, 0]))
        self.assertTrue(all(torch.equal(r[4], self.inputs["neighbor_current_mask"])
                            for r in self.dit.calls))
        # Updated neighbor uses pre-update ego, and is deliberately not heading projected.
        alpha = self.schedule["alpha_t0"]
        expected = torch.tensor([1.1, .1 * alpha, .9, .3])
        torch.testing.assert_close(x1j[0, 1, 1] / alpha, expected, rtol=0, atol=1e-6)
        self.assertFalse(torch.equal(frozen[:, 0], joint[:, 0]))
        self.assertEqual(a["neighbor_xy_m"], 0.0)
        self.assertGreater(b["neighbor_xy_m"], 0.0)
        self.assertEqual(b["valid_neighbors"], 1)
        expected_m = torch.tensor([.19 * 3, (.09 * alpha + .1 * x1j[0, 0, 1, 0]) * 7])
        self.assertAlmostEqual(b["neighbor_xy_m"], expected_m.norm().item(), places=5)
        self.assertTrue(torch.equal(joint[:, 1:], original[:, 1:]))
        self.assertTrue(torch.equal(self.pred, original))

    def test_disagreeing_mask_and_no_valid_neighbors(self):
        self.inputs["neighbor_current_mask"] = torch.ones(1, 10, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "neighbor_current_mask"):
            self.refine(JOINT)
        self.inputs["neighbor_agents_past"].zero_()
        _, trace = self.refine(JOINT)
        self.assertEqual(trace["valid_neighbors"], 0)
        self.assertIsNone(trace["neighbor_xy_m"])


OFFICIAL_ROOT = os.environ.get("SCORE_FUNCTION_OFFICIAL_ROOT")


@unittest.skipUnless(OFFICIAL_ROOT, "Set SCORE_FUNCTION_OFFICIAL_ROOT for real DP integration")
class OfficialNativeTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, OFFICIAL_ROOT)
        self.addCleanup(sys.path.remove, OFFICIAL_ROOT)

    def test_real_vpsde(self):
        from diffusion_planner.model.diffusion_utils.sde import VPSDE_linear

        for sde in (VPSDE_linear(), VPSDE_linear(beta_max=11.0, beta_min=0.2)):
            solution = solve_schedule(sde)
            t = torch.tensor([solution["t0"]], dtype=torch.float64)
            a, s = sde.marginal_prob(torch.ones((1, 1, 80, 4), dtype=torch.float64), t)
            self.assertLess(abs((s / a).mean().item() - .1), 1e-6)
            self.assertAlmostEqual(sde.marginal_prob_std(t).item(), solution["sigma_t0"])

    @torch.no_grad()
    def test_original_sampler_and_dit_on_same_proposal(self):
        # Use the real frozen architecture with synthetic weights/data only.
        from diffusion_planner.model.diffusion_planner import Diffusion_Planner
        from diffusion_planner.utils.config import Config
        from test_official_boundary import feature_record, official_arguments

        from score_function.utils.feature_dataset import read_feature_batch

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(20260922)
            path = Path(tmp) / "args.json"
            path.write_text(json.dumps(official_arguments()))
            args = Config(str(path), None)
            model = Diffusion_Planner(args).eval().requires_grad_(False)
            # Fresh official initialization sets the final layer to zero. Make the
            # synthetic predictions nonconstant so the sanity check has signal.
            model.decoder.decoder.dit.final_layer.proj[-1].weight.normal_(std=.01)
            record, _ = feature_record(Path(tmp))
            inputs, _ = read_feature_batch([record], args, "cpu")
            inputs["neighbor_agents_past"][:, 5:] = 0
            encoded, output = model(inputs)
            pred = output["prediction"]
            initial = pred.clone()
            norm = args.state_normalizer
            schedule = get_schedule(model)
            before = torch.get_rng_state()
            error = check_step_one(model, norm, inputs, encoded, pred, schedule)
            self.assertLessEqual(error, 1e-6)
            for variant in VARIANTS:
                values = (model, norm, inputs, encoded, pred, variant, schedule)
                passthrough, _ = refine_native(*values, steps=0)
                self.assertTrue(torch.equal(passthrough, initial))
                out, trace = refine_native(*values, min_speed_mps=0)
                self.assertTrue(torch.equal(out[:, 1:], initial[:, 1:]))
                self.assertGreater(trace["ego_xy_m"], 0)
                self.assertEqual(trace["valid_neighbors"], 5)
                if variant == JOINT:
                    self.assertGreater(trace["neighbor_xy_m"], 0)
            self.assertTrue(torch.equal(pred, initial))
            self.assertTrue(torch.equal(torch.get_rng_state(), before))
