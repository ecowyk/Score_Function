"""Tests for near-horizon temporal ramp weights and refinement integration."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_function.utils.temporal_weights import (
    temporal_weight_values,
    validate_temporal_ramp,
)

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - local CPU-only check without torch
    torch = None
    nn = None


class TemporalWeightsPurePythonTests(unittest.TestCase):
    def test_disabled_returns_none(self):
        self.assertEqual(validate_temporal_ramp(0, "linear", future_len=80), (0, "linear"))
        self.assertIsNone(temporal_weight_values(80, 0, "linear"))
        self.assertIsNone(temporal_weight_values(80, 0, "cosine"))

    def test_linear_ramp_values(self):
        w = temporal_weight_values(80, 10, "linear")
        self.assertIsNotNone(w)
        self.assertEqual(len(w), 80)
        self.assertEqual(w[0], 0.0)
        self.assertAlmostEqual(w[1], 0.1, places=12)
        self.assertAlmostEqual(w[5], 0.5, places=12)
        self.assertAlmostEqual(w[9], 0.9, places=12)
        self.assertEqual(w[10], 1.0)
        self.assertTrue(all(x == 1.0 for x in w[10:]))
        # Monotonically non-decreasing
        self.assertTrue(all(w[i] <= w[i + 1] for i in range(79)))

    def test_cosine_ramp_values(self):
        w = temporal_weight_values(80, 10, "cosine")
        self.assertIsNotNone(w)
        self.assertEqual(len(w), 80)
        self.assertAlmostEqual(w[0], 0.0, places=12)
        self.assertAlmostEqual(w[5], 0.5, places=12)
        self.assertAlmostEqual(w[10], 1.0, places=12)
        self.assertAlmostEqual(w[2], 0.5 * (1.0 - math.cos(math.pi * 0.2)), places=12)
        self.assertTrue(all(x == 1.0 for x in w[10:]))

    def test_invalid_arguments_rejected(self):
        for bad_steps in (-1, 81, True, 1.5):
            with self.assertRaises(ValueError):
                validate_temporal_ramp(bad_steps, "linear", future_len=80)
        with self.assertRaises(ValueError):
            validate_temporal_ramp(10, "exponential", future_len=80)

    @unittest.skipUnless(
        sys.platform.startswith("linux"),
        "sim_score_planner.sh uses GNU realpath -e on Linux",
    )
    def test_sim_score_planner_dry_run_accepts_ramp_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Diffusion-Planner/diffusion_planner").mkdir(parents=True)
            (root / "nuplan-devkit/nuplan/planning/script").mkdir(parents=True)
            (root / "nuplan-devkit/nuplan/planning/script/run_simulation.py").write_text("")
            cfg = root / "config.json"
            ckpt = root / "final_ema.pt"
            cfg.write_text("{}")
            ckpt.write_text("x")
            proc = subprocess.run(
                [
                    "bash",
                    str(ROOT / "sim_score_planner.sh"),
                    "--config",
                    str(cfg),
                    "--checkpoint",
                    str(ckpt),
                    "--root",
                    str(root),
                    "--python",
                    sys.executable,
                    "--name",
                    "S10G_test",
                    "--steps",
                    "20",
                    "--gamma",
                    "0.1",
                    "--split",
                    "test14-hard",
                    "--challenge",
                    "closed_loop_reactive_agents",
                    "--near-horizon-ramp-steps",
                    "10",
                    "--near-horizon-ramp-mode",
                    "cosine",
                    "--reference-seed",
                    "20260922",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("near_horizon_ramp_steps=10", proc.stdout)
            self.assertIn("near_horizon_ramp_mode=cosine", proc.stdout)
            self.assertIn("reference_seed=20260922", proc.stdout)
            self.assertIn("_ramp10_cosine_s20260922_", proc.stdout)


@unittest.skipIf(torch is None, "PyTorch not installed in this environment")
class NearHorizonRampTorchTests(unittest.TestCase):
    def _dummy_normalizer(self):
        mean = torch.zeros(11, 1, 4, dtype=torch.float32)
        std = torch.ones(11, 1, 4, dtype=torch.float32)
        mean[0, 0, 0] = 10.0
        std[0, 0, 0] = 20.0
        std[0, 0, 1] = 20.0
        return SimpleNamespace(mean=mean, std=std)

    def _constant_branch(self, value=1.0):
        class ConstantBranch(nn.Module):
            def forward(self, trajectory, scene, route):
                return torch.full_like(trajectory, value)

        return ConstantBranch().eval()

    def test_ramp_zero_matches_default_bitwise(self):
        from score_function.model.refinement import refine_ego

        torch.manual_seed(7)
        init = torch.zeros(1, 80, 4)
        init[..., 2] = 1.0  # unit heading (cos=1, sin=0)
        scene = torch.zeros(1, 7, 192)
        route = torch.zeros(1, 192)
        norm = self._dummy_normalizer()
        branch = self._constant_branch(2.0)

        out_default, trace_default = refine_ego(
            branch, init, scene, route, norm, sigma=0.1, gamma=0.1, steps=5, heading_projection=True
        )
        out_zero, trace_zero = refine_ego(
            branch,
            init,
            scene,
            route,
            norm,
            sigma=0.1,
            gamma=0.1,
            steps=5,
            heading_projection=True,
            near_horizon_ramp_steps=0,
            near_horizon_ramp_mode="linear",
        )
        self.assertTrue(torch.equal(out_default, out_zero))
        self.assertEqual(trace_default["near_horizon_ramp_steps"], 0)
        self.assertEqual(trace_zero["near_horizon_ramp_steps"], 0)

    def test_linear_ramp_anchors_first_frame_and_preserves_far_horizon(self):
        from score_function.model.refinement import refine_ego

        init = torch.zeros(1, 80, 4)
        init[..., 2] = 1.0
        scene = torch.zeros(1, 7, 192)
        route = torch.zeros(1, 192)
        norm = self._dummy_normalizer()
        branch = self._constant_branch(1.0)

        out_no_ramp, _ = refine_ego(
            branch,
            init,
            scene,
            route,
            norm,
            sigma=0.1,
            gamma=0.1,
            steps=20,
            heading_projection=True,
            near_horizon_ramp_steps=0,
        )
        out_ramp, trace = refine_ego(
            branch,
            init,
            scene,
            route,
            norm,
            sigma=0.1,
            gamma=0.1,
            steps=20,
            heading_projection=True,
            near_horizon_ramp_steps=10,
            near_horizon_ramp_mode="linear",
        )
        self.assertEqual(trace["near_horizon_ramp_steps"], 10)
        self.assertEqual(trace["near_horizon_ramp_mode"], "linear")
        # t=0 (0.1s) must stay completely anchored to initial trajectory
        self.assertTrue(torch.allclose(out_ramp[:, 0], init[:, 0], atol=1e-7))
        # t=5 (0.6s) gets exactly 0.5x the XY displacement of full update
        disp_full = out_no_ramp[0, 10, 0] - init[0, 10, 0]
        disp_mid = out_ramp[0, 5, 0] - init[0, 5, 0]
        self.assertAlmostEqual(float(disp_mid), 0.5 * float(disp_full), places=6)
        # t >= 10 matches full un-ramped update identically
        self.assertTrue(torch.allclose(out_ramp[:, 10:], out_no_ramp[:, 10:], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
