"""Unit tests for standstill-basin speed-gated MDI refinement."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_function.utils.speed_gate import planned_speed_mps_xy, validate_speed_gate

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - local CPU check without torch
    torch = None
    nn = None


class SpeedGatePurePythonTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(validate_speed_gate(0.0, 10), (0.0, 10, 0.1))
        self.assertEqual(validate_speed_gate(1.5, 10), (1.5, 10, 0.1))
        for bad_v in (-0.1, float("nan"), float("inf"), True, "1.5"):
            with self.assertRaises(ValueError):
                validate_speed_gate(bad_v, 10)
        for bad_h in (0, -5, 81, True, 10.0):
            with self.assertRaises(ValueError):
                validate_speed_gate(1.5, bad_h, future_len=80)

    def test_planned_speed_straight_and_turning(self):
        # Straight 0.7 m/s (like a1a3): 0.07 m per 0.1s step
        straight = [(0.07 * (t + 1), 0.0) for t in range(80)]
        self.assertAlmostEqual(planned_speed_mps_xy(straight, 10, 0.1), 0.7, places=10)

        # Diagonal/turning 1.0 m/s
        step = 0.1 / math.sqrt(2.0)
        turning = [(step * (t + 1), -step * (t + 1)) for t in range(80)]
        self.assertAlmostEqual(planned_speed_mps_xy(turning, 10, 0.1), 1.0, places=10)

        # Standstill in first 1.0s, accelerating only after 2.0s -> first-1.0s speed is 0.0
        delayed = [(0.0, 0.0)] * 20 + [(0.5 * (t + 1), 0.0) for t in range(60)]
        self.assertAlmostEqual(planned_speed_mps_xy(delayed, 10, 0.1), 0.0, places=10)


@unittest.skipIf(torch is None, "PyTorch not installed in this environment")
class SpeedGateTorchTests(unittest.TestCase):
    def _normalizer(self):
        mean = torch.zeros(11, 1, 4, dtype=torch.float32)
        std = torch.ones(11, 1, 4, dtype=torch.float32)
        mean[0, 0, 0] = 10.0
        std[0, 0, 0] = 20.0
        std[0, 0, 1] = 20.0
        return SimpleNamespace(mean=mean, std=std)

    def _counting_branch(self):
        class CountingScore(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, trajectory, scene, route):
                self.calls += 1
                out = torch.zeros_like(trajectory)
                out[..., 0] = -2.0
                out[..., 1] = 0.5
                return out

        return CountingScore().eval()

    def _make_traj_norm(self, speed_mps: float, norm, batch: int = 1):
        phys = torch.zeros(batch, 80, 4, dtype=torch.float32)
        phys[..., 0] = torch.arange(1, 81, dtype=torch.float32) * (0.1 * speed_mps)
        phys[..., 2] = 1.0
        from score_function.utils.normalizer import normalize_ego_future

        return normalize_ego_future(phys, norm)

    def test_slow_launch_short_circuits_with_zero_score_calls(self):
        from score_function.model.refinement import refine_ego

        norm = self._normalizer()
        init = self._make_traj_norm(0.7, norm)
        scene = torch.zeros(1, 7, 192)
        route = torch.zeros(1, 192)
        branch = self._counting_branch()

        out, trace = refine_ego(
            branch,
            init,
            scene,
            route,
            norm,
            sigma=0.1,
            gamma=0.1,
            steps=20,
            heading_projection=True,
            min_speed_mps=1.5,
            speed_horizon_steps=10,
        )
        self.assertEqual(branch.calls, 0)
        self.assertTrue(trace["speed_gated"])
        self.assertEqual(trace["completed_steps"], 0)
        self.assertAlmostEqual(trace["initial_planned_speed_mps"][0], 0.7, places=4)
        self.assertTrue(torch.equal(out, init))

    def test_normal_driving_matches_unconstrained_mdi_bitwise(self):
        from score_function.model.refinement import refine_ego

        norm = self._normalizer()
        init = self._make_traj_norm(4.0, norm)
        scene = torch.zeros(1, 7, 192)
        route = torch.zeros(1, 192)
        b_free = self._counting_branch()
        b_gate = self._counting_branch()

        out_free, _ = refine_ego(
            b_free, init, scene, route, norm, 0.1, 0.1, 20, True, min_speed_mps=0.0
        )
        out_gate, trace = refine_ego(
            b_gate,
            init,
            scene,
            route,
            norm,
            0.1,
            0.1,
            20,
            True,
            min_speed_mps=1.5,
            speed_horizon_steps=10,
        )
        self.assertEqual(b_gate.calls, 20)
        self.assertFalse(trace["speed_gated"])
        self.assertEqual(trace["completed_steps"], 20)
        self.assertAlmostEqual(trace["initial_planned_speed_mps"][0], 4.0, places=4)
        self.assertTrue(torch.equal(out_free, out_gate))

    def test_mixed_batch_preserves_slow_row_and_refines_moving_row(self):
        from score_function.model.refinement import refine_ego

        norm = self._normalizer()
        slow = self._make_traj_norm(0.5, norm)
        fast = self._make_traj_norm(5.0, norm)
        init = torch.cat([slow, fast], dim=0)
        scene = torch.zeros(2, 7, 192)
        route = torch.zeros(2, 192)
        branch = self._counting_branch()

        out, trace = refine_ego(
            branch, init, scene, route, norm, 0.1, 0.1, 5, True, min_speed_mps=1.5
        )
        self.assertFalse(trace["speed_gated"])
        self.assertEqual(trace["completed_steps"], 5)
        self.assertTrue(torch.equal(out[0], init[0]))
        self.assertFalse(torch.equal(out[1], init[1]))


if __name__ == "__main__":
    unittest.main()
