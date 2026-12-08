"""Unit tests for convex half-space progress-preserving projection (Projected MDI)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_function.utils.progress_projection import (
    project_progress_1d,
    validate_min_progress_ratio,
)

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - local CPU check without torch
    torch = None
    nn = None


def weighted_progress(xs: list[float]) -> float:
    return sum((t + 1) * x for t, x in enumerate(xs))


class ProgressProjectionPurePythonTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(validate_min_progress_ratio(0), 0.0)
        self.assertEqual(validate_min_progress_ratio(0.9), 0.9)
        self.assertEqual(validate_min_progress_ratio(1.0), 1.0)
        for bad in (-0.01, 1.01, float("nan"), float("inf"), True, "0.9"):
            with self.assertRaises(ValueError):
                validate_min_progress_ratio(bad)

    def test_disabled_and_stationary_or_reversing_are_noop(self):
        x_init = [0.1 * (t + 1) for t in range(80)]
        x_curr = [0.02 * (t + 1) for t in range(80)]
        proj, deficit = project_progress_1d(x_curr, x_init, 0.0)
        self.assertEqual(proj, x_curr)
        self.assertEqual(deficit, 0.0)

        # Stationary initial trajectory: inactive
        x_zero = [0.0] * 80
        proj_z, def_z = project_progress_1d([-0.05] * 80, x_zero, 0.9)
        self.assertEqual(proj_z, [-0.05] * 80)
        self.assertEqual(def_z, 0.0)

        # Reversing initial trajectory: inactive
        x_rev = [-0.1 * (t + 1) for t in range(80)]
        proj_r, def_r = project_progress_1d([-0.2 * (t + 1) for t in range(80)], x_rev, 0.9)
        self.assertEqual(proj_r, [-0.2 * (t + 1) for t in range(80)])
        self.assertEqual(def_r, 0.0)

    def test_exact_halfspace_orthogonality_idempotence_and_variational_inequality(self):
        x_init = [0.1 * (t + 1) for t in range(80)]  # constant speed 1.0 m/s
        x_curr = [0.04 * (t + 1) + (0.01 if t % 3 == 0 else -0.005) for t in range(80)]
        alpha = 0.9

        proj, deficit = project_progress_1d(x_curr, x_init, alpha)
        self.assertGreater(deficit, 0.0)
        # Lies exactly on the boundary p(proj) == alpha * p(x_init)
        self.assertAlmostEqual(weighted_progress(proj), alpha * weighted_progress(x_init), places=8)

        # Correction is an exact linear velocity ramp proportional to t=1..80 (zero jump at t=0)
        diffs = [p - c for p, c in zip(proj, x_curr)]
        slope = diffs[0]
        for t, d in enumerate(diffs):
            self.assertAlmostEqual(d, slope * (t + 1), places=10)

        # Idempotent: projecting again changes nothing
        proj2, deficit2 = project_progress_1d(proj, x_init, alpha)
        self.assertEqual(deficit2, 0.0)
        for a, b in zip(proj, proj2):
            self.assertAlmostEqual(a, b, places=12)

        # Closed convex variational inequality: <x_curr - proj, u - proj> <= 0 for any feasible u
        for u in (x_init, [0.95 * v for v in x_init], [1.2 * v for v in x_init]):
            self.assertGreaterEqual(weighted_progress(u), alpha * weighted_progress(x_init) - 1e-9)
            inner = sum((c - p) * (ui - p) for c, p, ui in zip(x_curr, proj, u))
            self.assertLessEqual(inner, 1e-8)


@unittest.skipIf(torch is None, "PyTorch not installed in this environment")
class ProgressProjectionTorchTests(unittest.TestCase):
    def _normalizer(self):
        mean = torch.zeros(11, 1, 4, dtype=torch.float32)
        std = torch.ones(11, 1, 4, dtype=torch.float32)
        mean[0, 0, 0] = 10.0
        std[0, 0, 0] = 20.0
        std[0, 0, 1] = 20.0
        return SimpleNamespace(mean=mean, std=std)

    def test_refine_ego_alpha_zero_is_bitwise_identical(self):
        from score_function.model.refinement import refine_ego

        class BackwardScore(nn.Module):
            def forward(self, trajectory, scene, route):
                out = torch.zeros_like(trajectory)
                out[..., 0] = -2.0
                return out

        norm = self._normalizer()
        init = torch.zeros(1, 80, 4)
        init[..., 0] = (torch.arange(1, 81, dtype=torch.float32) * 0.1 - 10.0) / 20.0
        init[..., 2] = 1.0
        scene = torch.zeros(1, 7, 192)
        route = torch.zeros(1, 192)
        branch = BackwardScore().eval()

        a, ta = refine_ego(branch, init, scene, route, norm, 0.1, 0.1, 10, True)
        b, tb = refine_ego(
            branch, init, scene, route, norm, 0.1, 0.1, 10, True, min_progress_ratio=0.0
        )
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(ta["min_progress_ratio"], 0.0)
        self.assertEqual(tb["progress_projection_applied_steps"], 0)

    def test_projected_mdi_preserves_progress_and_commutes_with_heading(self):
        from score_function.model.refinement import project_progress, refine_ego
        from score_function.utils.normalizer import denormalize_ego_future, project_heading

        class DragScore(nn.Module):
            def forward(self, trajectory, scene, route):
                out = torch.zeros_like(trajectory)
                out[..., 0] = -5.0  # strong backward drag toward stationary spike
                out[..., 1] = 0.5   # lateral correction must be preserved
                out[..., 2] = 0.1
                out[..., 3] = 0.2
                return out

        norm = self._normalizer()
        init = torch.zeros(2, 80, 4)
        # Sample 0: slow forward launch (0.5 m/s -> 0.05m per step)
        init[0, :, 0] = (torch.arange(1, 81, dtype=torch.float32) * 0.05 - 10.0) / 20.0
        # Sample 1: stationary (0.0 m/s) -> must stay unconstrained
        init[1, :, 0] = (0.0 - 10.0) / 20.0
        init[..., 2] = 1.0

        scene = torch.zeros(2, 7, 192)
        route = torch.zeros(2, 192)
        branch = DragScore().eval()

        out_free, _ = refine_ego(
            branch, init, scene, route, norm, 0.1, 0.1, 20, True, min_progress_ratio=0.0
        )
        out_proj, trace = refine_ego(
            branch, init, scene, route, norm, 0.1, 0.1, 20, True, min_progress_ratio=0.9
        )
        self.assertGreater(trace["progress_projection_applied_steps"], 0)

        t_w = torch.arange(1, 81, dtype=torch.float32)
        phys_init = denormalize_ego_future(init, norm)
        phys_proj = denormalize_ego_future(out_proj, norm)
        # Sample 0 keeps >= 0.9 of initial progress
        self.assertGreaterEqual(
            float((phys_proj[0, :, 0] * t_w).sum()),
            0.9 * float((phys_init[0, :, 0] * t_w).sum()) - 1e-4,
        )
        # Sample 1 (stationary) matches unconstrained update identically
        self.assertTrue(torch.allclose(out_proj[1], out_free[1], atol=1e-6))
        # Lateral y and heading channels match unconstrained update identically
        self.assertTrue(torch.allclose(out_proj[..., 1:], out_free[..., 1:], atol=1e-6))

        # Exact commutativity with heading projection
        z_test = init.clone()
        z_test[..., 0] -= 0.1
        z_test[..., 2] = 0.8
        z_test[..., 3] = 0.3
        p1 = project_heading(project_progress(z_test, init, norm, 0.9)[0], norm, previous_norm=init)
        p2 = project_progress(project_heading(z_test, norm, previous_norm=init), init, norm, 0.9)[0]
        self.assertTrue(torch.allclose(p1, p2, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
