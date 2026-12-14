"""One joint DP draw per observed state, four candidates, one executed ego.

Keep the original forward() and the official sampler. The different rollouts
will see different observations after feedback. Within *each* observed frame
the counterfactuals below share the same proposal, context and valid mask.
"""
from __future__ import annotations

import hashlib
import math

import torch

from score_function.model.refined_planner import ScoreRefinedPlanner
from scripts.ablation_1214 import native


def tensor_digest(tensor):
    cpu = tensor.detach().contiguous().cpu()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


class MatchedRefiner(ScoreRefinedPlanner):
    """Independent evaluation-only wrapper, never changes the default refiner."""

    def __init__(self, source, variant):
        if variant not in ("k0", "ours", *native.VARIANTS):
            raise ValueError(f"Unknown matched arm {variant}")
        if (source.steps != (0 if variant == "k0" else 20)
                or source.gamma != 0.1 or source.sigma != 0.1
                or source.heading_projection is not True or source.speed_horizon_steps != 10
                or source.speed_gate_mode != "all" or source.near_horizon_ramp_steps
                or source.min_progress_ratio or getattr(source.score_branch, "uses_neighbor_future", False)):
            raise ValueError("Unmatched K, MDI, gate, projection or score model")
        # Even for the K0 driver we compute the other candidates for verification.
        # No counterfactual trajectory or neighbor is passed to the controller.
        super().__init__(source.base_model, source.score_branch, source.normalizer,
                         sigma=0.1, gamma=0.1, steps=20, heading_projection=True,
                         min_speed_mps=0.0 if variant == "k0" else source.min_speed_mps,
                         speed_horizon_steps=10,
                         speed_gate_mode="all")
        self.variant = variant
        self.schedule = native.get_schedule(self.base_model)

    @torch.no_grad()
    def refine_prediction(self, inputs, encoding, output, record_trace=False):
        joint = output["prediction"]
        if joint.shape[0] != 1 or record_trace:
            raise ValueError("Expected one untampered joint DP sample per nuPlan frame")
        valid = native.valid_neighbor_mask(inputs, joint)
        num = int(valid.sum().item())
        sample_hash, mask_hash = tensor_digest(joint), tensor_digest(valid)
        ours = super().refine_prediction(inputs, encoding, output, record_trace=False)
        standalone = self.last_refinement_trace
        gated = bool(standalone["speed_gated"])
        candidates = {"k0": output, "ours": ours}
        base = dict(ego_xy_m=0.0, valid_neighbors=num, neighbor_xy_m=0.0 if num else None,
                    completed_steps=0, speed_gated=False)
        ego_delta = torch.linalg.vector_norm(
            ours["prediction"][:, 0, :, :2] - joint[:, 0, :, :2], dim=-1
        ).mean().item()
        traces = {"k0": base, "ours": dict(base, speed_gated=gated, ego_xy_m=ego_delta,
                                           completed_steps=standalone["completed_steps"])}
        first = []
        for arm in native.VARIANTS:
            pred, trace = native.refine_native(
                self.base_model, self.normalizer, inputs, encoding, joint, arm, self.schedule,
                steps=self.steps, gamma=self.gamma, min_speed_mps=self.min_speed_mps,
                return_first=True)
            if (trace["speed_gated"] != gated or trace["valid_neighbors"] != num
                    or trace["completed_steps"] != standalone["completed_steps"]):
                raise ValueError("Gate, mask or step mismatch across matched candidates")
            first.append(trace.pop("first_ego_norm"))
            candidates[arm] = dict(output, prediction=pred)
            traces[arm] = trace
        if (tensor_digest(joint) != sample_hash
                or tensor_digest(native.valid_neighbor_mask(inputs, joint)) != mask_hash):
            raise RuntimeError("A refinement mutated the original proposal or mask")
        error = None
        if not gated:
            error = (first[0] - first[1]).abs().max().item()
            if not math.isfinite(error) or error > 1e-6:
                raise ValueError(f"Matched step-1 ego mismatch: {error}")
        self.last_refinement_trace = dict(
            traces[self.variant], sample_sha256=sample_hash, mask_sha256=mask_hash,
            step1_error=error, schedule=self.schedule,
        )
        return candidates[self.variant]
