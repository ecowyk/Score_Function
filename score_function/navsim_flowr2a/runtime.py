"""Apply the portable FlowR2A-conditioned score to an archived NAVSIM K0."""

from __future__ import annotations

import numpy as np
import torch

from score_function.navsim_dd.runtime import NavsimRefiner

from .model import FlowR2AScore

CHECKPOINT_FORMAT = "navsim-flowr2a-score-v1"


class FlowR2ARefiner(NavsimRefiner):
    """Same fixed-scale normalized update and physical yaw projection as DD."""

    @classmethod
    def from_checkpoint(cls, path, device):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"Expected a portable {CHECKPOINT_FORMAT} checkpoint")
        model = FlowR2AScore(saved["model"])
        model.load_state_dict(saved["state_dict"], strict=True)
        refiner = cls(
            model, saved["normalizer"], saved["sigma"], saved["gamma"], saved["conditioner_identity"], device
        )
        refiner.training_signature = saved["training_signature"]
        refiner.weight_kind = saved["weight_kind"]
        refiner.epoch = saved["epoch"]
        return refiner

    @torch.no_grad()
    def refine(self, poses, scene, ego, k=20):
        """Single scene, numpy poses [8,3] in metres and radians, preserving input precision."""
        poses = np.asarray(poses)
        if poses.shape != (8, 3) or poses.dtype.kind != "f" or not np.isfinite(poses).all():
            raise ValueError("Expected finite floating-point NAVSIM poses [8,3]")
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        if k == 0 or self.gamma == 0:
            return poses.copy()
        raw, context, status = (torch.tensor(x)[None] for x in (poses, scene, ego))
        refined = super().refine(raw, context, status, steps=k)
        return refined[0].cpu().numpy()
