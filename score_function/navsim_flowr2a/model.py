"""R2m score branch with two frozen input modalities, 64 BEV tokens and ego."""

from __future__ import annotations

import torch
from torch import nn

from score_function.model.score_branch import ScoreFunctionBranch

ARCHITECTURE = "flowr2a_scene_score"


class FlowR2AScore(nn.Module):
    parameterization = "score"
    uses_neighbor_future = False

    def __init__(self, config):
        super().__init__()
        settings = dict(config)
        if settings.pop("architecture", None) != ARCHITECTURE:
            raise ValueError(f"Expected architecture={ARCHITECTURE}")
        if settings.get("parameterization") != "score" or settings.get("neighbor_future"):
            raise ValueError("FlowR2A requires an ego-only direct score")
        if (settings["future_len"], settings["input_dim"], settings["context_dim"]) != (8, 4, 256):
            raise ValueError("Expected 8 poses, 4 state channels and 256-wide tokens")
        self.modality_embedding = nn.Parameter(torch.zeros(2, 256))
        self.score = ScoreFunctionBranch(**settings)

    def prepare_condition(self, scene, ego):
        if scene.ndim != 3 or scene.shape[1:] != (64, 256) or ego.shape != (len(scene), 256):
            raise ValueError("Expected FlowR2A scene [B,64,256] and ego [B,256]")
        context = torch.cat(
            (scene + self.modality_embedding[0], ego[:, None] + self.modality_embedding[1]), dim=1
        )
        # R2m also adds the untagged ego embedding to each trajectory waypoint.
        return context, ego

    def forward(self, noisy, scene, ego):
        return self.score(noisy, *self.prepare_condition(scene, ego))
