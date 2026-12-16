"""Residual convolutions along trajectory time."""

from __future__ import annotations

import torch
from torch import nn


def flowdrive_conv_flags():
    # torch 2.0: passing just deterministic=False would also disable cuDNN.
    # Keep these Score convolutions in FP32, even if native cuDNN allows TF32.
    return torch.backends.cudnn.flags(enabled=True, benchmark=False, benchmark_limit=None,
                                      deterministic=False, allow_tf32=False)


class TemporalResidualBlock(nn.Module):
    """Two noncausal, same-length convolutions along candidate trajectory time."""

    def __init__(self, dim: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        if dim < 1 or dilation < 1:
            raise ValueError("dim and dilation must be positive")
        self.dilation = int(dilation)
        self.flowdrive_fast_dilated = False
        self.norm = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(dim, dim, 3, dilation=dilation, padding=dilation)
        self.activation = nn.GELU()
        self.conv2 = nn.Conv1d(dim, dim, 3, dilation=dilation, padding=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = self.norm(tokens).transpose(1, 2)
        if self.flowdrive_fast_dilated and self.dilation > 1 and residual.is_cuda and not self.training:
            # One nuPlan simulation runs at a time in each Ray worker process.
            with flowdrive_conv_flags():
                residual = self.conv2(self.activation(self.conv1(residual)))
        else:
            residual = self.conv2(self.activation(self.conv1(residual)))
        return tokens + self.dropout(residual.transpose(1, 2))
