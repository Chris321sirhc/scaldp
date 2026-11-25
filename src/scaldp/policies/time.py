"""Scope: Sinusoidal and learned Fourier time features; FourierTimeCoder inherits
torch.nn.Module registration and composes its own learned projection.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: (B,) steps to (B,time_dim).
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: nn.Linear constructors consume the global torch stream in historical order; forward draws nothing.
Gradients: Forward retains gradients; hl_gauss targets use caller detach policy.
State identity: Historical attribute names, constructor order and buffer names remain unchanged.
Configuration: Existing widths, layers, activation, time and support options.
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(step: torch.Tensor, dim: int = 32) -> torch.Tensor:
    step = step.float().reshape(-1, 1)
    half = dim // 2
    frequencies = torch.exp(
        torch.arange(half, device=step.device, dtype=step.dtype)
        * (-math.log(10_000.0) / max(half - 1, 1))
    )
    angles = step * frequencies.reshape(1, -1)
    embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return F.pad(embedding, (0, dim - embedding.shape[-1]))


class FourierTimeCoder(nn.Module):
    """Reference learnable-phase Fourier features projected to 16 dimensions."""

    def __init__(self, num_time_hid: int = 32, num_time_out: int = 16) -> None:
        super().__init__()
        self.timestep_phase = nn.Parameter(torch.zeros(1, num_time_hid))
        self.register_buffer(
            "timestep_coeff", torch.linspace(0.1, 100, num_time_hid).unsqueeze(0)
        )
        self.mlp = nn.Sequential(
            nn.Linear(num_time_hid * 2, num_time_hid),
            nn.GELU(),
            nn.Linear(num_time_hid, num_time_out),
        )

    def forward(self, step: torch.Tensor) -> torch.Tensor:
        step = step.reshape(-1, 1).to(dtype=self.timestep_coeff.dtype)
        angles = self.timestep_coeff * step + self.timestep_phase
        return self.mlp(torch.cat((angles.sin(), angles.cos()), dim=-1))


__all__ = ["timestep_embedding", "FourierTimeCoder"]
