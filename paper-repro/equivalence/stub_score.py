"""A deterministic score function both actors share.

The two score networks cannot be weight-matched. Ours concatenates a fixed 32-dim
sinusoidal time embedding and runs three hidden layers; the reference projects a
learnable Fourier embedding down to 16 dims through a 2-layer MLP and runs two
hidden layers (register entries B4 and B5). Different shapes, different parameter
counts, no transfer possible.

That is fine, and arguably better. What P4a tests is the integrator maths -- the
transition mean, the KL accumulation, the entropy bound, the squashing, the actor
loss -- and injecting one shared score isolates exactly that from architecture.

The stub is a fixed linear map, differentiable, with no learned parameters:

    score(x, obs, step) = x @ Wx + obs @ Wo + step * b

Small coefficients keep the chain in a sane range over 8 steps.
"""

from __future__ import annotations

import torch
from torch import nn


class StubScore(nn.Module):
    """Shared deterministic score. Same weights for both sides, seeded once."""

    def __init__(self, observation_dim: int, action_dim: int, seed: int = 1234) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("w_action", torch.randn(action_dim, action_dim, generator=generator) * 0.1)
        self.register_buffer("w_obs", torch.randn(observation_dim, action_dim, generator=generator) * 0.1)
        self.register_buffer("bias", torch.randn(action_dim, generator=generator) * 0.05)

    def score(self, latent: torch.Tensor, observation: torch.Tensor, step: torch.Tensor | int) -> torch.Tensor:
        if not torch.is_tensor(step):
            step = torch.tensor(float(step), dtype=latent.dtype, device=latent.device)
        step = step.reshape(-1, 1).to(dtype=latent.dtype) if step.ndim else step.reshape(1, 1).to(dtype=latent.dtype)
        return latent @ self.w_action + observation @ self.w_obs + step * self.bias

    # Our DiffusionActor calls forward_score(latent, observation, step).
    def forward(self, latent: torch.Tensor, observation: torch.Tensor, step) -> torch.Tensor:
        return self.score(latent, observation, step)


class ReferenceStubAdapter(nn.Module):
    """The same stub behind the reference's argument order: fwd_model(x, obs, step)."""

    def __init__(self, stub: StubScore) -> None:
        super().__init__()
        self.stub = stub

    def forward(self, x: torch.Tensor, obs: torch.Tensor, step) -> torch.Tensor:
        return self.stub.score(x, obs, step)
