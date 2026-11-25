"""Scope: Categorical action-value support, targets and auxiliary loss; composes
mlp.py and inherits torch.nn.Module registration.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Observation (B,O), action (B,A) to Q (B,) or logits (B,atoms).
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
from scaldp.policies.mlp import _mlp


def hl_gauss(
    values: torch.Tensor, v_min: float, v_max: float, atoms: int
) -> torch.Tensor:
    """Return the reference histogram-loss Gaussian target distribution."""
    values = torch.clip(values, v_min, v_max)
    bin_width = (v_max - v_min) / (atoms - 1)
    sigma = bin_width * 0.75
    edges = torch.linspace(
        v_min - bin_width / 2,
        v_max + bin_width / 2,
        atoms + 1,
        device=values.device,
    )
    cdf = torch.erf((edges.unsqueeze(0) - values) / (math.sqrt(2.0) * sigma + 1e-6))
    normalizer = cdf[..., -1] - cdf[..., 0]
    probabilities = cdf[..., 1:] - cdf[..., :-1]
    return (probabilities / (normalizer.unsqueeze(-1) + 1e-6)).reshape(
        *values.shape[:-1], atoms
    )


class DistributionalCritic(nn.Module):
    """Action-value critic with categorical support and an auxiliary feature predictor."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        width: int = 512,
        atoms: int = 151,
        support: tuple[float, float] = (-60.0, 80.0),
        feature_dim: int = 256,
        *,
        legacy: bool = False,
        target_mode: str = "pdf_centres",
        zero_dist_prior: bool = False,
    ) -> None:
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.atoms = atoms
        self.v_min, self.v_max = map(float, support)
        if target_mode not in {"pdf_centres", "hl_gauss"}:
            raise ValueError(f"unknown target_mode {target_mode!r}")
        self.target_mode = target_mode
        self.zero_dist_prior = zero_dist_prior
        if zero_dist_prior:
            self.zero_dist = nn.Parameter(
                hl_gauss(torch.zeros(1), self.v_min, self.v_max, atoms)
            )
        if legacy:
            self.encoder = _mlp(observation_dim + action_dim, feature_dim, width, 2)
            self.value_head = nn.Linear(feature_dim, atoms)
            self.auxiliary_predictor = _mlp(feature_dim, feature_dim, width, 1)
        else:
            self.encoder = _mlp(
                observation_dim + action_dim, feature_dim, width, 1, norm=nn.RMSNorm
            )
            self.value_head = _mlp(
                feature_dim, atoms, width, 1, norm=nn.RMSNorm, input_activation=True
            )
            self.auxiliary_predictor = _mlp(
                feature_dim,
                feature_dim,
                width,
                1,
                norm=nn.RMSNorm,
                input_activation=True,
            )
        self.register_buffer("support", torch.linspace(self.v_min, self.v_max, atoms))

    def features(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat((observation, action), dim=-1))

    def logits(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        logits = self.value_head(self.features(observation, action))
        if self.zero_dist_prior:
            logits = logits + 40.9 * self.zero_dist
        return logits

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        probabilities = self.logits(observation, action).softmax(dim=-1)
        return (probabilities * self.support).sum(dim=-1)

    def target_distribution(
        self, target: torch.Tensor, sigma: float | None = None
    ) -> torch.Tensor:
        target = target.reshape(-1, 1)
        if self.target_mode == "hl_gauss":
            return hl_gauss(target, self.v_min, self.v_max, self.atoms)
        spacing = (self.v_max - self.v_min) / (self.atoms - 1)
        sigma = spacing if sigma is None else sigma
        weights = torch.exp(
            -0.5 * ((self.support.reshape(1, -1) - target) / sigma).square()
        )
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def loss(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        labels = self.target_distribution(target)
        per_row = -(labels * self.logits(observation, action).log_softmax(dim=-1)).sum(
            dim=-1
        )
        return per_row.mean() if mask is None else (mask * per_row).mean()

    def auxiliary_loss(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        next_observation: torch.Tensor | None,
        next_action: torch.Tensor | None,
        *,
        mask: torch.Tensor | None = None,
        target_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prediction = self.auxiliary_predictor(self.features(observation, action))
        with torch.no_grad():
            if target_features is None:
                if next_observation is None or next_action is None:
                    raise ValueError(
                        "auxiliary target needs target_features or (next_observation, next_action)"
                    )
                target_features = self.features(next_observation, next_action)
        per_row = F.mse_loss(prediction, target_features, reduction="none").mean(dim=-1)
        return per_row.mean() if mask is None else (mask * per_row).mean()

    def boundary_fraction(self, targets: torch.Tensor) -> float:
        hits = (targets <= self.v_min) | (targets >= self.v_max)
        return float(hits.float().mean().item())


__all__ = ["hl_gauss", "DistributionalCritic"]
