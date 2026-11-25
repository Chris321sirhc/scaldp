"""Scope: Retained DPPO learner; composes diffusion policy and shared checkpoint io.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

import copy
from typing import Any

import torch

from scaldp.checkpoints.io import (
    capture_rng_state,
    restore_rng_state,
)
from scaldp.policies.diffusion import DiffusionActor, DiffusionTrace
from scaldp.observations.normalizer import EmpiricalNormalizer


class DiffusionPPO:
    """DPPO update core with one log-probability entry per denoising step."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        diffusion_steps: int = 5,
        clip_ratio: float = 0.2,
        device: str = "cpu",
        resolved_config: dict[str, Any] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.actor = DiffusionActor(
            observation_dim, action_dim, steps=diffusion_steps
        ).to(self.device)
        self.old_actor = self.actor.reference_copy().to(self.device)
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(observation_dim, 256),
            torch.nn.SiLU(),
            torch.nn.Linear(256, 1),
        ).to(self.device)
        self.actor_normalizer = EmpiricalNormalizer(observation_dim).to(self.device)
        self.critic_normalizer = EmpiricalNormalizer(observation_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=learning_rate
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
        self.clip_ratio = clip_ratio
        self.iteration = 0
        self.global_transitions = 0
        self.resolved_config = copy.deepcopy(resolved_config or {})

    @torch.no_grad()
    def collect(self, observation: torch.Tensor) -> tuple[torch.Tensor, DiffusionTrace]:
        self.actor_normalizer.update(observation)
        self.critic_normalizer.update(observation)
        normalized = self.actor_normalizer(observation)
        action, trace = self.old_actor.sample(
            normalized, sampler="sde", return_trace=True
        )
        if trace.log_prob_steps.shape[1] != self.old_actor.steps:
            raise RuntimeError(
                "DPPO must append exactly one log probability per denoising step"
            )
        return action, trace

    def log_prob(
        self, observation: torch.Tensor, trace: DiffusionTrace
    ) -> torch.Tensor:
        observation = self.actor_normalizer(observation)
        terms = [
            self.actor.transition_log_prob(
                trace.latents[step + 1].detach(),
                trace.latents[step].detach(),
                observation,
                step,
            )
            for step in range(self.actor.steps)
        ]
        if len(terms) != self.actor.steps:
            raise RuntimeError("duplicated or missing denoising-step log probability")
        return torch.stack(terms, dim=1)

    def loss(
        self,
        observation: torch.Tensor,
        trace: DiffusionTrace,
        advantage: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        old_log_prob = trace.log_prob_steps.detach().sum(dim=1)
        new_log_prob = self.log_prob(observation, trace).sum(dim=1)
        ratio = (new_log_prob - old_log_prob).exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError("non-finite DPPO ratio")
        unclipped = ratio * advantage
        clipped = ratio.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantage
        return -torch.minimum(unclipped, clipped).mean(), ratio

    def update(
        self, observation: torch.Tensor, trace: DiffusionTrace, advantage: torch.Tensor
    ) -> dict[str, float]:
        loss, ratio = self.loss(observation, trace, advantage)
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()
        value = self.critic(self.critic_normalizer(observation)).squeeze(-1)
        critic_loss = torch.nn.functional.mse_loss(value, advantage.detach())
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()
        self.old_actor.load_state_dict(self.actor.state_dict())
        self.iteration += 1
        self.global_transitions += observation.shape[0]
        return {
            "loss": float(loss.detach()),
            "critic_loss": float(critic_loss.detach()),
            "ratio_mean": float(ratio.mean().detach()),
        }

    @staticmethod
    def should_evaluate(iteration: int, interval: int) -> bool:
        return interval > 0 and iteration % interval == 0

    def checkpoint_payload(
        self, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {
            "format_version": 1,
            "algorithm": "dppo",
            "actor": self.actor.state_dict(),
            "reference_actor": self.old_actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_normalizer": self.actor_normalizer.state_dict(),
            "critic_normalizer": self.critic_normalizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "global_transitions": self.global_transitions,
            "iteration": self.iteration,
            "rng": capture_rng_state(),
            "resolved_config": copy.deepcopy(self.resolved_config),
            "metadata": copy.deepcopy(metadata or {}),
        }

    def load_checkpoint_payload(
        self, payload: dict[str, Any], restore_rng: bool = True
    ) -> None:
        self.actor.load_state_dict(payload["actor"])
        self.old_actor.load_state_dict(payload["reference_actor"])
        self.critic.load_state_dict(payload["critic"])
        self.actor_normalizer.load_state_dict(payload["actor_normalizer"])
        self.critic_normalizer.load_state_dict(payload["critic_normalizer"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.scaler.load_state_dict(payload["scaler"])
        self.global_transitions = int(payload["global_transitions"])
        self.iteration = int(payload["iteration"])
        if restore_rng:
            restore_rng_state(payload["rng"])


__all__ = ["DiffusionPPO"]
