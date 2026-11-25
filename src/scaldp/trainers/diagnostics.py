"""Scope: Reward-component value heads compose independent torch MLPs and Adam optimizers.
Non-goals: No policy control, actor loss, policy critic updates or logger lifecycle.
Shapes: Critic observation/action batches (B,C)/(B,A); reward component targets (T,N).
Dtype/device: Heads and targets follow the requested torch device and existing float operations.
RNG: Fork constructor RNG and use a dedicated CPU generator at seed + GENERATOR_OFFSET.
Gradients: Fit only head parameters; sampled action gradients produce detached diagnostic metrics.
State identity: Keep head and optimizer keys; construction remains optional and disjoint from actor state.
Configuration: Existing diagnostic_value_heads toggle; fit/cadence constants stay unchanged.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

# Fit/eval constants. Deliberately not config keys: these are diagnostic-quality knobs,
# not training hyperparameters, and the heads must never look like a second critic to tune.
FIT_STEPS = 64
FIT_BATCH = 4096
GRAD_BATCH = 4096
HEAD_WIDTH = 256
# Offset that separates this module's generator stream from the trainer's
# per-environment generators (seed + index, index < num_envs).
GENERATOR_OFFSET = 7919


def _predict(
    head: nn.Sequential, observation: torch.Tensor, action: torch.Tensor
) -> torch.Tensor:
    """Head value for (observation, action): one input row, obs first then action."""
    return head(torch.cat([observation, action], dim=-1))


def _value_mlp(observation_dim: int, action_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(observation_dim + action_dim, HEAD_WIDTH),
        nn.SiLU(),
        nn.Linear(HEAD_WIDTH, HEAD_WIDTH),
        nn.SiLU(),
        nn.Linear(HEAD_WIDTH, 1),
    )


class DiagnosticValueHeads:
    """One head fit to the task return, one to the teacher-penalty return."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        learning_rate: float,
        seed: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        # Fork the RNG: default PyTorch init draws from the global generator, and the
        # policy path's weight stream must not move by one draw because diagnostics
        # were switched on.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + GENERATOR_OFFSET)
            self.task_head = _value_mlp(observation_dim, action_dim).to(self.device)
            self.penalty_head = _value_mlp(observation_dim, action_dim).to(self.device)
        self.task_optimizer = torch.optim.Adam(
            self.task_head.parameters(), lr=learning_rate
        )
        self.penalty_optimizer = torch.optim.Adam(
            self.penalty_head.parameters(), lr=learning_rate
        )
        self.generator = torch.Generator(device="cpu").manual_seed(
            seed + GENERATOR_OFFSET
        )

    def component_returns(
        self,
        task_rewards: torch.Tensor,
        penalty_rewards: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        gamma: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Horizon-truncated Monte-Carlo return of each component over one rollout.

        No bootstrap at the rollout boundary; the continuation is zeroed where the
        episode terminated or truncated. Diagnostic targets, not critic targets.
        """
        steps, num_envs = task_rewards.shape
        task_following = torch.zeros(
            num_envs, device=task_rewards.device, dtype=task_rewards.dtype
        )
        penalty_following = torch.zeros(
            num_envs, device=task_rewards.device, dtype=task_rewards.dtype
        )
        task_returns = torch.empty_like(task_rewards)
        penalty_returns = torch.empty_like(penalty_rewards)
        for step in reversed(range(steps)):
            ended = terminated[step] | truncated[step]
            task_following = torch.where(
                ended, torch.zeros_like(task_following), task_following
            )
            penalty_following = torch.where(
                ended, torch.zeros_like(penalty_following), penalty_following
            )
            task_returns[step] = task_rewards[step] + gamma * task_following
            penalty_returns[step] = penalty_rewards[step] + gamma * penalty_following
            task_following = task_returns[step]
            penalty_following = penalty_returns[step]
        return task_returns, penalty_returns

    def _sample_indices(self, total: int, batch: int) -> torch.Tensor:
        # CPU generator, then moved: keeps every random draw off the global stream and
        # works identically on CPU and CUDA devices.
        if total <= batch:
            return torch.arange(total)
        return torch.randperm(total, generator=self.generator)[:batch].to(self.device)

    def fit(
        self,
        storage,
        task_returns: torch.Tensor,
        penalty_returns: torch.Tensor,
        steps: int = FIT_STEPS,
        batch: int = FIT_BATCH,
    ) -> tuple[float, float]:
        """One diagnostic fit cycle over the finished rollout; returns the PRE-fit MSE.

        The pre-fit mean squared error is how far each head was from this rollout's
        component returns before being fit to them -- its tracking error, not a
        flattering post-fit residual.
        """
        obs = storage.critic_observations.flatten(0, 1)
        actions = storage.actions.flatten(0, 1)
        task_target = task_returns.flatten()
        penalty_target = penalty_returns.flatten()
        total = obs.shape[0]

        with torch.no_grad():
            pre_fit_indices = self._sample_indices(total, batch).to(self.device)
            task_mse = float(
                (
                    _predict(
                        self.task_head, obs[pre_fit_indices], actions[pre_fit_indices]
                    ).squeeze(-1)
                    - task_target[pre_fit_indices]
                )
                .square()
                .mean()
            )
            penalty_mse = float(
                (
                    _predict(
                        self.penalty_head,
                        obs[pre_fit_indices],
                        actions[pre_fit_indices],
                    ).squeeze(-1)
                    - penalty_target[pre_fit_indices]
                )
                .square()
                .mean()
            )
        for _ in range(steps):
            indices = self._sample_indices(total, batch).to(self.device)
            sampled_obs = obs[indices]
            sampled_actions = actions[indices]
            task_loss = (
                (
                    _predict(self.task_head, sampled_obs, sampled_actions).squeeze(-1)
                    - task_target[indices]
                )
                .square()
                .mean()
            )
            penalty_loss = (
                (
                    _predict(self.penalty_head, sampled_obs, sampled_actions).squeeze(
                        -1
                    )
                    - penalty_target[indices]
                )
                .square()
                .mean()
            )
            self.task_optimizer.zero_grad(set_to_none=True)
            task_loss.backward()
            self.task_optimizer.step()
            self.penalty_optimizer.zero_grad(set_to_none=True)
            penalty_loss.backward()
            self.penalty_optimizer.step()
        return task_mse, penalty_mse

    def action_grad_metrics(self, storage, batch: int = GRAD_BATCH) -> dict[str, float]:
        """Per-state action-gradient norms of both heads, and their cosine, at one state batch.

        The gradient is taken w.r.t. the ACTION input (a leaf), so no head parameter and
        no policy parameter is touched. Norms are the batch mean of per-state L2 norms;
        the cosine is the batch mean of per-state cosines between the two action
        gradients, skipping states where either gradient is exactly zero; NaN when no
        such state exists (missing coverage, never zero).
        """
        obs = storage.critic_observations.flatten(0, 1)
        actions = storage.actions.flatten(0, 1)
        indices = self._sample_indices(obs.shape[0], batch).to(self.device)
        sampled_obs = obs[indices]
        sampled_actions = actions[indices].clone().requires_grad_(True)
        task_values = (
            _predict(self.task_head, sampled_obs, sampled_actions).squeeze(-1).sum()
        )
        (task_grad,) = torch.autograd.grad(task_values, sampled_actions)
        penalty_actions = actions[indices].clone().requires_grad_(True)
        penalty_values = (
            _predict(self.penalty_head, sampled_obs, penalty_actions).squeeze(-1).sum()
        )
        (penalty_grad,) = torch.autograd.grad(penalty_values, penalty_actions)
        task_norm = task_grad.norm(dim=-1)
        penalty_norm = penalty_grad.norm(dim=-1)
        dot = (task_grad * penalty_grad).sum(dim=-1)
        denominator = task_norm * penalty_norm
        cosine = torch.where(
            denominator > 0.0,
            dot / denominator.clamp_min(torch.finfo(task_grad.dtype).tiny),
            torch.full_like(dot, float("nan")),
        )
        finite_cosine = cosine[~cosine.isnan()]
        mean_cosine = (
            float(finite_cosine.mean()) if finite_cosine.numel() > 0 else float("nan")
        )
        return {
            "diag_action_grad_norm_task": float(task_norm.mean()),
            "diag_action_grad_norm_teacher_penalty": float(penalty_norm.mean()),
            "diag_action_grad_cosine_task_vs_teacher_penalty": mean_cosine,
        }

    def state_dict(self) -> dict:
        return {
            "task_head": copy.deepcopy(self.task_head.state_dict()),
            "penalty_head": copy.deepcopy(self.penalty_head.state_dict()),
            "task_optimizer": copy.deepcopy(self.task_optimizer.state_dict()),
            "penalty_optimizer": copy.deepcopy(self.penalty_optimizer.state_dict()),
        }

    def load_state_dict(self, state: dict) -> None:
        self.task_head.load_state_dict(state["task_head"])
        self.penalty_head.load_state_dict(state["penalty_head"])
        self.task_optimizer.load_state_dict(state["task_optimizer"])
        self.penalty_optimizer.load_state_dict(state["penalty_optimizer"])


__all__ = ["DiagnosticValueHeads"]
