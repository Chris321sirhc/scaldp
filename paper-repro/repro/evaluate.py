"""The evaluation both arms are measured by.

Transcribed from `reppo_dime_rev_kl.py:464-520` (`ode_evaluate`). One episode per
env across every eval env, deterministic probability-flow ODE at score scaling
c = 1.0, accumulate reward until an env is done and then stop counting it, break
once every env is done.

Both arms call THIS, not merely a protocol that matches it, so a difference in the
measurement cannot masquerade as a difference in the policy.
"""

from __future__ import annotations

from typing import Callable

import torch

ODE_COEF = 1.0  # hyperparameters.ode_coefs: [1.0]


@torch.no_grad()
def evaluate(
    eval_envs,
    act: Callable[[torch.Tensor], torch.Tensor],
    normalize: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    """`act` takes NORMALIZED observations and returns deterministic actions."""
    num_envs = eval_envs.num_envs
    episode_returns = torch.zeros(num_envs, device=device)
    episode_lengths = torch.zeros(num_envs, device=device)
    done_masks = torch.zeros(num_envs, dtype=torch.bool, device=device)

    obs = eval_envs.reset()

    for _ in range(eval_envs.max_episode_steps):
        actions = act(normalize(obs))
        next_obs, rewards, dones, _, _ = eval_envs.step(actions)

        episode_returns = torch.where(~done_masks, episode_returns + rewards, episode_returns)
        episode_lengths = torch.where(~done_masks, episode_lengths + 1, episode_lengths)
        done_masks = torch.logical_or(done_masks, dones.bool())
        if done_masks.all():
            break
        obs = next_obs

    return {
        "episode_return_ode_100": episode_returns.mean().item(),
        "episode_length": episode_lengths.mean().item(),
        "num_episodes": int(num_envs),
        "sampler": "ode",
        "ode_coef": ODE_COEF,
    }
