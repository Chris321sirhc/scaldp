"""Scope: Detached soft TD(lambda) targets compose actor, critic, storage and observations.depth_transport.
Non-goals: No constructor selection, optimizer steps, normalization updates or checkpoint handling.
Shapes: Flat next observations (T*N,O/C); depth packs one (N,5093) step at a time; returns (T,N).
Dtype/device: Preserve storage dtype/device and historical float mask arithmetic.
RNG: Draw one next-action chain per flat rollout or depth step from the existing actor RNG.
Gradients: Entire target pass runs under no_grad; temperature and next-Q shaping detach.
State identity: Fill existing next_features/returns columns; add no parameters or persistent buffers.
Configuration: Existing gamma and gae_lambda; storage transport determines depth batching.
"""

import torch
from scaldp.observations.depth_transport import pack_depth


@torch.no_grad()
def compute_soft_rollout_targets(components, training):
    """Draw and consume one detached next-action for the soft critic target."""
    actor, critic, storage = components.actor, components.critic, components.storage
    if storage.window_transport is not None:
        # PF3: next windows are rebuilt from the frame-once rows. Each is
        # the window the acting call at t+1 sees: centred at t+1, and at
        # every done step a fresh repeat_first on the post-reset frame
        # (PF3-fix ruling), pairing with the post-reset critic row exactly
        # like the legacy path.
        actions, log_pis, q_values = [], [], []
        rows = torch.arange(storage.num_envs, device=storage.device)
        for step in range(storage.rollout_steps):
            next_window = storage.windows(
                rows + step * storage.num_envs, next_step=True
            )
            next_critic = storage.next_critic_observations[step]
            action, log_pi = actor.sample_with_log_prob(next_window, sampler="sde")
            q_value = critic(next_critic, action)
            actions.append(action)
            log_pis.append(log_pi)
            q_values.append(q_value)
            if storage.next_features is not None:
                storage.next_features[step].copy_(critic.features(next_critic, action))
        next_action, next_log_pi, next_q = map(
            torch.stack, (actions, log_pis, q_values)
        )
        shaped_rewards = (
            storage.rewards
            - training["gamma"] * actor.temperature().detach() * next_log_pi
        )
        storage.compute_soft_returns(
            shaped_rewards, next_q.detach(), training["gamma"], training["gae_lambda"]
        )
        return next_action, next_log_pi, next_q
    if storage.transport is not None:
        actions, log_pis, q_values = [], [], []
        for step in range(storage.rollout_steps):
            next_actor = pack_depth(
                storage.next_actor_observations[step],
                storage.next_camera_observations[step],
            )
            next_critic = storage.next_critic_observations[step]
            action, log_pi = actor.sample_with_log_prob(next_actor, sampler="sde")
            q_value = critic(next_critic, action)
            actions.append(action)
            log_pis.append(log_pi)
            q_values.append(q_value)
            if storage.next_features is not None:
                storage.next_features[step].copy_(critic.features(next_critic, action))
        next_action, next_log_pi, next_q = map(
            torch.stack, (actions, log_pis, q_values)
        )
        shaped_rewards = (
            storage.rewards
            - training["gamma"] * actor.temperature().detach() * next_log_pi
        )
        storage.compute_soft_returns(
            shaped_rewards, next_q.detach(), training["gamma"], training["gae_lambda"]
        )
        return next_action, next_log_pi, next_q
    next_actor = storage.next_actor_observations.flatten(0, 1)
    next_critic = storage.next_critic_observations.flatten(0, 1)
    next_action, next_log_pi = actor.sample_with_log_prob(next_actor, sampler="sde")
    next_q = critic(next_critic, next_action).reshape(
        storage.rollout_steps, storage.num_envs
    )
    if storage.next_features is not None:
        storage.next_features.copy_(
            critic.features(next_critic, next_action).reshape(
                storage.rollout_steps, storage.num_envs, -1
            )
        )
    shaped_rewards = storage.rewards - training[
        "gamma"
    ] * actor.temperature().detach() * next_log_pi.reshape(
        storage.rollout_steps, storage.num_envs
    )
    storage.compute_soft_returns(
        shaped_rewards,
        next_q.detach(),
        training["gamma"],
        training["gae_lambda"],
    )
    return next_action, next_log_pi, next_q


__all__ = ["compute_soft_rollout_targets"]
