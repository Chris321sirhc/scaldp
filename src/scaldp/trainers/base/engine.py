"""Scope: Shared rollout/update engine receives Components; inherits no trainer behavior. Composes checkpoints.base for persistence.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Collection columns detach; diagnostic metrics detach; update terms stay attached.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""

from __future__ import annotations

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM
from scaldp.observations.depth_encoder_ids import ENCODER_V1
from scaldp.trainers.storage.depth import (
    DepthGuidedRolloutStorage,
    DepthRolloutStorage,
    DepthRoutedGuidedRolloutStorage,
    WindowDepthRolloutStorage,
)
from scaldp.checkpoints.contracts import config_depth_encoder_kind

import copy
import math
from typing import Any, ClassVar

import torch

from scaldp.checkpoints import base as base_checkpoint
from dataclasses import replace
from scaldp.trainers.interfaces import Components
from scaldp.trainers.targets import compute_soft_rollout_targets
from scaldp.trainers.assembly import check_eta_bounds_against_guard
from scaldp.policies.objective_diagnostics import TERM_GRAD_METRICS, TERM_VALUE_METRICS


def _finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"non-finite {name}")


class BaseTrainer:
    """Shared rollout/update/checkpoint lifecycle, configured through Components.

    Profiles supply identity/recipe constants only. Independent objective, storage
    and supervision axes compose in assembly; no concrete methods are overridable hooks.
    """

    ACTOR_KIND = "diffusion"
    OBJECTIVE_PROFILE = "reverse"

    PROFILE_NAME: ClassVar[str]
    FORMAT_VERSION: ClassVar[int]
    KL_METRIC: ClassVar[str]
    KL_MAX_METRIC: ClassVar[str]

    def __init__(
        self,
        config: dict[str, Any],
        num_envs: int,
        device: str | torch.device,
        *,
        components: Components | None = None,
    ) -> None:
        self.config = copy.deepcopy(config)
        self.device = torch.device(device)
        if components is None:
            from scaldp.trainers.assembly import assemble_components

            components = assemble_components(
                config,
                num_envs,
                self.device,
                format_version=self.FORMAT_VERSION,
                actor_kind=self.ACTOR_KIND,
                objective_profile=self.OBJECTIVE_PROFILE,
                resolved_config=self.config,
            )
        self.components = components
        self.window_layout = getattr(self.storage, "layout", None)
        self.window_carry = getattr(self.storage, "carry", None)
        self._collection_second_cache: dict = {}
        self.diagnostic_value_heads_enabled = bool(
            config["training"].get("diagnostic_value_heads", False)
        )
        self.num_envs = num_envs
        self.global_transitions = 0
        self.iteration = 0
        self.support_restarts = 0
        self.per_environment_generators = [
            torch.Generator(device="cpu").manual_seed(config["seed"] + i)
            for i in range(num_envs)
        ]
        # Set by load_checkpoint_payload when the resume's action-bounds box differs
        # from, or is not recorded by, the payload (decision T32). None means "no
        # note": either nothing was loaded yet or the boxes agree.
        self.action_bounds_note: dict[str, Any] | None = None

    @property
    def actor(self):
        return self.components.actor

    @actor.setter
    def actor(self, value):
        self.components = replace(self.components, actor=value)

    @property
    def reference_actor(self):
        return self.components.reference

    @reference_actor.setter
    def reference_actor(self, value):
        self.components = replace(self.components, reference=value)

    @property
    def critic(self):
        return self.components.critic

    @critic.setter
    def critic(self, value):
        self.components = replace(self.components, critic=value)

    @property
    def actor_normalizer(self):
        return self.components.actor_normalizer

    @actor_normalizer.setter
    def actor_normalizer(self, value):
        self.components = replace(self.components, actor_normalizer=value)

    @property
    def critic_normalizer(self):
        return self.components.critic_normalizer

    @critic_normalizer.setter
    def critic_normalizer(self, value):
        self.components = replace(self.components, critic_normalizer=value)

    @property
    def storage(self):
        return self.components.storage

    @storage.setter
    def storage(self, value):
        self.components = replace(self.components, storage=value)

    @property
    def objective(self):
        return self.components.objective

    @objective.setter
    def objective(self, value):
        self.components = replace(self.components, objective=value)

    @property
    def guided_kd(self):
        return self.components.supervision

    @guided_kd.setter
    def guided_kd(self, value):
        self.components = replace(self.components, supervision=value)

    @property
    def guided_settings(self):
        return self.components.supervision_settings

    @guided_settings.setter
    def guided_settings(self, value):
        self.components = replace(self.components, supervision_settings=value)

    @property
    def diagnostic_heads(self):
        return self.components.diagnostics

    @diagnostic_heads.setter
    def diagnostic_heads(self, value):
        self.components = replace(self.components, diagnostics=value)

    @property
    def actor_optimizer(self):
        return self.components.actor_optimizer

    @actor_optimizer.setter
    def actor_optimizer(self, value):
        self.components = replace(self.components, actor_optimizer=value)

    @property
    def critic_optimizer(self):
        return self.components.critic_optimizer

    @critic_optimizer.setter
    def critic_optimizer(self, value):
        self.components = replace(self.components, critic_optimizer=value)

    @property
    def scaler(self):
        return self.components.scaler

    @scaler.setter
    def scaler(self, value):
        self.components = replace(self.components, scaler=value)

    def _trajectory_loss(self, *args: Any, **kwargs: Any):
        """Historical tuple/extras adapter; new updates consume ObjectiveResult."""
        return self.objective.legacy(self.actor, *args, **kwargs)

    @torch.no_grad()
    def normalize_collection(
        self,
        actor_observation: torch.Tensor,
        critic_observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.actor_normalizer.update(actor_observation)
        self.critic_normalizer.update(critic_observation)
        return self.actor_normalizer(actor_observation), self.critic_normalizer(
            critic_observation
        )

    @torch.no_grad()
    def action_and_value(
        self,
        actor_observation: torch.Tensor,
        critic_observation: torch.Tensor,
        sampler: str = "sde",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Rollouts are collected from the current behavior actor. The reference
        # actor is only the detached trust-region target during the update.
        if self.window_layout is not None:
            actor_observation = self._collection_window(actor_observation)
        action = self.actor.sample(actor_observation, sampler=sampler)
        value = self.critic(critic_observation, action)
        _finite("actions", action)
        _finite("values", value)
        return action, value

    def add_transition(
        self,
        actor_observation: torch.Tensor,
        critic_observation: torch.Tensor,
        next_actor_observation: torch.Tensor,
        next_critic_observation: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        value: torch.Tensor,
        bootstrap_value: torch.Tensor | None,
        episode_length: torch.Tensor,
        *,
        reward_task: torch.Tensor | None = None,
        reward_penalty: torch.Tensor | None = None,
        guided_kd_columns: dict[str, torch.Tensor] | None = None,
    ) -> None:
        # Candidate A: the teacher columns exist exactly when the KD term does.
        if (guided_kd_columns is not None) != (
            getattr(self, "guided_kd", None) is not None
        ):
            raise RuntimeError(
                "guided_kd_columns are required at guided_distillation.lambda > 0 and "
                "refused otherwise"
            )
        # privfb PF3: the window storage takes the collection-time embedding of
        # this row, then the carry advances by one step with the done flags.
        window_extra: dict[str, torch.Tensor] = {}
        if self.window_layout is not None:
            if self.storage.cursor == 0:
                # PF3-fix N1: a new rollout starts, so no memo entry from the
                # previous rollout (or from before the last update) may hit.
                self._invalidate_collection_memo()
            with torch.no_grad():
                second = self._collection_second(actor_observation.detach())
            if self.storage.embeddings is not None:
                window_extra["camera_embeddings"] = second
        else:
            second = None
            if bootstrap_value is None:
                raise ValueError("bootstrap_value is required without window storage")
        # PF4a item 2: window mode passes None and the engine computes the soft
        # bootstrap once, below, after the carry advances. Legacy callers pass
        # their value and this is byte-identical to the old `.detach()`.
        bootstrap_column = (
            bootstrap_value.detach() if bootstrap_value is not None else None
        )
        # S-T-TERM-LOGGING step 4: the two reward component columns exist only when
        # the diagnostic value heads are on, and they are mandatory there. Silently
        # dropping components would fake a diagnostic; requiring them when off would
        # change every existing caller -- so: on = required, off = refused.
        if self.diagnostic_value_heads_enabled:
            if reward_task is None or reward_penalty is None:
                raise RuntimeError(
                    "diagnostic value heads require reward_task and reward_penalty "
                    "on every transition"
                )
            self.storage.add(
                actor_observations=actor_observation.detach(),
                critic_observations=critic_observation.detach(),
                next_actor_observations=next_actor_observation.detach(),
                next_critic_observations=next_critic_observation.detach(),
                actions=action.detach(),
                rewards=reward.detach(),
                terminated=terminated.detach(),
                truncated=truncated.detach(),
                values=value.detach(),
                bootstrap_values=bootstrap_column,
                episode_lengths=episode_length.detach(),
                reward_task=reward_task.detach(),
                reward_penalty=reward_penalty.detach(),
                **window_extra,
            )
        else:
            guided_columns = (
                {name: value.detach() for name, value in guided_kd_columns.items()}
                if guided_kd_columns is not None
                else {}
            )
            if reward_task is not None or reward_penalty is not None:
                raise RuntimeError(
                    "reward_task/reward_penalty were supplied but "
                    "training.diagnostic_value_heads is off; enabling the heads, not "
                    "dropping components, is the fix"
                )
            self.storage.add(
                actor_observations=actor_observation.detach(),
                critic_observations=critic_observation.detach(),
                next_actor_observations=next_actor_observation.detach(),
                next_critic_observations=next_critic_observation.detach(),
                actions=action.detach(),
                rewards=reward.detach(),
                terminated=terminated.detach(),
                truncated=truncated.detach(),
                values=value.detach(),
                bootstrap_values=bootstrap_column,
                episode_lengths=episode_length.detach(),
                **guided_columns,
                **window_extra,
            )
        if self.window_layout is not None:
            # The carry advances once per stored transition; a done at step t
            # moves that env's episode start to t+1.
            assert self.window_carry is not None and second is not None
            self.window_carry.push(
                actor_observation.detach()[:, :PROPRIO_DIM],
                second,
                (terminated | truncated).detach(),
                global_index=self.window_carry.newest_global + 1,
            )
            # PF3-fix B1 / PF4a item 2: the soft bootstrap is computed ONCE,
            # here, from the ADVANCED ring -- _collection_window on the
            # post-reset next row is exactly the window the acting call at t+1
            # will build (same code path, same carry state), so the bootstrap
            # window at t equals the acting window at t+1 -- repeat_first on the
            # post-reset frame at every done step, matching the legacy pair
            # semantics. The runner passes bootstrap_value=None in window mode
            # (no stale-window sample, no placeholder); legacy callers pass
            # their own value and never reach this branch.
            with torch.no_grad():
                next_window = self._collection_window(next_actor_observation.detach())
                next_action = self.actor.sample(next_window, sampler="sde")
                self.storage.bootstrap_values[self.storage.cursor - 1].copy_(
                    self.critic(next_critic_observation.detach(), next_action)
                )
            if (
                self.storage.embeddings is not None
                and self.storage.cursor == self.storage.rollout_steps
            ):
                # PF4a F1: keep the collection-time embedding of obs_T so a done
                # at t = T-1 can repeat the post-reset row through the past
                # rows. The B1 call above already computed it (memo hit).
                self.storage.set_final_next_embedding(
                    self._collection_second(next_actor_observation.detach())
                )

    def _compute_soft_rollout_targets(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Historical adapter to the detached target owner."""
        return compute_soft_rollout_targets(self.components, self.config["training"])

    def update(self) -> dict[str, float]:
        training = self.config["training"]
        # PF3-fix N1: the update changes the encoder weights, so every memoised
        # collection embedding is stale from here on.
        self._invalidate_collection_memo()
        # Source reverse soft TD(lambda): draw one independent next-state action
        # from the current behavior actor, and use that exact action for both the
        # detached log-pi shaping term and next-state Q. Alpha is the actor's one
        # entropy dual (detached for rollout targets), not a second mechanism.
        # These three were computed and dropped on the floor. `entropy_temperature` (alpha)
        # is the coefficient on entropy; until now we logged the coefficient and never the
        # quantity it controls, which is why alpha collapsing 200x in 48 iterations
        # (job 6600950) could not be diagnosed. mean_q is the reward half of the actor
        # objective, invisible next to `actor_loss` alone.
        _, next_log_pi, next_q = compute_soft_rollout_targets(self.components, training)
        with torch.no_grad():
            policy_entropy = float(-next_log_pi.mean())
            mean_q = float(next_q.mean())
        # W-0f 5.7, W-0g section 3: away from c=1 the trajectory log-prob carries
        # -sum_j log c_j, so `policy_entropy` gains +sum_j log c_j and every shaped
        # reward gains +gamma*alpha*sum_j log c_j per step (~+0.36/step at alpha=0.01
        # and a uniform s=3.5; the offset tracks alpha, so it drifts as the dual
        # moves). Report the offset instead of silently redefining `policy_entropy`;
        # `policy_entropy_unscaled` is the cross-arm-comparable one, and
        # return_target_* below are NOT cross-arm comparable once the box moves. `b`
        # is absent from all of this -- it shifts the action, not its density -- but
        # it still reaches the shaped reward through the action the critic scores.
        policy_entropy_bounds_offset = self.actor.bounds_log_det
        policy_entropy_unscaled = policy_entropy - policy_entropy_bounds_offset
        soft_reward_offset = (
            training["gamma"]
            * float(self.actor.temperature().detach())
            * self.actor.bounds_log_det
        )
        boundary_fraction = self.critic.boundary_fraction(self.storage.returns)
        # The critic's support is a fixed range and `boundary_fraction` only says whether
        # returns hit its EDGES. It cannot say the support is far too WIDE, which is the
        # failure we actually have: measured targets sit in roughly [-7, +2] against a
        # configured [-60, 80], so ~7 of 151 atoms carry signal and the value distribution
        # is coarse everywhere it matters. These three numbers make that visible per
        # iteration and let the support be sized from our own returns instead of inherited.
        # The archive logs the same quantities. Pure observation: detached, no graph.
        with torch.no_grad():
            returns = self.storage.returns
            metrics_returns = {
                "return_target_min": float(returns.min()),
                "return_target_max": float(returns.max()),
                "return_target_mean": float(returns.mean()),
            }
        metrics: dict[str, float] = {"critic_boundary_fraction": boundary_fraction}
        metrics.update(metrics_returns)
        metrics["policy_entropy"] = policy_entropy
        metrics["mean_q"] = mean_q
        metrics["policy_entropy_bounds_offset"] = policy_entropy_bounds_offset
        metrics["policy_entropy_unscaled"] = policy_entropy_unscaled
        metrics["soft_reward_offset"] = soft_reward_offset
        actor_total = critic_total = aux_total = kl_total = 0.0
        actor_reward_total = objective_entropy_total = 0.0
        kl_max = 0.0
        violation_total = alpha_last = beta_last = 0.0
        # H-E70: the Gaussian actor reports its live sigma extrema every
        # minibatch; the diffusion actor does not emit them and the keys stay
        # absent from its rows.
        sigma_min_last: float | None = None
        sigma_max_last: float | None = None
        # S-T-TERM-LOGGING: masked-term values accumulate every minibatch; the
        # gradient-norm pass runs at most once per update(), on the LAST minibatch
        # of an update whose iteration index hits the cadence
        # (`training.term_grad_norm_every`, 0 = off, the default). Last, not first:
        # with `polyak: 1.0` the reference equals the actor at the start of every
        # iteration, so the trajectory KL and its gradient are exactly zero on the
        # first minibatch and the KL-side diagnostics would read zero forever.
        term_totals = {name: 0.0 for name in TERM_VALUE_METRICS}
        grad_metrics: dict[str, float] = {}
        term_grad_norm_every = int(training.get("term_grad_norm_every", 0) or 0)
        compute_term_grads = (
            term_grad_norm_every > 0 and self.iteration % term_grad_norm_every == 0
        )
        total_batches = int(training["epochs"]) * int(training["minibatches"])
        # Candidate A diagnostics (maths plan section 12.7): running means of the KD
        # term every minibatch, the dual steps and clipping every minibatch, and the
        # gradient split on the last minibatch of every `diagnostics_every`-th update.
        guided = getattr(self, "guided_settings", None)
        guided_kd = getattr(self, "guided_kd", None)
        guided_every = guided.diagnostics_every if guided is not None else 0
        guided_diag_update = guided_every > 0 and self.iteration % guided_every == 0
        guided_sums: dict[str, float] = {}
        guided_last: dict[str, float] = {}
        batch_index = 0
        updates = 0
        actor_state = copy.deepcopy(self.actor_normalizer.state_dict())
        critic_state = copy.deepcopy(self.critic_normalizer.state_dict())
        critic_truncation_mask = bool(training.get("critic_truncation_mask", False))
        truncation_mask_excluded_fraction: float | None = None
        with self.actor_normalizer.frozen(), self.critic_normalizer.frozen():
            loss_mask: torch.Tensor | None = None
            if critic_truncation_mask:
                loss_mask = (~self.storage.truncated).clone()
                loss_mask[-1] = False
                loss_mask = loss_mask.float()
                # Logging-authority diag/critic_truncation_mask_fraction: excluded
                # rollout rows divided by all rows the exact mask covers, forced
                # final row included in the denominator.
                truncation_mask_excluded_fraction = 1.0 - float(loss_mask.mean())
            for batch in self.storage.batches(
                training["minibatches"], training["epochs"], loss_mask=loss_mask
            ):
                critic_loss = self.critic.loss(
                    batch.critic_observations,
                    batch.actions,
                    batch.returns,
                    mask=batch.loss_mask,
                )
                auxiliary_loss = self.critic.auxiliary_loss(
                    batch.critic_observations,
                    batch.actions,
                    None,
                    None,
                    mask=batch.loss_mask,
                    target_features=batch.next_features,
                )
                combined_critic = (
                    critic_loss
                    + float(
                        self.config.get(
                            "aux_loss_mult", training.get("aux_loss_mult", 1.0)
                        )
                    )
                    * auxiliary_loss
                )
                _finite("critic loss", combined_critic)
                self.critic_optimizer.zero_grad(set_to_none=True)
                combined_critic.backward()
                critic_grad = torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), training["max_grad_norm"]
                )
                _finite("critic gradients", critic_grad)
                self.critic_optimizer.step()

                for parameter in self.critic.parameters():
                    parameter.requires_grad_(False)
                # Sampled per-term gradient norms: on the last minibatch of a
                # cadence update only, and with `retain_graph` semantics inside
                # (`masked_term_grad_diagnostics`), so the `actor_loss.backward()`
                # below and the optimizer step are untouched either way.
                pass_term_grad_params = (
                    tuple(self.actor.parameters())
                    if compute_term_grads and batch_index >= total_batches - 1
                    else None
                )
                want_terms = False
                if guided is not None:
                    want_terms = guided_diag_update and batch_index >= total_batches - 1
                result = self.objective(
                    self.actor,
                    batch.actor_observations,
                    batch.critic_observations,
                    self.critic,
                    self.reference_actor,
                    self.config["diffusion"]["kl_bound"],
                    term_grad_params=pass_term_grad_params,
                )
                actor_loss, actor_metrics = result.loss, dict(result.diagnostics)
                guided_step: dict[str, float] = {}
                expected_step_grad: torch.Tensor | None = None
                if guided_kd is not None:
                    # lambda * mean_batch[(1 - m^-) * v * ell_A] on the non-violating
                    # branch (U4), with the stopped mask of THIS chain (U1).
                    kd_loss, guided_step = guided_kd(
                        self.actor,
                        batch.actor_observations,
                        batch.teacher_actions,
                        batch.teacher_valid,
                        result.violated,
                        diagnostics=want_terms,
                        **(
                            {"teacher_labels": batch.teacher_labels}
                            if hasattr(batch, "teacher_labels")
                            else {}
                        ),
                    )
                    actor_loss = actor_loss + kd_loss
                _finite("actor loss", actor_loss)
                if want_terms:
                    from scaldp.supervision.guided_kd import gradient_share_diagnostics

                    terms = dict(result.terms)
                    if guided_kd is not None:
                        terms["kd"] = kd_loss
                    share_metrics, expected_step_grad = gradient_share_diagnostics(
                        terms,
                        list(self.actor.named_parameters()),
                        float(training["max_grad_norm"]),
                    )
                    guided_last.update(share_metrics)
                if guided is not None:
                    with torch.no_grad():
                        dual_before = (
                            float(self.actor.log_temperature.detach().reshape(())),
                            float(self.actor.log_lagrangian.detach().reshape(())),
                        )
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), training["max_grad_norm"]
                )
                _finite("actor gradients", actor_grad)
                if expected_step_grad is not None:
                    from scaldp.supervision.guided_kd import grad_vector

                    # The term split must rebuild the gradient the optimizer applies.
                    actual = grad_vector(list(self.actor.parameters()))
                    guided_last["guided_kd/grad/split_residual_relative"] = float(
                        (actual - expected_step_grad).norm()
                        / expected_step_grad.norm().clamp_min(1e-12)
                    )
                self.actor_optimizer.step()
                if guided is not None:
                    with torch.no_grad():
                        log_alpha = float(
                            self.actor.log_temperature.detach().reshape(())
                        )
                        log_beta = float(self.actor.log_lagrangian.detach().reshape(()))
                    max_norm = float(training["max_grad_norm"])
                    guided_step.update(
                        {
                            "guided_kd/dual/log_alpha_step_abs": abs(
                                log_alpha - dual_before[0]
                            ),
                            "guided_kd/dual/log_beta_step_abs": abs(
                                log_beta - dual_before[1]
                            ),
                            "guided_kd/dual/alpha_step": math.exp(log_alpha)
                            - math.exp(dual_before[0]),
                            "guided_kd/dual/beta_step": math.exp(log_beta)
                            - math.exp(dual_before[1]),
                            "guided_kd/grad/actor_norm_preclip": float(actor_grad),
                            "guided_kd/grad/clipped_fraction": 1.0
                            if float(actor_grad) > max_norm
                            else 0.0,
                        }
                    )
                    for name, value in guided_step.items():
                        guided_sums[name] = guided_sums.get(name, 0.0) + float(value)
                for parameter in self.critic.parameters():
                    parameter.requires_grad_(True)

                actor_total += float(actor_loss.detach())
                critic_total += float(critic_loss.detach())
                aux_total += float(auxiliary_loss.detach())
                actor_reward_total += float(actor_metrics["actor_reward"].detach())
                objective_entropy_total += float(actor_metrics["entropy"].detach())
                kl_total += float(actor_metrics[self.KL_METRIC].detach())
                kl_max = max(kl_max, float(actor_metrics[self.KL_MAX_METRIC].detach()))
                violation_total += float(
                    actor_metrics["kl_violation_fraction"].detach()
                )
                alpha_last = float(actor_metrics["alpha"])
                beta_last = float(actor_metrics["beta"])
                if "policy_sigma_min" in actor_metrics:
                    sigma_min_last = float(actor_metrics["policy_sigma_min"])
                    sigma_max_last = float(actor_metrics["policy_sigma_max"])
                for name in TERM_VALUE_METRICS:
                    term_totals[name] += float(actor_metrics[name].detach())
                if pass_term_grad_params is not None:
                    grad_metrics = {
                        name: float(actor_metrics[name].detach())
                        for name in TERM_GRAD_METRICS
                        if name in actor_metrics
                    }
                updates += 1
                batch_index += 1
        if actor_state.keys() != self.actor_normalizer.state_dict().keys() or any(
            not torch.equal(value, self.actor_normalizer.state_dict()[key])
            for key, value in actor_state.items()
        ):
            raise RuntimeError("actor normalizer changed during update")
        if any(
            not torch.equal(value, self.critic_normalizer.state_dict()[key])
            for key, value in critic_state.items()
        ):
            raise RuntimeError("critic normalizer changed during update")
        polyak = float(training["polyak"])
        with torch.no_grad():
            for reference_parameter, current_parameter in zip(
                self.reference_actor.parameters(), self.actor.parameters(), strict=True
            ):
                reference_parameter.mul_(1.0 - polyak).add_(
                    current_parameter, alpha=polyak
                )
        self.global_transitions += self.storage.rollout_steps * self.storage.num_envs
        self.iteration += 1
        # S-T-TERM-LOGGING step 4: fit the diagnostic value heads to this rollout's
        # reward components, after all policy work and before storage clears. The
        # heads draw randomness only from their own generator and nothing on the
        # policy path reads them, so the policy update above is bit-identical with
        # the heads on or off. Action-gradient norms ride the same sampled cadence as
        # the per-term gradient pass.
        if self.diagnostic_heads is not None:
            task_returns, penalty_returns = self.diagnostic_heads.component_returns(
                self.storage.reward_task,
                self.storage.reward_penalty,
                self.storage.terminated,
                self.storage.truncated,
                float(training["gamma"]),
            )
            task_mse, penalty_mse = self.diagnostic_heads.fit(
                self.storage, task_returns, penalty_returns
            )
            metrics["diag_value_task_mse"] = task_mse
            metrics["diag_value_teacher_penalty_mse"] = penalty_mse
            if compute_term_grads:
                metrics.update(self.diagnostic_heads.action_grad_metrics(self.storage))
        self.storage.clear()
        metrics.update(
            actor_loss=actor_total / max(updates, 1),
            critic_loss=critic_total / max(updates, 1),
            auxiliary_loss=aux_total / max(updates, 1),
            actor_reward=actor_reward_total / max(updates, 1),
            objective_entropy=objective_entropy_total / max(updates, 1),
            **{self.KL_METRIC: kl_total / max(updates, 1)},
            # Post-repair the trust region can actually bind, so it has to be visible:
            # a run whose `kl_violation_fraction` is pinned at 0.0 or 1.0 is not being
            # constrained, it is being ignored or strangled.
            **{self.KL_MAX_METRIC: kl_max},
            kl_violation_fraction=violation_total / max(updates, 1),
            entropy_temperature=alpha_last,
            trust_region_multiplier=beta_last,
            # H-E70: present only when the actor emits them (the Gaussian arm);
            # the diffusion arm's rows stay byte-identical.
            **(
                {"policy_sigma_min": sigma_min_last, "policy_sigma_max": sigma_max_last}
                if sigma_min_last is not None
                else {}
            ),
            # S-T-TERM-LOGGING: the masked Eq. 19 term split, every update. The
            # three `actor_term_*` means sum to the objective's actor-only part --
            # not to the logged `actor_loss` above, which is the returned total and
            # also carries the entropy/lagrangian dual losses. Schema with formulas
            # and cadence: `docs/plans/term-logging-metrics.md`.
            **{
                name: term_totals[name] / max(updates, 1) for name in TERM_VALUE_METRICS
            },
            **grad_metrics,
            # Candidate A: minibatch means, then the last-minibatch gradient split.
            **{name: value / max(updates, 1) for name, value in guided_sums.items()},
            **guided_last,
            # H-E47: how often the eta bound fires, on every bounded run, KD or not.
            # Empty when the bound is off. Routed to diag/ by `trudi.runs.telemetry`.
            **self.actor.eta_bound_metrics(),
            # Logging-authority diagnostics. The enabled flag is a state, not a
            # measurement, so it is emitted either way; the fraction exists only when
            # the mask policy is active.
            critic_truncation_mask_enabled=1.0 if critic_truncation_mask else 0.0,
            **(
                {"critic_truncation_mask_fraction": truncation_mask_excluded_fraction}
                if truncation_mask_excluded_fraction is not None
                else {}
            ),
        )
        return metrics

    def checkpoint_payload(
        self, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return base_checkpoint.checkpoint_payload(self, metadata)

    def load_checkpoint_payload(
        self,
        payload: dict[str, Any],
        restore_rng: bool = True,
        load_training_state: bool = True,
    ) -> None:
        base_checkpoint.load_checkpoint_payload(
            self, payload, restore_rng, load_training_state
        )

    def architecture_manifest(self) -> dict[str, Any]:
        """Read-only score architecture for run records; checkpoint owner serializes it."""
        return base_checkpoint.score_architecture(self)

    def _score_architecture(
        self, config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Historical runner adapter; checkpoint owner supplies the architecture record."""
        return base_checkpoint.score_architecture(self, config)

    @torch.no_grad()
    def _collection_window(self, packed: torch.Tensor) -> torch.Tensor:
        """Build the actor's flat collection window from the carry plus this row.

        Past rows come from the rolling carry (collection-time embeddings and
        proprio rows, or raw frames), clamped to the episode start with the
        ``repeat_first`` rule; a row clamped onto the current step is filled
        from the current row itself. The newest row is the raw packed
        observation.
        """
        carry = self.window_carry
        assert carry is not None
        proprio = packed[:, :PROPRIO_DIM]
        second = self._collection_second(packed)
        if not carry.initialized:
            carry.initialize(proprio, second, global_index=-1)
        global_step = carry.newest_global + 1
        capacity = carry.capacity
        ep_ring = (carry.ep_start - (global_step - capacity)).clamp(min=0, max=capacity)
        from scaldp.observations.window_buffer import window_offsets

        time_ext = torch.full(
            (packed.shape[0],), capacity, dtype=torch.long, device=packed.device
        )
        offsets = window_offsets(
            carry.layout.n_frames, carry.layout.stride, device=carry.device
        )
        current_row = (
            torch.cat((proprio, second), dim=-1)
            if carry.proprio is not None
            else packed
        )
        past = carry.past_rows(time_ext, ep_ring, offsets, current=current_row)
        return torch.cat((past.reshape(packed.shape[0], -1), packed), dim=-1)

    def _collection_second(self, packed: torch.Tensor) -> torch.Tensor:
        """The carry's second field for a packed row: the 64-d CNN embedding
        (embeddings mode) or the packed row itself (frames mode).

        One CNN pass per collected row (pf3.md: "computed at collection time
        (detached) for every step"). The memo is a small FIFO keyed on the row's
        storage pointer and shape, holding a strong reference to the key tensor
        so a freed row's address cannot be reused under a live entry (PF3-fix
        N1). It dies at every update() and at every rollout start, so no
        pre-update embedding can leak into a later rollout.
        """
        assert self.window_layout is not None
        if self.window_layout.history_storage != "embeddings":
            return packed
        cache = self._collection_second_cache
        key = (packed.data_ptr(), tuple(packed.shape))
        entry = cache.get(key)
        if entry is not None:
            key_row, value = entry
            if (key_row.data_ptr(), tuple(key_row.shape)) == key:
                return value
        value = self.actor.encode_history_frame(packed)
        cache[key] = (packed, value)
        while len(cache) > 4:
            del cache[next(iter(cache))]
        return value

    def _invalidate_collection_memo(self) -> None:
        """Drop every memoised collection embedding (PF3-fix N1)."""
        self._collection_second_cache = {}


__all__ = ["BaseTrainer", "check_eta_bounds_against_guard"]
