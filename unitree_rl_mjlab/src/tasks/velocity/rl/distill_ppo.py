"""PHP-style privileged-teacher -> depth-student distillation as PPO + DAgger.

Unlike rsl_rl's built-in ``Distillation`` (pure behavior cloning, no value
function), this trains the depth student as a *normal* PPO agent -- depth-CNN
actor + privileged critic, optimized by the clipped surrogate on the env reward
-- and adds an imitation term that pulls the student's action mean toward a
frozen privileged teacher (a height-scan velocity walker):

    L = lambda_ppo * L_PPO  +  lambda_D * dagger_scale * MSE(mu_student, a_teacher)

This mirrors PHP-Parkour Eq. 3.  ``lambda_D`` is annealed 1 -> ``dagger_coef_final``
over the first ``dagger_curriculum_iters`` iterations; with ``couple_ppo_coef``
(default) ``lambda_ppo = 1 - lambda_D``, so early training is behavior cloning
and late training is mostly RL.  Adaptive LR/KL is gated to only act once
``lambda_ppo > 0.1`` (also per PHP), so the BC-dominated warm-up doesn't thrash
the learning rate.

The frozen teacher is evaluated at *update* time on the stored observations.
Because its weights never change, this is identical to labelling at act time but
needs no extra storage.  The teacher's ``teacher`` obs group (proprio + ray-cast
height scan) is kept in the rollout alongside the student's ``actor``/``camera``
and privileged ``critic`` groups.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups


class DistillationPPO(PPO):
  """PPO with an added DAgger imitation term toward a frozen privileged teacher."""

  teacher: MLPModel
  """Frozen privileged teacher; provides the imitation targets."""

  teacher_loaded: bool = False
  """Set once the teacher weights have been loaded (checked by the runner)."""

  def __init__(
    self,
    actor: MLPModel,
    critic: MLPModel,
    teacher: MLPModel,
    storage: RolloutStorage,
    dagger_coef_init: float = 1.0,
    dagger_coef_final: float = 0.1,
    dagger_curriculum_iters: int = 5000,
    dagger_scale: float = 1.0,
    couple_ppo_coef: bool = True,
    **ppo_kwargs,
  ) -> None:
    super().__init__(actor, critic, storage, **ppo_kwargs)

    # Frozen privileged teacher.
    self.teacher = teacher.to(self.device)
    self.teacher.eval()
    for p in self.teacher.parameters():
      p.requires_grad_(False)
    self.teacher_loaded = False

    # DAgger / curriculum parameters.
    self.dagger_coef_init = dagger_coef_init
    self.dagger_coef_final = dagger_coef_final
    self.dagger_curriculum_iters = max(1, int(dagger_curriculum_iters))
    self.dagger_scale = dagger_scale
    self.couple_ppo_coef = couple_ppo_coef

    # Live coefficients (updated each iteration in ``update``).
    self.dagger_coef = dagger_coef_init
    self.ppo_coef = (1.0 - dagger_coef_init) if couple_ppo_coef else 1.0
    self._iter = 0

  # -- curriculum ------------------------------------------------------------
  def _step_curriculum(self) -> None:
    """Linearly anneal lambda_D (and lambda_ppo = 1 - lambda_D) each iteration."""
    frac = min(1.0, self._iter / self.dagger_curriculum_iters)
    self.dagger_coef = self.dagger_coef_init + frac * (self.dagger_coef_final - self.dagger_coef_init)
    self.ppo_coef = (1.0 - self.dagger_coef) if self.couple_ppo_coef else 1.0
    self._iter += 1

  # -- update (PPO surrogate + DAgger imitation) -----------------------------
  def update(self) -> dict[str, float]:
    """PPO update with an added imitation term toward the frozen teacher."""
    self._step_curriculum()

    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_dagger_loss = 0.0

    generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

    for batch in generator:
      original_batch_size = batch.observations.batch_size[0]

      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

      # Recompute log-prob / entropy under the current student policy.
      self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
      actions_log_prob = self.actor.get_output_log_prob(batch.actions)
      values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
      distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
      entropy = self.actor.output_entropy[:original_batch_size]
      # Student action mean (differentiable) for the imitation term.
      student_mean = self.actor.output_mean[:original_batch_size]

      # Adaptive LR/KL -- gated to only act once PPO carries real weight.
      if self.desired_kl is not None and self.schedule == "adaptive" and self.ppo_coef > 0.1:
        with torch.inference_mode():
          kl_mean = torch.mean(self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params))
          if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
            kl_mean /= self.gpu_world_size
          if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
              self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
              self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      # PPO clipped surrogate.
      ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
      surrogate = -torch.squeeze(batch.advantages) * ratio
      surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      # Value loss.
      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
        value_losses = (values - batch.returns).pow(2)
        value_losses_clipped = (value_clipped - batch.returns).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (batch.returns - values).pow(2).mean()

      ppo_loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

      # DAgger imitation toward the frozen privileged teacher.
      with torch.no_grad():
        teacher_actions = self.teacher(batch.observations)[:original_batch_size]
      dagger_loss = nn.functional.mse_loss(student_mean, teacher_actions)

      loss = self.ppo_coef * ppo_loss + self.dagger_coef * self.dagger_scale * dagger_loss

      self.optimizer.zero_grad()
      loss.backward()
      if self.is_multi_gpu:
        self.reduce_parameters()
      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy.mean().item()
      mean_dagger_loss += dagger_loss.item()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    mean_dagger_loss /= num_updates

    self.storage.clear()

    return {
      "value": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
      "dagger": mean_dagger_loss,
      "dagger_coef": self.dagger_coef,
      "ppo_coef": self.ppo_coef,
    }

  # -- mode / io -------------------------------------------------------------
  def train_mode(self) -> None:
    super().train_mode()
    self.teacher.eval()  # teacher is always frozen/eval

  def save(self) -> dict:
    saved = super().save()
    saved["teacher_state_dict"] = self.teacher.state_dict()
    return saved

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    """Load actor/critic/optimizer (PPO) and/or the frozen teacher.

    Loading only the teacher from a plain RL checkpoint: pass
    ``load_cfg={"teacher": True, "iteration": False}``. The teacher weights are
    read from ``teacher_state_dict`` if present, else from ``actor_state_dict``
    (a g1_velocity height-scan walker checkpoint).
    """
    if load_cfg is None:
      load_cfg = {"actor": True, "critic": True, "optimizer": True, "iteration": True, "teacher": True}
    if load_cfg.get("teacher"):
      self.teacher.load_state_dict(
        loaded_dict.get("teacher_state_dict") or loaded_dict["actor_state_dict"], strict=strict
      )
      self.teacher_loaded = True
    return super().load(loaded_dict, load_cfg, strict)

  # -- construction ----------------------------------------------------------
  @staticmethod
  def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> "DistillationPPO":
    """Build the student actor, privileged critic, and frozen teacher."""
    alg_class = resolve_callable(cfg["algorithm"].pop("class_name"))
    actor_class = resolve_callable(cfg["actor"].pop("class_name"))
    critic_class = resolve_callable(cfg["critic"].pop("class_name"))
    teacher_class = resolve_callable(cfg["teacher"].pop("class_name"))

    default_sets = ["actor", "critic", "teacher"]
    cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

    # Not compatible with RND / symmetry extensions. Keep the keys present so
    # the runner's ``cfg["algorithm"]["rnd_cfg"]`` lookups see ``None``.
    cfg["algorithm"]["rnd_cfg"] = None
    cfg["algorithm"]["symmetry_cfg"] = None

    actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
    print(f"Student(actor) Model: {actor}")
    if cfg["algorithm"].pop("share_cnn_encoders", None):
      cfg["critic"]["cnns"] = actor.cnns  # type: ignore
    critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
    print(f"Critic Model: {critic}")
    teacher = teacher_class(obs, cfg["obs_groups"], "teacher", env.num_actions, **cfg["teacher"]).to(device)
    print(f"Teacher Model: {teacher}")

    storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

    return alg_class(
      actor,
      critic,
      teacher,
      storage,
      device=device,
      **cfg["algorithm"],
      multi_gpu_cfg=cfg["multi_gpu"],
    )
