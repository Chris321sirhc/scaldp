"""Manager-based environment with a cost manager for safe (constrained) RL.

Extends mjlab's ``ManagerBasedRlEnv`` with a ``CostManager``. With ``cfg.costs``
set, the per-step cost vector is computed alongside the reward and exposed via
``extras["costs"]``; with ``cfg.costs is None`` the env behaves like a plain
``ManagerBasedRlEnv``, so the same task trains with ordinary PPO.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.logging import print_info

from src.managers.cost_manager import CostManager, CostTermCfg


@dataclass
class ManagerBasedSafeRlEnvCfg(ManagerBasedRlEnvCfg):
  """Env config with an optional cost manager.

  ``costs`` is a ``dict[str, CostTermCfg]`` (same shape as ``rewards``). ``None``
  disables the cost path entirely.
  """

  costs: dict[str, CostTermCfg] | None = None

  scale_costs_by_dt: bool = True
  """Whether ``CostManager`` scales each cost by ``step_dt`` (mirrors rewards)."""


def as_safe_rl_cfg(
  base_cfg: ManagerBasedRlEnvCfg,
  costs: dict[str, CostTermCfg] | None,
  *,
  scale_costs_by_dt: bool = True,
) -> ManagerBasedSafeRlEnvCfg:
  """Copy a plain env cfg into a safe-RL cfg, attaching ``costs``.

  Fields are copied by reference so existing task factories can be reused.
  """
  base_values = {f.name: getattr(base_cfg, f.name) for f in fields(base_cfg)}
  return ManagerBasedSafeRlEnvCfg(
    **base_values, costs=costs, scale_costs_by_dt=scale_costs_by_dt
  )


class ManagerBasedSafeRlEnv(ManagerBasedRlEnv):
  """``ManagerBasedRlEnv`` augmented with a cost manager for constrained RL."""

  cfg: ManagerBasedSafeRlEnvCfg

  # Properties.

  @property
  def cost_limits(self) -> list[float] | None:
    """Per-constraint budgets, or ``None`` if no cost manager is active."""
    if self.cost_manager is not None:
      return self.cost_manager.cost_limits
    return None

  @property
  def num_costs(self) -> int:
    return 0 if self.cost_manager is None else self.cost_manager.num_costs

  # Methods.

  def load_managers(self) -> None:
    super().load_managers()
    costs_cfg = getattr(self.cfg, "costs", None)
    if costs_cfg is not None and len(costs_cfg) > 0:
      self.cost_manager = CostManager(
        costs_cfg, self, scale_by_dt=self.cfg.scale_costs_by_dt
      )
      print_info(f"[INFO] {self.cost_manager}")
    else:
      self.cost_manager = None

  def step(self, action: torch.Tensor):
    """Mirror of ``ManagerBasedRlEnv.step`` that also computes the cost vector
    right after the reward (before resets) and writes ``extras["costs"]``.

    Kept in sync with mjlab ``ManagerBasedRlEnv.step``; re-check on mjlab upgrade.
    """
    self.action_manager.process_action(action.to(self.device))

    for _ in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      self.scene.write_data_to_sim()
      self.sim.step()
      self.scene.update(dt=self.physics_dt)

    self.episode_length_buf += 1
    self.common_step_counter += 1

    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs

    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    # Compute costs on the same (pre-reset) state as the reward so the stored
    # transition's reward and cost are consistent, including at terminal steps.
    if self.cost_manager is not None:
      self.cost_buf = self.cost_manager.compute(dt=self.step_dt).clone()
    self.metrics_manager.compute()

    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
      self._reset_idx(reset_env_ids)
      self.scene.write_data_to_sim()

    self.sim.forward()

    self.command_manager.compute(dt=self.step_dt)

    if "step" in self.event_manager.available_modes:
      self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
      self.event_manager.apply(mode="interval", dt=self.step_dt)

    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)

    if self.cost_manager is not None:
      self.extras["costs"] = self.cost_buf

    return (
      self.obs_buf,
      self.reward_buf,
      self.reset_terminated,
      self.reset_time_outs,
      self.extras,
    )

  def reset(self, **kwargs) -> tuple[Any, dict]:
    obs_buf, extras = super().reset(**kwargs)
    # Provide a zero cost vector before the first step so downstream readers can
    # rely on the key existing.
    if self.cost_manager is not None:
      self.cost_buf = torch.zeros(
        (self.num_envs, self.cost_manager.num_costs),
        dtype=torch.float,
        device=self.device,
      )
      self.extras["costs"] = self.cost_buf
    return obs_buf, extras

  def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
    super()._reset_idx(env_ids)
    # ``super()._reset_idx`` freshly sets ``extras["log"]``; append cost logs.
    if getattr(self, "cost_manager", None) is not None:
      self.extras["log"].update(self.cost_manager.reset(env_ids))


def build_env(
  env_cfg: ManagerBasedRlEnvCfg,
  device: str,
  render_mode: str | None = None,
) -> ManagerBasedRlEnv:
  """Build the env matching the cfg type.

  A ``ManagerBasedSafeRlEnvCfg`` yields a ``ManagerBasedSafeRlEnv`` (cost manager
  active); any other cfg yields a plain ``ManagerBasedRlEnv``. Used by the
  external safe-RL trainer; this repo's ``scripts/train.py`` builds the plain env
  directly, so the cost manager is dormant under ordinary PPO training here.
  """
  if isinstance(env_cfg, ManagerBasedSafeRlEnvCfg):
    return ManagerBasedSafeRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
  return ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
