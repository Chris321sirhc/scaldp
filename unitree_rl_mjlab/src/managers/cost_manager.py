"""Cost manager for constrained (safe) RL.

A close mirror of mjlab's ``RewardManager`` with two differences: ``compute()``
returns a per-term cost vector ``(num_envs, num_costs)`` (one column per
constraint) instead of a summed scalar, and each ``CostTermCfg`` carries a
``cost_limit`` budget surfaced via :attr:`CostManager.cost_limits`. Cost
functions share the reward-function signature and must return non-negative
values; episodic metrics are logged under ``Episode_Cost/*``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


@dataclass(kw_only=True)
class CostTermCfg(ManagerTermBaseCfg):
  """Configuration for a cost term."""

  func: Any
  """The callable that computes this cost term's value."""

  weight: float
  """Weight multiplier for this cost term."""

  cost_limit: float
  """Per-constraint budget (the per-episode cost the policy may accumulate).
  Surfaced via :attr:`CostManager.cost_limits`."""


class CostManager(ManagerBase):
  """Manages cost computation, producing a per-term constraint-cost vector.

  With ``scale_by_dt=True`` (default) each cost is scaled by the step duration
  (``raw_value * weight * dt``), normalizing cumulative episodic costs across
  simulation frequencies; with ``scale_by_dt=False`` no dt scaling is applied.
  The unscaled per-step rate is always available via ``get_active_iterable_terms``.
  """

  _env: ManagerBasedRlEnv

  def __init__(
    self,
    cfg: dict[str, CostTermCfg],
    env: ManagerBasedRlEnv,
    *,
    scale_by_dt: bool = True,
  ):
    self._term_names: list[str] = list()
    self._term_cfgs: list[CostTermCfg] = list()
    self._class_term_cfgs: list[CostTermCfg] = list()
    self._scale_by_dt = scale_by_dt

    self.cfg = deepcopy(cfg)
    super().__init__(env=env)
    self._episode_sums = dict()
    for term_name in self._term_names:
      self._episode_sums[term_name] = torch.zeros(
        self.num_envs, dtype=torch.float, device=self.device
      )
    # Per-term cost vector (returned by ``compute``) and the unscaled per-term
    # rate. Unlike ``RewardManager`` these keep one column per term rather than
    # summing into a scalar, since each cost is a separate constraint.
    self._cost_buf = torch.zeros(
      (self.num_envs, len(self._term_names)), dtype=torch.float, device=self.device
    )
    self._step_cost = torch.zeros(
      (self.num_envs, len(self._term_names)), dtype=torch.float, device=self.device
    )

  def __str__(self) -> str:
    msg = f"<CostManager> contains {len(self._term_names)} active terms.\n"
    table = PrettyTable()
    table.title = "Active Cost Terms"
    table.field_names = ["Index", "Name", "Weight", "Cost Limit"]
    table.align["Name"] = "l"
    table.align["Weight"] = "r"
    table.align["Cost Limit"] = "r"
    for index, (name, term_cfg) in enumerate(
      zip(self._term_names, self._term_cfgs, strict=False)
    ):
      table.add_row([index, name, term_cfg.weight, term_cfg.cost_limit])
    msg += table.get_string()
    msg += "\n"
    return msg

  # Properties.

  @property
  def active_terms(self) -> list[str]:
    return self._term_names

  @property
  def num_costs(self) -> int:
    return len(self._term_names)

  @property
  def cost_limits(self) -> list[float]:
    """Per-constraint budgets, in the same order as the cost-vector columns."""
    return [term_cfg.cost_limit for term_cfg in self._term_cfgs]

  # Methods.

  def reset(
    self, env_ids: torch.Tensor | slice | None = None
  ) -> dict[str, torch.Tensor]:
    if env_ids is None:
      env_ids = slice(None)
    extras = {}
    for key in self._episode_sums.keys():
      episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
      extras["Episode_Cost/" + key] = (
        episodic_sum_avg / self._env.max_episode_length_s
      )
      self._episode_sums[key][env_ids] = 0.0
    for term_cfg in self._class_term_cfgs:
      term_cfg.func.reset(env_ids=env_ids)
    return extras

  def compute(self, dt: float) -> torch.Tensor:
    self._cost_buf[:] = 0.0
    scale = dt if self._scale_by_dt else 1.0
    for term_idx, (name, term_cfg) in enumerate(
      zip(self._term_names, self._term_cfgs, strict=False)
    ):
      if term_cfg.weight == 0.0:
        self._step_cost[:, term_idx] = 0.0
        continue
      value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * scale
      # NaN/Inf can occur from corrupted physics state; zero them to avoid policy
      # crash. Clamp to >= 0 since a cost is a non-negative constraint violation.
      value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0).clamp_min_(0.0)
      self._cost_buf[:, term_idx] = value
      self._episode_sums[name] += value
      self._step_cost[:, term_idx] = value / scale
    return self._cost_buf

  def get_active_iterable_terms(self, env_idx):
    terms = []
    for idx, name in enumerate(self._term_names):
      terms.append((name, [self._step_cost[env_idx, idx].cpu().item()]))
    return terms

  def get_term_cfg(self, term_name: str) -> CostTermCfg:
    if term_name not in self._term_names:
      raise ValueError(f"Term '{term_name}' not found in active terms.")
    return self._term_cfgs[self._term_names.index(term_name)]

  def _prepare_terms(self):
    for term_name, term_cfg in self.cfg.items():
      term_cfg: CostTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      self._resolve_common_term_cfg(term_name, term_cfg)
      self._term_names.append(term_name)
      self._term_cfgs.append(term_cfg)
      if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
        self._class_term_cfgs.append(term_cfg)
