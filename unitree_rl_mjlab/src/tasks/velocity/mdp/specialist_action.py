"""Specialist-selection action term: the high-level action picks a frozen specialist.

The teacher-side MoE training surface. Same shape as the navigation task's
``PreTrainedPolicyAction``, but holding several frozen low-level policies
instead of one: the action is one score per specialist, and the winner — or a
softmax blend of all of them — produces the joint targets. That puts the
specialists inside the env, so a high-level policy can be *trained* to route
with the ordinary velocity reward, rather than routing being hand-written
outside it.

The specialists consume the velocity task's actor observation, so this term
reads it back from a dedicated observation group rather than rebuilding it —
term functions, params and scales (the height scan carries scale=0.2) then stay
in one place. That group is the actor group with its ``actions`` entry swapped
for :func:`last_specialist_action`: the specialists expect the joint targets
they last emitted, not the high-level score vector. Getting this wrong is
silent — a wrong-width obs fails loudly against the 285-dim specialist
contract, but a right-width wrong-meaning obs trains a worse policy — so the
group construction lives in one place (:func:`unitree_g1_moe_env_cfg` in
``config/g1/env_cfgs.py``) and is asserted here at build time.

Adopted as inspiration from the supervisor's routing layer
(karam@ecae408, ``velocity/mdp/specialist_action.py``), reimplemented in this
repository's conventions per the 2026-08-17 own-code decision; the idea is his,
the code is ours. See ``docs/plans/moe-arm-routing-extraction.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class SpecialistActor(nn.Module):
  """A frozen actor rebuilt directly from checkpoint weight shapes.

  Rebuilds the MLP from the stored layer indices rather than a config, so it
  never disagrees with the checkpoint. Handles both layouts in use here:
  safe_rl's ``model_state_dict`` / ``actor.network.*`` and our rsl_rl
  ``actor_state_dict`` / ``mlp.*`` (mirrors the navigation port's ``_load_actor``
  layout adaptation, which resolves the trunk name dynamically instead of
  assuming one per branch).
  """

  def __init__(self, checkpoint: str | Path, device: str = "cuda:0"):
    super().__init__()
    cp_file = Path(checkpoint)
    if cp_file.is_dir():
      pts = sorted(cp_file.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
      if not pts:
        raise FileNotFoundError(f"No model_*.pt found in {cp_file}")
      cp_file = pts[-1]

    root = torch.load(str(cp_file), map_location="cpu", weights_only=False)
    if "model_state_dict" in root:  # safe_rl layout
      sd = root["model_state_dict"]
      body, norm = "actor.network.", "actor_obs_normalizer"
    elif "actor_state_dict" in root:  # our rsl_rl layout
      sd = root["actor_state_dict"]
      body, norm = "mlp.", "obs_normalizer"
    else:
      raise KeyError(f"unrecognized checkpoint layout: {sorted(root)[:5]}")

    # Locate the trunk: our rsl_rl actors name it `mlp`, safe_rl's use
    # `network`; do not assume the branch implies the name.
    if not any(k.startswith(body) for k in sd):
      body = "actor.network." if body == "mlp." else "mlp."
      if not any(k.startswith(body) for k in sd):
        raise KeyError(f"no actor trunk found under either layout: {sorted(sd)[:5]}")

    idx = sorted({
      int(k[len(body):].split(".")[0])
      for k in sd
      if k.startswith(body) and k.endswith("weight")
    })
    layers: list[nn.Module] = []
    for j, i in enumerate(idx):
      w = sd[f"{body}{i}.weight"]
      lin = nn.Linear(w.shape[1], w.shape[0])
      lin.weight.data.copy_(w)
      lin.bias.data.copy_(sd[f"{body}{i}.bias"])
      layers.append(lin)
      if j < len(idx) - 1:
        layers.append(nn.ELU())
    self.network = nn.Sequential(*layers)

    # Normalization buffers: safe_rl stores them flat
    # (`actor_obs_normalizer_mean`), our rsl_rl checkpoints dotted
    # (`obs_normalizer._mean`).
    mean = sd.get(f"{norm}_mean", sd.get(f"{norm}._mean"))
    std = sd.get(f"{norm}_std", sd.get(f"{norm}._std"))
    if mean is None or std is None:
      raise KeyError(f"no observation normalizer under {norm!r} in {cp_file}")
    self.register_buffer("obs_mean", mean.clone())
    self.register_buffer("obs_std", std.clone())
    self.obs_dim = int(self.obs_mean.shape[-1])
    self.action_dim = int(sd[f"{body}{idx[-1]}.weight"].shape[0])

    self.to(device).eval()
    for p in self.parameters():
      p.requires_grad_(False)

  @torch.no_grad()
  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.network((obs - self.obs_mean) / (self.obs_std + 1e-8))


@dataclass(kw_only=True)
class SpecialistSelectActionCfg(ActionTermCfg):
  """Configuration for the specialist-selection action term."""

  policy_paths: dict[str, str]
  """Specialist name -> checkpoint (file or run directory). Action dim is the
  number of entries."""

  obs_group: str = "specialists"
  """Observation group holding the specialists' input."""

  low_level_decimation: int = 4
  """Physics substeps between low-level inferences."""

  low_level_action_scale: dict[str, float] = field(default_factory=dict)
  """Per-joint action scale matching the velocity training config."""

  blend: bool = False
  """Softmax-weighted mix of every specialist instead of a hard argmax pick.

  Hard and soft share one code path — the weights multiply the specialists'
  output *actions* (`(stacked * weights).sum`), a mixture in action space,
  not of weights or latents."""

  blend_temperature: float = 1.0

  def build(self, env: ManagerBasedRlEnv) -> SpecialistSelectAction:
    return SpecialistSelectAction(self, env)


class SpecialistSelectAction(ActionTerm):
  """High-level score per specialist -> frozen specialist(s) -> joint targets."""

  cfg: SpecialistSelectActionCfg

  def __init__(self, cfg: SpecialistSelectActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self.names = list(cfg.policy_paths)
    self._policies = [
      SpecialistActor(cfg.policy_paths[n], str(self.device)) for n in self.names
    ]
    obs_dims = {p.obs_dim for p in self._policies}
    assert len(obs_dims) == 1, f"specialists disagree on obs dim: {obs_dims}"
    self._obs_dim = obs_dims.pop()

    joint_ids, joint_names = self._entity.find_joints_by_actuator_names((".*",))
    self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self._num_joints = len(joint_ids)

    from mjlab.utils.lab_api.string import resolve_matching_names_values

    self._scale = torch.ones(self._num_joints, device=self.device) * 0.25
    if cfg.low_level_action_scale:
      idx, _, val = resolve_matching_names_values(cfg.low_level_action_scale, joint_names)
      self._scale[idx] = torch.tensor(val, device=self.device)
    self._offset = self._entity.data.default_joint_pos[:, self._joint_ids].clone()

    n = len(self.names)
    self._raw_actions = torch.zeros(self.num_envs, n, device=self.device)
    self._weights = torch.zeros(self.num_envs, n, device=self.device)
    self._ll_actions = torch.zeros(self.num_envs, self._num_joints, device=self.device)
    self._ll_processed = self._offset.clone()
    self._substep = 0

  @property
  def action_dim(self) -> int:
    return len(self.names)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  @property
  def low_level_action(self) -> torch.Tensor:
    """Raw (unscaled) joint action from the active specialist mix."""
    return self._ll_actions

  @property
  def selected(self) -> torch.Tensor:
    """Index of the specialist driving each env, for logging."""
    return self._weights.argmax(dim=1)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    if self.cfg.blend:
      self._weights[:] = torch.softmax(actions / self.cfg.blend_temperature, dim=1)
    else:
      self._weights.zero_()
      self._weights.scatter_(1, actions.argmax(dim=1, keepdim=True), 1.0)
    self._substep = 0

  def apply_actions(self) -> None:
    if self._substep % self.cfg.low_level_decimation == 0:
      obs = self._low_level_obs()
      with torch.inference_mode():
        stacked = torch.stack([p(obs) for p in self._policies], dim=1)
      self._ll_actions[:] = (stacked * self._weights.unsqueeze(-1)).sum(dim=1)
      self._ll_processed = self._ll_actions * self._scale + self._offset

    encoder_bias = self._entity.data.encoder_bias[:, self._joint_ids]
    self._entity.set_joint_position_target(
      self._ll_processed - encoder_bias, joint_ids=self._joint_ids
    )
    self._substep += 1

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._raw_actions[env_ids] = 0.0
    self._weights[env_ids] = 0.0
    self._ll_actions[env_ids] = 0.0
    self._ll_processed[env_ids] = self._offset[env_ids]
    self._substep = 0

  def _low_level_obs(self) -> torch.Tensor:
    obs = self._env.observation_manager.compute_group(self.cfg.obs_group)
    assert isinstance(obs, torch.Tensor)
    assert obs.shape[-1] == self._obs_dim, (
      f"group '{self.cfg.obs_group}' is {obs.shape[-1]}-dim, "
      f"specialists expect {self._obs_dim} (did the specialists' observation "
      f"group get its 'actions' term swapped for last_specialist_action?)"
    )
    return obs


def last_specialist_action(env, action_term: str = "specialists") -> torch.Tensor:
  """The joint targets the specialists last emitted.

  Stands in for ``last_action`` in the specialists' observation group, where
  the action manager would otherwise report the high-level score vector.
  """
  return env.action_manager.get_term(action_term).low_level_action
