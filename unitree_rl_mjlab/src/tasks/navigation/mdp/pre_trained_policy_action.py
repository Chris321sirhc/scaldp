"""Hierarchical action term that wraps a frozen pretrained velocity policy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import yaml

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class _ObsNormalizer(nn.Module):
  """Running observation normalizer reconstructed from checkpoint."""

  def __init__(self, obs_dim: int):
    super().__init__()
    self.register_buffer("_mean", torch.zeros(1, obs_dim))
    self.register_buffer("_var", torch.ones(1, obs_dim))
    self.register_buffer("_std", torch.ones(1, obs_dim))
    self.register_buffer("count", torch.tensor(0.0))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return (obs - self._mean) / (self._std + 1e-8)


class _ActorMLP(nn.Module):
  """Minimal MLP matching the pretrained velocity actor architecture."""

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    hidden_dims: tuple[int, ...],
    activation: str,
    normalize_obs: bool,
  ):
    super().__init__()
    if normalize_obs:
      self.obs_normalizer = _ObsNormalizer(obs_dim)
    else:
      self.obs_normalizer = None

    layers: list[nn.Module] = []
    in_dim = obs_dim
    act_fn = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}[activation]
    for h in hidden_dims:
      layers.append(nn.Linear(in_dim, h))
      layers.append(act_fn())
      in_dim = h
    layers.append(nn.Linear(in_dim, action_dim))
    # Named `mlp` to match our mjlab RSL-RL actor's state-dict keys
    # (mlp.0/.2/.4/.6.{weight,bias}).
    self.mlp = nn.Sequential(*layers)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    if self.obs_normalizer is not None:
      obs = self.obs_normalizer(obs)
    return self.mlp(obs)


def _load_actor(checkpoint_path: str, device: str) -> _ActorMLP:
  """Load a pretrained actor from a safe_rl / mjlab checkpoint."""
  cp_path = Path(checkpoint_path)
  if cp_path.is_dir():
    pts = sorted(cp_path.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not pts:
      raise FileNotFoundError(f"No model_*.pt found in {cp_path}")
    cp_file = pts[-1]
  else:
    cp_file = cp_path

  saved = torch.load(str(cp_file), map_location=device, weights_only=False)

  # Determine state dict layout.
  if "model_state_dict" in saved:
    sd = saved["model_state_dict"]
    actor_prefix = "actor."
    norm_prefix = "actor_obs_normalizer."
  elif "actor_state_dict" in saved:
    sd = saved["actor_state_dict"]
    actor_prefix = ""
    norm_prefix = "obs_normalizer."
  else:
    raise ValueError(f"Unknown checkpoint format: {list(saved.keys())}")

  # Read agent config if available.
  agent_yaml = cp_file.parent / "params" / "agent.yaml"
  if agent_yaml.exists():
    with open(agent_yaml) as f:
      # Our mjlab RSL-RL agent.yaml serialises tuples as `!!python/tuple` tags
      # (e.g. hidden_dims), which yaml.safe_load rejects. These are our own
      # trusted checkpoint artifacts, so use a loader that constructs the basic
      # python tags.
      agent_cfg = yaml.unsafe_load(f)
    # Two agent.yaml layouts. Our mjlab RSL-RL velocity checkpoints put the actor
    # config at the top level: agent_cfg["actor"] = {hidden_dims, activation,
    # obs_normalization}. The supervisor's safe_rl checkpoints nest it under
    # policy.actor_kwargs. Prefer the mjlab layout, fall back to the nested one.
    actor_cfg = agent_cfg.get("actor")
    if isinstance(actor_cfg, dict) and "hidden_dims" in actor_cfg:
      hidden_dims = tuple(actor_cfg.get("hidden_dims", [512, 256, 128]))
      activation = actor_cfg.get("activation", "elu")
      normalize_obs = actor_cfg.get("obs_normalization", True)
    else:
      policy_cfg = agent_cfg.get("policy", {})
      actor_kwargs = policy_cfg.get("actor_kwargs", {})
      hidden_dims = tuple(actor_kwargs.get("hidden_dims", [512, 256, 128]))
      activation = actor_kwargs.get("activation", "elu")
      normalize_obs = policy_cfg.get("actor_obs_normalization", True)
  else:
    hidden_dims = (512, 256, 128)
    activation = "elu"
    normalize_obs = True

  # Locate the actor trunk. Our mjlab RSL-RL actors name it `mlp`; the
  # supervisor's safe_rl actors use `network`.
  net_name = "mlp" if any(k.startswith(f"{actor_prefix}mlp.") for k in sd) else "network"
  net_prefix = f"{actor_prefix}{net_name}."

  # Infer dimensions from weight shapes.
  first_weight_key = f"{net_prefix}0.weight"
  last_weight_key = None
  for k in sd:
    if k.startswith(net_prefix) and k.endswith(".weight"):
      last_weight_key = k
  assert first_weight_key in sd, f"Missing {first_weight_key} in checkpoint"
  assert last_weight_key is not None

  obs_dim = sd[first_weight_key].shape[1]
  action_dim = sd[last_weight_key].shape[0]

  actor = _ActorMLP(obs_dim, action_dim, hidden_dims, activation, normalize_obs)

  # Load network weights.
  net_sd = {}
  for k, v in sd.items():
    if k.startswith(net_prefix):
      net_sd[k[len(net_prefix):]] = v
  actor.mlp.load_state_dict(net_sd)

  # Load normalizer weights.
  if normalize_obs and actor.obs_normalizer is not None:
    norm_sd = {}
    for k, v in sd.items():
      if k.startswith(norm_prefix):
        norm_sd[k[len(norm_prefix):]] = v
    if norm_sd:
      actor.obs_normalizer.load_state_dict(norm_sd)

  actor.to(device)
  actor.eval()
  for p in actor.parameters():
    p.requires_grad_(False)
  return actor


@dataclass(kw_only=True)
class PreTrainedPolicyActionCfg(ActionTermCfg):
  """Configuration for the hierarchical pretrained policy action term."""

  policy_path: str
  """Path to checkpoint file or directory containing model_*.pt."""

  low_level_decimation: int = 4
  """How often (in physics substeps) to re-infer the low-level policy."""

  low_level_action_scale: dict[str, float] = field(default_factory=dict)
  """Per-joint action scale matching velocity training config."""

  gait_period: float = 0.6
  """Gait period for phase observation (must match velocity training)."""

  scale: float | tuple[float, float, float] = (1.0, 0.5, 0.8)
  """Per-axis scale applied to the raw policy action to produce a velocity command.
  policy_output * scale → velocity_command (m/s or rad/s).
  The policy samples from an unconstrained Gaussian; this keeps the effective
  velocity range sane without clipping.  A regularization reward should be added
  to penalize large raw actions.
  Defaults: vx=1.0 m/s, vy=0.5 m/s, yaw_rate=0.8 rad/s."""

  offset: float | tuple[float, float, float] = 0.0
  """Per-axis offset added after scaling: velocity = raw * scale + offset."""

  low_level_height_scan_sensor: str | None = None
  """Optional raycast sensor name whose height-scan is appended (as the LAST term)
  to the low-level observation. ``None`` keeps the proprioception-only contract used
  by the flat / blind-rough walkers. Set this only when the low-level checkpoint was
  trained WITH a ``height_scan`` term (e.g. the exteroceptive rough walker): the
  sensor must reproduce the velocity training sensor exactly (grid pattern, alignment,
  max_distance, frame body) and the resulting obs width must match the checkpoint's
  first-layer input. Exact per-term parity is validated by the local obs-contract
  check before any run — see the plan's G-OBS/G-GEOM gates."""

  low_level_height_scan_scale: float = 0.2
  """Scale applied to the appended height-scan, matching the velocity training term
  (``1 / terrain_scan.max_distance``; 0.2 for max_distance=5.0)."""

  def build(self, env: ManagerBasedRlEnv) -> PreTrainedPolicyAction:
    return PreTrainedPolicyAction(self, env)


class PreTrainedPolicyAction(ActionTerm):
  """Hierarchical action: high-level velocity commands → frozen low-level policy → joint targets."""

  cfg: PreTrainedPolicyActionCfg

  def __init__(self, cfg: PreTrainedPolicyActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._actor = _load_actor(cfg.policy_path, self.device)

    # Resolve joint IDs and action scale for the low-level policy.
    joint_ids, joint_names = self._entity.find_joints_by_actuator_names((".*",))
    self._ll_joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self._ll_joint_names = joint_names
    self._ll_num_joints = len(joint_ids)

    # Build per-joint scale tensor.
    from mjlab.utils.lab_api.string import resolve_matching_names_values
    if cfg.low_level_action_scale:
      idx_list, _, val_list = resolve_matching_names_values(
        cfg.low_level_action_scale, self._ll_joint_names
      )
      self._ll_scale = torch.ones(self._ll_num_joints, device=self.device)
      self._ll_scale[idx_list] = torch.tensor(val_list, device=self.device)
    else:
      self._ll_scale = torch.ones(self._ll_num_joints, device=self.device) * 0.25

    # Default joint offsets (home pose).
    self._ll_offset = self._entity.data.default_joint_pos[:, self._ll_joint_ids].clone()

    # Scale and offset tensors (shape: (3,)).
    s = cfg.scale
    self._vel_scale = torch.tensor(list(s) if isinstance(s, tuple) else [s, s, s], device=self.device)
    o = cfg.offset
    self._vel_offset = torch.tensor(list(o) if isinstance(o, tuple) else [o, o, o], device=self.device)

    # Buffers.
    self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
    self._velocity_command = torch.zeros(self.num_envs, 3, device=self.device)
    self._ll_actions = torch.zeros(self.num_envs, self._ll_num_joints, device=self.device)
    self._ll_processed = torch.zeros_like(self._ll_actions)
    self._substep_counter = 0

    # Phase tracking.
    self._phase_time = torch.zeros(self.num_envs, device=self.device)

  @property
  def action_dim(self) -> int:
    return 3

  @property
  def raw_action(self) -> torch.Tensor:
    return self._velocity_command

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._velocity_command[:] = actions * self._vel_scale + self._vel_offset
    self._substep_counter = 0

  def apply_actions(self) -> None:
    if self._substep_counter % self.cfg.low_level_decimation == 0:
      obs = self._compute_ll_obs()
      with torch.inference_mode():
        self._ll_actions[:] = self._actor(obs)
      self._ll_processed = self._ll_actions * self._ll_scale + self._ll_offset

    encoder_bias = self._entity.data.encoder_bias[:, self._ll_joint_ids]
    target = self._ll_processed - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._ll_joint_ids)

    self._substep_counter += 1
    self._phase_time += self._env.physics_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._raw_actions[env_ids] = 0.0
    self._velocity_command[env_ids] = 0.0
    self._ll_actions[env_ids] = 0.0
    self._ll_processed[env_ids] = self._ll_offset[env_ids]
    self._phase_time[env_ids] = 0.0
    self._substep_counter = 0

  def _compute_ll_obs(self) -> torch.Tensor:
    """Build the observation vector expected by the pretrained velocity policy."""
    entity = self._entity
    data = entity.data

    # 1. Base angular velocity (body frame) — from IMU.
    base_ang_vel = data.root_link_ang_vel_b  # (N, 3)

    # 2. Projected gravity.
    gravity_w = torch.tensor([0.0, 0.0, -1.0], device=self.device)
    inv_quat = data.root_link_quat_w.clone()
    inv_quat[:, 1:] *= -1
    projected_gravity = quat_apply(inv_quat, gravity_w.expand(self.num_envs, -1))

    # 3. Velocity command (from high-level policy).
    vel_cmd = self._velocity_command  # (N, 3)

    # 4. Phase (sin/cos of gait cycle).
    cmd_speed = torch.norm(vel_cmd[:, :2], dim=-1)
    # Gait deadband: below this commanded speed the phase is zeroed and the walker
    # stands. A probe (scripts/eval/walker_deadband_probe.py) showed the original
    # 0.1 m/s gate is the binding limit on goal-reaching: commands <=0.1 m/s
    # produce ~0 motion (0.9% tracking), and the next achievable speed is ~0.13
    # m/s -- an all-or-nothing cliff. As the high-level policy shrinks its velocity
    # command on final approach it dips under 0.1 and STALLS ~0.5m short of the
    # goal. Lowered 0.1 -> 0.05 so the walker keeps stepping at smaller commands,
    # shrinking the stall radius so the policy can creep onto the goal and settle.
    is_moving = (cmd_speed > 0.05).unsqueeze(-1).float()
    phase_angle = (2 * math.pi * self._phase_time / self.cfg.gait_period) % (2 * math.pi)
    phase = torch.stack([torch.sin(phase_angle), torch.cos(phase_angle)], dim=-1)
    phase = phase * is_moving  # (N, 2)

    # 5. Joint position relative to default.
    joint_pos = data.joint_pos[:, self._ll_joint_ids]
    joint_pos_rel = joint_pos - data.default_joint_pos[:, self._ll_joint_ids]

    # 6. Joint velocity relative to default.
    joint_vel = data.joint_vel[:, self._ll_joint_ids]
    joint_vel_rel = joint_vel - data.default_joint_vel[:, self._ll_joint_ids]

    # 7. Last low-level actions.
    last_actions = self._ll_actions  # (N, num_joints)

    terms = [
      base_ang_vel,
      projected_gravity,
      vel_cmd,
      phase,
      joint_pos_rel,
      joint_vel_rel,
      last_actions,
    ]

    # 8. (optional) Height scan — LAST term, matching the velocity actor obs order
    # (velocity_env_cfg.py: actor_terms ends with "height_scan"). Only present when
    # the low-level checkpoint was trained WITH exteroception (rough walker). Reuses
    # the same mjlab `height_scan` func + scale the velocity env used, so the
    # transform is reproduced identically; the sensor cfg must match the velocity
    # one. Kept proprio-only (this branch skipped) for the flat / blind-rough walkers.
    if self.cfg.low_level_height_scan_sensor is not None:
      height_scan = envs_mdp.height_scan(
        self._env, sensor_name=self.cfg.low_level_height_scan_sensor
      ) * self.cfg.low_level_height_scan_scale
      terms.append(height_scan)

    return torch.cat(terms, dim=-1)
