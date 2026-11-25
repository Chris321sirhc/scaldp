"""Curriculum terms for velocity tracking (e.g. terrain-level promotion)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .command_progress import (
  MIN_COMMANDED_PATH_M,
  clear_progress_buffers,
  commanded_speed_and_progress,
  progress_buffers,
)
from .velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class RewardWeightStage(TypedDict):
  step: int
  weight: float


class TerrainCurriculumAudit:
  """Opt-in reset-level recorder for the terrain curriculum.

  The recorder is deliberately attached to the environment rather than made part of
  the curriculum term's parameters.  That keeps the normal curriculum call (and its
  arithmetic) unchanged when auditing is disabled.
  """

  def __init__(self, path: Path, task: str, family: str) -> None:
    self.path = path
    self.summary_path = path.with_name("curriculum_audit_summary.json")
    self.task = task
    self.family = family
    self._pending: list[dict[str, Any]] = []
    self._summary_rows: list[dict[str, Any]] = []
    path.parent.mkdir(parents=True, exist_ok=True)
    self._stream = path.open("a", encoding="utf-8")

  def record(
    self,
    *,
    env_ids: torch.Tensor,
    row_before: torch.Tensor,
    row_after: torch.Tensor,
    distance: torch.Tensor,
    command_distance_threshold: torch.Tensor | None = None,
    terrain_maximum: int,
    move_up: torch.Tensor,
    move_down: torch.Tensor,
    episode_steps: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    termination_cause: list[str],
    command_progress_efficiency: torch.Tensor | None = None,
    command_progress: torch.Tensor | None = None,
    commanded_path: torch.Tensor | None = None,
  ) -> None:
    """Append one JSON object for each environment reset.

    ``command_progress_efficiency``/``command_progress``/``commanded_path`` are
    the progress-rule quantities (scaldp slopes curriculum, 2026-10-27): a NaN
    efficiency writes JSON ``null``, the below-path-floor episode. Omitted when
    the caller passes none of them, so old-family records keep their exact
    shape. ``command_distance_threshold`` is likewise optional: the old
    displacement rule's demotion bound, meaningless under the progress rule.
    """
    ids = env_ids.detach().cpu().tolist()
    values = (
      row_before,
      row_after,
      distance,
      command_distance_threshold,
      move_up,
      move_down,
      episode_steps,
      terminated,
      truncated,
    )
    columns = [
      value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else None
      for value in values
    ]
    progress_columns = (
      {
        name: tensor.detach().cpu().tolist()
        for name, tensor in (
          ("efficiency", command_progress_efficiency),
          ("progress", command_progress),
          ("path", commanded_path),
        )
        if tensor is not None
      }
      if any(
        tensor is not None
        for tensor in (
          command_progress_efficiency,
          command_progress,
          commanded_path,
        )
      )
      else None
    )
    for index, env_id in enumerate(ids):
      row = {
        "task": self.task,
        "family": self.family,
        "env_id": int(env_id),
        "row_before": int(columns[0][index]),
        "row_after": int(columns[1][index]),
        "distance": float(columns[2][index]),
        "terrain_maximum": int(terrain_maximum),
        "move_up": bool(columns[4][index]),
        "move_down": bool(columns[5][index]),
        "episode_steps": int(columns[6][index]),
        "terminated": bool(columns[7][index]),
        "truncated": bool(columns[8][index]),
        "termination_cause": termination_cause[index],
      }
      if columns[3] is not None:
        row["command_distance_threshold"] = float(columns[3][index])
      if progress_columns is not None:
        if "efficiency" in progress_columns:
          value = float(progress_columns["efficiency"][index])
          # NaN (commanded path below the floor) records as null, not zero.
          row["command_progress_efficiency"] = (
            None if value != value else value
          )
        if "progress" in progress_columns:
          row["command_progress"] = float(progress_columns["progress"][index])
        if "path" in progress_columns:
          row["commanded_path"] = float(progress_columns["path"][index])
      proposed = row["row_before"] + int(row["move_up"]) - int(row["move_down"])
      row["replay_consistent"] = (
        0 <= row["row_after"] < row["terrain_maximum"]
        and (
          row["move_up"]
          and proposed >= row["terrain_maximum"]
          or row["row_after"] == max(0, min(proposed, row["terrain_maximum"] - 1))
        )
      )
      self._stream.write(json.dumps(row, sort_keys=True) + "\n")
      self._pending.append(row)
      self._summary_rows.append(row)
    self._stream.flush()

  def consume_metrics(self) -> dict[str, float]:
    """Return numeric aggregates for resets since the previous learner iteration."""
    rows, self._pending = self._pending, []
    if not rows:
      return {}

    count = float(len(rows))
    metrics = {
      "curriculum_audit/resets": count,
      "curriculum_audit/terrain_maximum": float(rows[0]["terrain_maximum"]),
      "curriculum_audit/row_before_mean": sum(row["row_before"] for row in rows) / count,
      "curriculum_audit/row_after_mean": sum(row["row_after"] for row in rows) / count,
      "curriculum_audit/distance_mean": sum(row["distance"] for row in rows) / count,
      "curriculum_audit/episode_steps_mean": sum(row["episode_steps"] for row in rows) / count,
      "curriculum_audit/move_up": float(sum(row["move_up"] for row in rows)),
      "curriculum_audit/move_down": float(sum(row["move_down"] for row in rows)),
      "curriculum_audit/terminated": float(sum(row["terminated"] for row in rows)),
      "curriculum_audit/truncated": float(sum(row["truncated"] for row in rows)),
      "curriculum_audit/replay_consistency": float(
        sum(row["replay_consistent"] for row in rows)
      ),
    }
    threshold_rows = [
      row for row in rows if "command_distance_threshold" in row
    ]
    if threshold_rows:
      threshold_count = float(len(threshold_rows))
      metrics["curriculum_audit/command_distance_threshold_mean"] = (
        sum(row["command_distance_threshold"] for row in threshold_rows)
        / threshold_count
      )
    progress_rows = [row for row in rows if "commanded_path" in row]
    if progress_rows:
      progress_count = float(len(progress_rows))
      metrics["curriculum_audit/command_progress_mean"] = (
        sum(row["command_progress"] for row in progress_rows) / progress_count
      )
      metrics["curriculum_audit/commanded_path_mean"] = (
        sum(row["commanded_path"] for row in progress_rows) / progress_count
      )
      valid = [
        row["command_progress_efficiency"]
        for row in progress_rows
        if row.get("command_progress_efficiency") is not None
      ]
      # The efficiency mean is over valid episodes only; with none, the count
      # alone states it and no zero is fabricated for the mean.
      metrics["curriculum_audit/command_progress_efficiency_valid"] = float(
        len(valid)
      )
      if valid:
        metrics["curriculum_audit/command_progress_efficiency_mean"] = (
          sum(valid) / len(valid)
        )
    for level in sorted({row["row_before"] for row in rows}):
      metrics[f"curriculum_audit/row_before/{level}"] = float(
        sum(row["row_before"] == level for row in rows)
      )
    for level in sorted({row["row_after"] for row in rows}):
      metrics[f"curriculum_audit/row_after/{level}"] = float(
        sum(row["row_after"] == level for row in rows)
      )
    for cause in sorted({str(row["termination_cause"]) for row in rows}):
      safe_cause = cause.replace("/", "_").replace(" ", "_")
      metrics[f"curriculum_audit/termination_cause/{safe_cause}"] = float(
        sum(row["termination_cause"] == cause for row in rows)
      )
    return metrics

  def write_summary(self) -> Path:
    """Write the compact, morning-review view next to the raw JSONL stream."""
    rows = self._summary_rows
    before = {
      str(level): sum(row["row_before"] == level for row in rows)
      for level in sorted({row["row_before"] for row in rows})
    }
    after = {
      str(level): sum(row["row_after"] == level for row in rows)
      for level in sorted({row["row_after"] for row in rows})
    }
    summary = {
      "task": self.task,
      "family": self.family,
      "terrain_maximum": rows[0]["terrain_maximum"] if rows else None,
      "reset_count": len(rows),
      "move_up_count": sum(row["move_up"] for row in rows),
      "move_down_count": sum(row["move_down"] for row in rows),
      "row_before_occupancy": before,
      "row_after_occupancy": after,
      # The terrain importer randomizes a promotion past the exclusive top-row
      # bound; ordinary promotions/demotions use a clipped signed row delta.
      "replay_consistency_count": sum(row["replay_consistent"] for row in rows),
    }
    self.summary_path.write_text(
      json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return self.summary_path

  def close(self) -> None:
    self.write_summary()
    self._stream.close()


def _selected_mask(value: Any, env_ids: torch.Tensor, *, default: bool = False) -> torch.Tensor:
  if value is None:
    return torch.full((len(env_ids),), default, dtype=torch.bool, device=env_ids.device)
  tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value, device=env_ids.device)
  if tensor.ndim == 0:
    return tensor.bool().expand(len(env_ids))
  return tensor.to(env_ids.device)[env_ids].bool()


def _termination_details(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
  manager = getattr(env, "termination_manager", None)
  term_names = ["fell_over", "time_out"]
  if manager is not None:
    for attr in ("term_names", "_term_names"):
      names = getattr(manager, attr, ())
      if isinstance(names, dict):
        names = names.keys()
      for name in names:
        if name not in term_names:
          term_names.append(name)

  term_masks: dict[str, torch.Tensor] = {}
  if manager is not None and hasattr(manager, "get_term"):
    for name in term_names:
      try:
        term_masks[name] = _selected_mask(manager.get_term(name), env_ids)
      except (KeyError, AttributeError, ValueError):
        continue

  terminated = _selected_mask(getattr(env, "reset_terminated", None), env_ids)
  truncated = _selected_mask(getattr(env, "reset_time_outs", None), env_ids)
  if not bool(terminated.any()) and "fell_over" in term_masks:
    terminated = torch.stack(
      [mask for name, mask in term_masks.items() if name != "time_out"], dim=0
    ).any(dim=0) if any(name != "time_out" for name in term_masks) else terminated
  if not bool(truncated.any()) and "time_out" in term_masks:
    truncated = term_masks["time_out"]

  causes: list[str] = []
  for index in range(len(env_ids)):
    active = [name for name, mask in term_masks.items() if bool(mask[index])]
    if not active:
      if bool(truncated[index]):
        active = ["time_out"]
      elif bool(terminated[index]):
        active = ["terminated"]
      else:
        active = ["none"]
    causes.append("+".join(active))
  return terminated, truncated, causes


def _terrain_maximum(terrain: Any) -> int:
  """Return the exclusive terrain row bound used by ``update_env_origins``."""
  maximum = getattr(terrain, "max_terrain_level", None)
  if maximum is None:
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    maximum = getattr(generator, "num_rows", None)
  if maximum is None:
    origins = getattr(terrain, "terrain_origins", None)
    maximum = origins.shape[0] if origins is not None else None
  if maximum is None or int(maximum) <= 0:
    raise ValueError("terrain curriculum audit requires a positive terrain maximum")
  return int(maximum)


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute the distance the robot walked.
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )

  # Robots that walked far enough progress to harder terrains.
  move_up = distance > terrain_generator.size[0] / 2

  # Robots that walked less than half of their required distance go to simpler
  # terrains.
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down *= ~move_up

  # Update terrain levels.
  audit = getattr(env, "_curriculum_audit", None)
  row_before: torch.Tensor | None = None
  terminated: torch.Tensor | None = None
  truncated: torch.Tensor | None = None
  termination_cause: list[str] | None = None
  terrain_maximum: int | None = None
  if audit is not None:
    row_before = terrain.terrain_levels[env_ids].clone()
    terminated, truncated, termination_cause = _termination_details(env, env_ids)
    terrain_maximum = _terrain_maximum(terrain)
  terrain.update_env_origins(env_ids, move_up, move_down)
  if audit is not None:
    assert row_before is not None
    assert terminated is not None
    assert truncated is not None
    assert termination_cause is not None
    assert terrain_maximum is not None
    audit.record(
      env_ids=env_ids,
      row_before=row_before,
      row_after=terrain.terrain_levels[env_ids],
      distance=distance,
      command_distance_threshold=torch.norm(command[env_ids, :2], dim=1)
      * env.max_episode_length_s
      * 0.5,
      terrain_maximum=terrain_maximum,
      move_up=move_up,
      move_down=move_down,
      episode_steps=env.episode_length_buf[env_ids],
      terminated=terminated,
      truncated=truncated,
      termination_cause=termination_cause,
    )

  return torch.mean(terrain.terrain_levels.float())


def terrain_levels_progress(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  promote_efficiency: float = 0.83,
  demote_efficiency: float = 0.30,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  """Terrain curriculum promoted on command-progress efficiency.

  The slopes rule (scaldp plan 2026-10-27, §1), replacing the > 4 m net
  displacement test that pyramid geometry makes unreachable from row 2. The
  episode quantities are the same ones the evaluation metric uses:
  ``commanded_path = sum_t ||cmd_xy_t|| dt`` and
  ``command_progress = sum_t dot(vel_xy_t, cmd_xy_t)/||cmd_xy_t|| dt``, both
  integrated by the ``command_progress_rate`` metric term, which runs before
  ``_reset_idx`` so the terminal step is included.

  Ordered rule per selected environment:

  1. ``reset_terminated`` (fall or illegal contact) demotes, whatever the
     episode quantities say.
  2. Not terminated and ``commanded_path < 1e-3 m`` stays; efficiency is
     undefined (``null`` in the audit), never zero.
  3. Not terminated, timed out, and ``efficiency >= promote_efficiency``
     promotes. An early termination can never promote.
  4. Not terminated and ``efficiency < demote_efficiency`` demotes.
  5. Anything else stays: ``demote_efficiency <= efficiency <
     promote_efficiency``.

  Both accumulators are cleared for the reset environments after reading,
  whatever the action; unselected environments keep theirs.
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Net displacement from the tile origin, recorded beside the progress
  # quantities so displacement-vs-tracking stays comparable in the audit.
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )

  state = progress_buffers(env)
  progress = state["command_progress"][env_ids]
  commanded_path = state["commanded_path"][env_ids]
  path_valid = commanded_path >= MIN_COMMANDED_PATH_M
  efficiency = torch.where(
    path_valid,
    progress / commanded_path.clamp_min(MIN_COMMANDED_PATH_M),
    torch.full_like(progress, float("nan")),
  )

  terminated = _selected_mask(getattr(env, "reset_terminated", None), env_ids)
  time_out = _selected_mask(getattr(env, "reset_time_outs", None), env_ids)

  promote = (
    ~terminated
    & time_out
    & path_valid
    & (efficiency >= promote_efficiency)
  )
  demote = terminated | (~terminated & path_valid & (efficiency < demote_efficiency))
  move_up = promote & ~demote
  move_down = demote & ~promote

  audit = getattr(env, "_curriculum_audit", None)
  row_before: torch.Tensor | None = None
  truncated: torch.Tensor | None = None
  termination_cause: list[str] | None = None
  terrain_maximum: int | None = None
  if audit is not None:
    row_before = terrain.terrain_levels[env_ids].clone()
    _, truncated, termination_cause = _termination_details(env, env_ids)
    terrain_maximum = _terrain_maximum(terrain)
  terrain.update_env_origins(env_ids, move_up, move_down)
  clear_progress_buffers(env, env_ids)
  if audit is not None:
    assert row_before is not None
    assert truncated is not None
    assert termination_cause is not None
    assert terrain_maximum is not None
    audit.record(
      env_ids=env_ids,
      row_before=row_before,
      row_after=terrain.terrain_levels[env_ids],
      distance=distance,
      terrain_maximum=terrain_maximum,
      move_up=move_up,
      move_down=move_down,
      episode_steps=env.episode_length_buf[env_ids],
      terminated=terminated,
      truncated=truncated,
      termination_cause=termination_cause,
      command_progress_efficiency=efficiency,
      command_progress=progress,
      commanded_path=commanded_path,
    )

  return torch.mean(terrain.terrain_levels.float())


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    # "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    # "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    # "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    # "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    # "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    # "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }


def reward_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  weight_stages: list[RewardWeightStage],
) -> torch.Tensor:
  """Update a reward term's weight based on training step stages."""
  del env_ids  # Unused.
  reward_term_cfg = env.reward_manager.get_term_cfg(reward_name)
  for stage in weight_stages:
    if env.common_step_counter > stage["step"]:
      reward_term_cfg.weight = stage["weight"]
  return torch.tensor([reward_term_cfg.weight])
