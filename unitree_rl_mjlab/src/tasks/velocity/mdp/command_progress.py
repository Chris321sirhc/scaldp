"""Command-progress projection shared by curriculum, reward and evaluation.

One helper owns the projection of body-frame planar velocity onto the commanded
direction. The curriculum rule (`curriculums.terrain_levels_progress`), the
anti-loitering reward (`rewards.command_progress_deficit`) and scaldp's travel
instrumentation all call it; none of them restates the formula.

This module is part of the fork and imports no scaldp code. The dependency
points from the scaldp adapter into this package, never the reverse.
"""

from __future__ import annotations

from typing import Any

import torch

# Below this commanded speed a step's projection is undefined; both the rate
# and the commanded path contribute zero for that step, which is the same
# statement from the numerator and the denominator side.
MIN_COMMANDED_SPEED = 1e-6

# An episode whose commanded path integrates to less than this has no defined
# efficiency (0/0 is not an efficiency of zero). Matches scaldp's
# `stratified.MIN_COMMANDED_PATH_M`; the value is duplicated by design because
# the fork cannot import scaldp.
MIN_COMMANDED_PATH_M = 1e-3

# Attribute the per-env episode accumulators are stored under on the
# environment. Stored on the env, not in a module global, so a second env in
# the same process (evaluation, playback) keeps its own state.
PROGRESS_STATE_ATTR = "_command_progress_state"

_STATE_FIELDS = ("command_progress", "commanded_path")


def commanded_speed_and_progress(
  command_xy: torch.Tensor, body_lin_vel_xy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return per-env commanded speed and signed command-progress rate.

  Args:
    command_xy: Planar command in the body frame, shape ``(N, 2)``.
    body_lin_vel_xy: Planar body-frame linear velocity, shape ``(N, 2)``.

  Returns:
    ``(commanded_speed, progress_rate)``: ``||command_xy||`` and its projection
    ``(vel . cmd) / ||cmd||``. Both are zero, never NaN, where the command is
    at or below ``MIN_COMMANDED_SPEED``: such a step contributes nothing to the
    numerator and nothing to the denominator.
  """
  speed = torch.linalg.vector_norm(command_xy, dim=-1)
  projected = (body_lin_vel_xy * command_xy).sum(dim=-1) / speed.clamp_min(
    MIN_COMMANDED_SPEED
  )
  rate = torch.where(
    speed > MIN_COMMANDED_SPEED, projected, torch.zeros_like(projected)
  )
  return speed, rate


def progress_buffers(env: Any) -> dict[str, torch.Tensor]:
  """Return the per-env episode accumulators, creating them on first use.

  Holds ``command_progress`` (signed metres) and ``commanded_path`` (metres),
  both integrated by the ``command_progress_rate`` metric term. Zero-initialized
  on the environment's device.
  """
  state = getattr(env, PROGRESS_STATE_ATTR, None)
  if state is None:
    state = {
      name: torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
      for name in _STATE_FIELDS
    }
    setattr(env, PROGRESS_STATE_ATTR, state)
  return state


def clear_progress_buffers(env: Any, env_ids: torch.Tensor) -> bool:
  """Zero the accumulators of the selected environments.

  Returns whether buffers existed at all. Unselected environments keep theirs,
  so a subset reset never wipes an unrelated episode's integral. Used by the
  curriculum term after every read and by scaldp's first-episode guard when it
  suppresses an artificially shortened episode.
  """
  state = getattr(env, PROGRESS_STATE_ATTR, None)
  if state is None:
    return False
  for name in _STATE_FIELDS:
    state[name][env_ids] = 0.0
  return True


def command_progress_rate(
  env: Any, command_name: str
) -> torch.Tensor:
  """Metric term: integrate the episode accumulators, return the current rate.

  Registered as the slopes-only ``command_progress_rate`` metric. Runs every
  step before ``_reset_idx``, so the terminal step enters the episode totals
  before the curriculum reads them, and publishes as
  ``Episode_Metrics/command_progress_rate`` the per-episode mean of the
  instantaneous signed rate the manager computes from the returns here.
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None
  asset = env.scene["robot"]
  speed, rate = commanded_speed_and_progress(
    command[:, :2], asset.data.root_link_lin_vel_b[:, :2]
  )
  state = progress_buffers(env)
  state["command_progress"] += rate * env.step_dt
  state["commanded_path"] += speed * env.step_dt
  return rate
