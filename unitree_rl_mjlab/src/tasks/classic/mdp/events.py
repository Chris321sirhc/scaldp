"""Event terms for the classic Ant tasks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["randomize_gravity"]


def randomize_gravity(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  magnitude_range: tuple[float, float] = (9.81, 9.81),
  max_tilt_deg: float = 0.0,
) -> None:
  """Randomize the (global) gravity vector.

  In MuJoCo-Warp ``opt.gravity`` is a single vector shared by every parallel
  world, so this cannot give each env its own gravity. It samples one new
  gravity for the whole batch: a magnitude from ``magnitude_range`` and a random
  tilt (up to ``max_tilt_deg``) away from straight down. Intended for
  ``mode="interval"`` with ``is_global_time=True`` so the pull shifts every few
  seconds while a policy is evaluated. ``env_ids`` is unused (gravity is global).

  Args:
    magnitude_range: (min, max) gravity strength in m/s^2 (Earth = 9.81,
      Moon ~= 1.62). Sampled uniformly.
    max_tilt_deg: Maximum angle the gravity vector is tilted off the -z axis,
      in a uniformly random horizontal direction. 0 keeps it straight down.
  """
  del env_ids  # Gravity is a single global vector; per-env ids do not apply.

  mag = torch.empty(1).uniform_(*magnitude_range)
  tilt = torch.empty(1).uniform_(0.0, math.radians(max_tilt_deg))
  azimuth = torch.empty(1).uniform_(0.0, 2.0 * math.pi)

  sin_t = torch.sin(tilt)
  gravity = torch.stack(
    [
      mag * sin_t * torch.cos(azimuth),
      mag * sin_t * torch.sin(azimuth),
      -mag * torch.cos(tilt),
    ],
    dim=-1,
  )  # (1, 3)

  # In-place write into the live Warp gravity array (pointer unchanged, so any
  # captured CUDA graph keeps reading the updated values).
  g_view = wp.to_torch(env.sim.wp_model.opt.gravity)
  g_view[:] = gravity.to(g_view.device, g_view.dtype)
