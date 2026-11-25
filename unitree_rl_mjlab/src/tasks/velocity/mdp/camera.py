"""Depth-camera observation terms (PHP-Parkour style).

Mirrors the depth preprocessing of *Perceptive Humanoid Parkour* (PHP):
clip depth to ``[near, far]`` metres, then normalize to ``[-0.5, 0.5]`` via
``(d - near) / (far - near) - 0.5``. Output is CNN-ready ``(B, 1, H, W)``.

The structure follows mjlab's own ``manipulation.mdp.camera_depth`` (which
normalizes to ``[0, 1]``); only the normalization convention is changed to
match PHP, plus an optional crop. PHP's 7-step depth-latent latency queue is
intentionally omitted here so the term stays stateless.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import CameraSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["camera_depth"]


def camera_depth(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  near: float = 0.3,
  far: float = 3.0,
  crop: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
  """PHP-style depth observation in CNN format ``(B, 1, H, W)``.

  Args:
    sensor_name: Name of the ``CameraSensorCfg`` (depth-enabled) in the scene.
    near: Near clip distance in metres (PHP: 0.3).
    far: Far clip distance in metres (PHP: 3.0).
    crop: Optional ``(top, bottom, left, right)`` pixel crop applied after
      normalization (PHP crops the rendered frame before resize).
  """
  sensor: CameraSensor = env.scene[sensor_name]
  depth = sensor.data.depth  # (B, H, W, 1)
  assert depth is not None, f"Camera '{sensor_name}' has no depth data"
  depth = depth.permute(0, 3, 1, 2)  # (B, 1, H, W)
  depth = torch.clamp(depth, min=near, max=far)
  depth = (depth - near) / (far - near) - 0.5
  if crop is not None:
    top, bottom, left, right = crop
    h, w = depth.shape[2], depth.shape[3]
    depth = depth[:, :, top : h - bottom, left : w - right]
  return depth
