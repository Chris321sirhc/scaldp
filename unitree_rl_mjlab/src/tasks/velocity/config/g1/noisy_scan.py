"""Height-scan observations corrupted with the measured error model of the FFS
terrain reconstructor (mjlab_stereo_ffs, DAgger-2 checkpoint).

The plain recipe trains with iid Unoise(+-0.10) on the scan, yet teachers remain
brittle to the reconstructor's 2-3 cm error — because that error is STRUCTURED:
spatially blurred step edges and localized spikes where scan rays cross the
robot's own legs. Two models reproduce that structure; both leave missed rays
(sentinel = max_distance) untouched, since blurring the 5 m sentinel into its
neighbors would create artifacts the reconstructor never makes.

`sigma_map` below is the reconstructor's measured per-ray error std on held-out
terrain, shipped as recon_sigma.npz.
"""

from __future__ import annotations

import math
import os
import weakref
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from mjlab.envs.mdp import height_scan
from mjlab.managers import ManagerTermBase

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.observation_manager import ObservationTermCfg

_SIGMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recon_sigma.npz")
_SIGMA: torch.Tensor | None = None
_KERNEL: torch.Tensor | None = None
GRID_HW = (11, 17)  # rows=y, cols=x (rear -> front); meshgrid indexing="xy" flatten


def _sigma(device: torch.device) -> torch.Tensor:
  global _SIGMA
  if _SIGMA is None or _SIGMA.device != device:
    _SIGMA = torch.as_tensor(
      np.load(_SIGMA_PATH)["sigma"], dtype=torch.float32, device=device
    )
  return _SIGMA


def _kernel(device: torch.device) -> torch.Tensor:
  global _KERNEL
  if _KERNEL is None or _KERNEL.device != device:
    _KERNEL = torch.full((1, 1, 3, 3), 1.0 / 9.0, device=device)
  return _KERNEL


def _blur_mix(
  base: torch.Tensor, miss: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
  """Mix the scan grid with its 3x3 box blur by `alpha`, softening step edges.

  Args:
    base: Raw scan, shape [B, N].
    miss: Sentinel mask, shape [B, N]; those rays are zero-filled so the blur
      does not smear the sentinel into its neighbors.
    alpha: Blur weight, broadcastable to [B, 1, 1, 1].

  Returns:
    The mixed grid, shape [B, 1, h, w].
  """
  h, w = GRID_HW
  assert h * w == base.shape[1], f"GRID_HW {GRID_HW} does not match {base.shape[1]} rays"
  g = base.clone()
  g[miss] = 0.0
  grid = g.reshape(-1, 1, h, w)
  blurred = F.conv2d(F.pad(grid, (1, 1, 1, 1), mode="replicate"), _kernel(base.device))
  return (1.0 - alpha) * grid + alpha * blurred


def height_scan_noisy(
  env,
  sensor_name: str,
  blur_min: float = 0.3,
  blur_max: float = 0.8,
  gain_min: float = 0.5,
  gain_max: float = 1.5,
  transient_p: float = 0.02,
  offset: float = 0.0,
) -> torch.Tensor:
  """height_scan corrupted by an iid-per-step reconstructor-error model.

  Blurs the grid by alpha ~ U(blur_min, blur_max), adds per-ray Gaussian noise of
  std sigma_map * U(gain_min, gain_max), and with probability `transient_p` per
  step scales that noise 3x (the post-reset / recovery analog).

  Returns one value per ray, shape [B, N].
  """
  base = height_scan(env, sensor_name=sensor_name, offset=offset)
  B, N = base.shape
  device = base.device
  miss = base >= env.scene[sensor_name].cfg.max_distance - 1e-3

  alpha = torch.rand(B, 1, 1, 1, device=device) * (blur_max - blur_min) + blur_min
  grid = _blur_mix(base, miss, alpha)

  s = torch.rand(B, 1, device=device) * (gain_max - gain_min) + gain_min
  burst = (torch.rand(B, 1, device=device) < transient_p).float() * 2.0 + 1.0
  eps = torch.randn(B, N, device=device) * _sigma(device).unsqueeze(0) * s * burst

  return torch.where(miss, base, grid.reshape(B, N) + eps)


##
# v2 — Miki-style temporally-persistent corruption.
##

_MODE_P = (0.60, 0.30, 0.10)  # nominal / offset / failure
_FIELD_SCALE = (0.5, 2.0, 4.0)  # x sigma_map, for the frozen bias field
_GLOBAL_OFF = (0.00, 0.08, 0.15)  # +- uniform global z-offset (m)
_BLUR_RANGE = ((0.2, 0.5), (0.4, 0.9), (0.8, 1.0))
_WHITE_GAIN = (0.3, 0.5, 1.5)  # x sigma_map, resampled per step

_COARSE_HW = (3, 5)  # the bias field is drawn here, then upsampled to GRID_HW

# One profile per env instance, shared by the scan term and its sigma channel.
# Weak keys so a discarded env's state is collected with it.
_PROFILES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _field_shape_std(device: torch.device) -> torch.Tensor:
  """Per-ray std of the upsampled unit bias field, shape [N].

  The field is a bilinear upsample of iid N(0, 1) coarse nodes, so it is a fixed
  linear map W of independent unit-variance inputs and its per-ray variance is
  ``sum_j W[ray, j]**2`` — below unity everywhere except at the coarse nodes.
  Recovering W by upsampling the identity keeps the sigma channel honest.
  """
  ch, cw = _COARSE_HW
  basis = torch.eye(ch * cw, device=device).reshape(ch * cw, 1, ch, cw)
  weights = F.interpolate(basis, size=GRID_HW, mode="bilinear", align_corners=True)
  return weights.reshape(ch * cw, -1).pow(2).sum(0).sqrt()


class _ScanNoiseProfile:
  """Per-episode corruption profile for the persistent scan-noise model.

  Holds the frozen bias field, blur weight and white-noise gain, plus the scale
  factors needed to report the corruption's per-ray std. Resampled on reset.
  """

  def __init__(self, num_envs: int, num_rays: int, device: torch.device):
    self.device = device
    self.sigma = _sigma(device)
    self.shape_std = _field_shape_std(device)
    self.bias = torch.zeros(num_envs, num_rays, device=device)
    self.alpha = torch.zeros(num_envs, 1, 1, 1, device=device)
    self.white_gain = torch.zeros(num_envs, 1, device=device)
    self.bias_scale = torch.zeros(num_envs, 1, device=device)
    self.offset_mag = torch.zeros(num_envs, 1, device=device)
    # Seed every env so the first observation reports the same quantity as
    # every later one, before any reset has run.
    self.resample(slice(None))

  def resample(self, env_ids: torch.Tensor | slice | None) -> None:
    """Freeze a new corruption profile for `env_ids`."""
    if env_ids is None:
      env_ids = slice(None)
    n = self.bias[env_ids].shape[0]
    if n == 0:
      return
    device = self.device
    h, w = GRID_HW
    ch, cw = _COARSE_HW

    mode = torch.multinomial(torch.tensor(_MODE_P, device=device), n, replacement=True)
    fs = torch.tensor(_FIELD_SCALE, device=device)[mode]
    go = torch.tensor(_GLOBAL_OFF, device=device)[mode]
    blo = torch.tensor([r[0] for r in _BLUR_RANGE], device=device)[mode]
    bhi = torch.tensor([r[1] for r in _BLUR_RANGE], device=device)[mode]
    wg = torch.tensor(_WHITE_GAIN, device=device)[mode]

    # Smooth bias: coarse gaussian field, bilinear-upsampled to the scan grid.
    coarse = torch.randn(n, 1, ch, cw, device=device)
    field = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=True)
    field = field.reshape(n, h * w) * self.sigma.unsqueeze(0) * fs.unsqueeze(1)
    field = field + (torch.rand(n, 1, device=device) * 2 - 1) * go.unsqueeze(1)

    u = torch.rand(n, 1, 1, 1, device=device)
    blo, bhi = blo.view(n, 1, 1, 1), bhi.view(n, 1, 1, 1)

    self.bias[env_ids] = field
    self.alpha[env_ids] = u * (bhi - blo) + blo
    self.white_gain[env_ids] = wg.unsqueeze(1)
    self.bias_scale[env_ids] = fs.unsqueeze(1)
    self.offset_mag[env_ids] = go.unsqueeze(1)

  def per_ray_std(self) -> torch.Tensor:
    """Std of the corruption this episode's profile injects, shape [B, N].

    The three independent contributions are the per-step white residual, the
    frozen bias field, and the global z-offset (uniform on +-offset_mag, so its
    std is offset_mag / sqrt(3)). This describes the *distribution* the profile
    draws from, which is what a calibrated uncertainty head predicts — not the
    realized draw, which no such head can know.
    """
    white = self.white_gain * self.sigma.unsqueeze(0)
    field = self.bias_scale * self.sigma.unsqueeze(0) * self.shape_std.unsqueeze(0)
    offset = self.offset_mag / math.sqrt(3.0)
    return torch.sqrt(white.pow(2) + field.pow(2) + offset.pow(2))


def _profile(env, num_rays: int) -> _ScanNoiseProfile:
  """Get (or build) the corruption profile shared by this env's scan terms."""
  prof = _PROFILES.get(env)
  if prof is None or prof.bias.shape != (env.num_envs, num_rays):
    prof = _ScanNoiseProfile(env.num_envs, num_rays, torch.device(env.device))
    _PROFILES[env] = prof
  return prof


class height_scan_noisy_v2(ManagerTermBase):
  """height_scan corrupted by a temporally-PERSISTENT error model.

  Each episode freezes a corruption profile — a mode drawn 60/30/10 from
  nominal / large-offset / failure, a smooth spatial bias field, and a blur
  alpha — and adds only a small sigma_map-shaped white residual per step.

  v1's iid corruption was resampled every step, so policies learned to filter it
  and came out MORE brittle to the reconstructor's persistent error (closed-loop
  falls 0.78 -> 1.56 per 1k). Making the error stick is the Miki et al. (Science
  Robotics 2022) recipe.

  Pair with :class:`height_scan_noise_sigma` to expose the corruption's per-ray
  std; both terms share one profile, so declaration order does not matter.

  Returns one value per ray, shape [B, N].
  """

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self._sensor_name = cfg.params["sensor_name"]
    self._profile = _profile(env, env.scene[self._sensor_name].num_rays)

  def reset(self, env_ids: torch.Tensor | slice | None) -> None:
    self._profile.resample(env_ids)

  def __call__(self, env, sensor_name: str, offset: float = 0.0) -> torch.Tensor:
    base = height_scan(env, sensor_name=sensor_name, offset=offset)
    B, N = base.shape
    prof = self._profile
    miss = base >= env.scene[sensor_name].cfg.max_distance - 1e-3

    grid = _blur_mix(base, miss, prof.alpha)
    white = prof.sigma.unsqueeze(0) * prof.white_gain
    eps = torch.randn(B, N, device=base.device) * white
    return torch.where(miss, base, grid.reshape(B, N) + prof.bias + eps)


class height_scan_noise_sigma(ManagerTermBase):
  """Per-ray std of the corruption injected by :class:`height_scan_noisy_v2`.

  The train-time stand-in for the reconstructor's calibrated sigma head, in the
  same per-ray layout the student receives at deployment.

  Returns one value per ray, shape [B, N].
  """

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    sensor_name = cfg.params["sensor_name"]
    self._profile = _profile(env, env.scene[sensor_name].num_rays)

  def __call__(self, env, sensor_name: str) -> torch.Tensor:
    del env, sensor_name  # Profile is resolved at construction.
    return self._profile.per_ray_std()
