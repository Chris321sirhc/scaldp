"""Metrics in normalized action coordinates, before term scale and offset."""
import torch
from mjlab.managers.metrics_manager import MetricsTermCfg


def _actions(env):
  actions = env.action_manager.action
  if actions.ndim != 2 or actions.shape[1] == 0:
    raise ValueError("action metrics require [num_envs, action_dim] actions")
  return actions


def _support(lower, upper):
  low = torch.as_tensor(lower, dtype=torch.float64)
  high = torch.as_tensor(upper, dtype=torch.float64)
  if low.ndim > 1 or high.ndim > 1 or low.numel() == 0 or high.numel() == 0:
    raise ValueError("action support must be scalar or nonempty per-coordinate limits")
  try:
    low, high = torch.broadcast_tensors(low, high)
  except RuntimeError as exc:
    raise ValueError("action support shapes do not match") from exc
  if not torch.isfinite(low).all() or not torch.isfinite(high).all():
    raise ValueError("action support must be finite")
  if not (high > low).all():
    raise ValueError("action support upper must exceed lower")
  return low, high


def action_abs_mean(env):
  return _actions(env).abs().mean(dim=-1)


def action_nominal_exceedance(env):
  actions = _actions(env)
  return (actions.abs() > 1.0).to(actions.dtype).mean(dim=-1)


def action_saturation(env, *, lower, upper):
  actions = _actions(env)
  low, high = _support(lower, upper)
  if low.ndim == 1 and low.numel() not in (1, actions.shape[1]):
    raise ValueError("action support width does not match action coordinates")
  low = low.to(device=actions.device, dtype=actions.dtype)
  high = high.to(device=actions.device, dtype=actions.dtype)
  tolerance = 1e-3 * (high - low) / 2
  saturated = (actions <= low + tolerance) | (actions >= high - tolerance)
  return saturated.to(actions.dtype).mean(dim=-1)


class _ActionSaturation:
  """Bind support thresholds once, when MetricsManager constructs the term."""

  def __init__(self, cfg, env):
    actions = _actions(env)
    low, high = _support(cfg.params["lower"], cfg.params["upper"])
    if low.ndim == 1 and low.numel() not in (1, actions.shape[1]):
      raise ValueError("action support width does not match action coordinates")
    low = low.to(device=actions.device, dtype=actions.dtype)
    high = high.to(device=actions.device, dtype=actions.dtype)
    tolerance = 1e-3 * (high - low) / 2
    self._near_lower = low + tolerance
    self._near_upper = high - tolerance

  def __call__(self, env, *, lower, upper):
    # Params remain serializable in config; device thresholds are instance-owned.
    del lower, upper
    actions = _actions(env)
    saturated = (actions <= self._near_lower) | (actions >= self._near_upper)
    return saturated.to(actions.dtype).mean(dim=-1)


def configure_action_metrics(env_cfg, *, lower=None, upper=None):
  """Configure before manager construction; absent support omits saturation."""
  if (lower is None) != (upper is None):
    raise ValueError("action support requires both lower and upper")
  saturation = None
  if lower is not None:
    low, high = _support(lower, upper)
    saturation = MetricsTermCfg(
      func=_ActionSaturation, params={"lower": low.tolist(), "upper": high.tolist()}
    )
  if env_cfg.metrics is None:
    env_cfg.metrics = {}
  env_cfg.metrics.update(
    action_abs_mean=MetricsTermCfg(func=action_abs_mean),
    action_nominal_exceedance=MetricsTermCfg(func=action_nominal_exceedance),
    action_saturation=saturation,
  )
