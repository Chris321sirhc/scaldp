"""Shared logging policy translated at the PPO launch boundary."""
import copy
import json
import math
from pathlib import Path

import yaml


def load_logging(path=None):
  default = Path(__file__).resolve().parents[3] / "configs/trudi/shared.yaml"
  if not default.exists() and path is None:
    return {}  # Standalone fork retains upstream defaults.
  if not default.exists():
    raise ValueError(
      f"Cannot load logging config {path}: shared logging defaults are missing at {default}"
    )
  block = yaml.safe_load(default.read_text())["logging"]
  if block:
    block["eval"]["enabled"] = False
    block["eval"]["reason"] = (
      "rsl_rl PPO has no in-training evaluator; fixed-protocol PPO evaluation runs "
      "post hoc via scripts/eval_ppo_reference.py"
    )
    block["checkpoint"].update(keep_final="not_applicable", slim="not_applicable")
  if path is not None:
    overlay = yaml.safe_load(Path(path).read_text())
    overlay = overlay.get("logging", overlay)
    def merge(base, updates):
      for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
          merge(base[key], value)
        else:
          base[key] = copy.deepcopy(value)
    merge(block, overlay)
  if block:
    block["checkpoint"].update(keep_final="not_applicable", slim="not_applicable")
    for section, key in (("checkpoint", "interval_transitions"), ("video", "interval_transitions"),
                         ("video", "length_frames"), ("train", "return_window_episodes")):
      value = block[section][key]
      if type(value) is not int or value <= 0:
        raise ValueError(f"logging.{section}.{key} must be a positive integer")
  if block and block["eval"]["enabled"]:
    raise ValueError("logging.eval.enabled: true is unsupported for PPO; " + block["eval"]["reason"])
  return block


def ppo_defaults(block, agent, num_envs, world_size=1):
  if not block:
    return {}
  interval = block["checkpoint"]["interval_transitions"]
  agent.save_interval = resolve_save_interval(agent, interval, num_envs, world_size)
  return {
    "video": block["video"]["enabled"],
    "video_interval": block["video"]["interval_transitions"],
    "video_length": block["video"]["length_frames"],
    "return_window_episodes": block["train"]["return_window_episodes"],
    "checkpoint_interval_transitions": interval,
  }


def resolve_save_interval(agent, interval_transitions, num_envs, world_size=1):
  """Convert a transition cadence to the PPO iteration interval rsl_rl uses."""
  transitions_per_update = agent.num_steps_per_env * num_envs * world_size
  return max(1, math.ceil(interval_transitions / transitions_per_update))


def resolved_logging(cfg, world_size=1):
  block = load_logging(cfg.logging_config)
  if not block:
    return block
  block["video"].update(enabled=cfg.video, interval_transitions=cfg.video_interval,
                        length_frames=cfg.video_length)
  block["train"]["return_window_episodes"] = cfg.return_window_episodes
  block["checkpoint"]["interval_transitions"] = (
    cfg.checkpoint_interval_transitions if cfg.checkpoint_interval_transitions is not None else
    cfg.agent.save_interval * cfg.agent.num_steps_per_env * cfg.env.scene.num_envs * world_size
  )
  block["checkpoint"]["resolved_interval_iterations"] = cfg.agent.save_interval
  block["checkpoint"]["resolved_interval_transitions"] = (
    cfg.agent.save_interval * cfg.agent.num_steps_per_env * cfg.env.scene.num_envs * world_size
  )
  block["checkpoint"].update(keep_final="not_applicable", slim="not_applicable")
  return block


def mirror_row(path, payload):
  def encode(value):
    if hasattr(value, "item"):
      return value.item()
    return {"type": type(value).__name__, "path": str(getattr(value, "_path", ""))}
  with Path(path).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(payload, default=encode) + "\n")
