"""Simulator-independent contracts for G11 end-to-end Navigation Stage 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from nav_stage1 import (
  DEPTH_IMAGE_KEY,
  DEPTH_SHAPE,
  WALKER_PATH,
  canonical_path,
  depth_to_policy_chw,
  depth_to_uint8_hwc,
  deterministic_episode_replication,
  sha256_file,
)

DATASET_NAME = "nav_stage2_offline"
CORRECTED_DATASET_NAME = "nav_stage2_corrected"
SOURCE_TAGS = ("nav_stage2_flat", "nav_stage2_obstacles")
TERRAINS = ("flat", "obstacles")
STATE_DIM = 98
ACTION_DIM = 29
FPS = 50
HIGH_LEVEL_HOLD_TICKS = 10
STATE_SLICES = {
  "base_ang_vel": (0, 3),
  "projected_gravity": (3, 6),
  "relative_goal": (6, 9),
  "phase": (9, 11),
  "joint_pos": (11, 40),
  "joint_vel": (40, 69),
  "previous_action": (69, 98),
}


def require_stage1_acceptance(path: Path) -> dict[str, Any]:
  """Require the canonical paired Stage-1 gate before a Stage-2 run."""
  if not path.is_file():
    raise ValueError(f"missing Stage-1 acceptance summary: {path}")
  data = json.loads(path.read_text())
  if data.get("stage1_accepted") is not True or data.get("stage2_gated") is not False:
    raise ValueError(f"Stage 1 is not accepted in {path}")
  acceptance = data.get("acceptance", {})
  if set(acceptance) != set(TERRAINS) or not all(
    acceptance[terrain].get("passed") is True for terrain in TERRAINS
  ):
    raise ValueError("Stage-1 summary lacks passing flat and obstacles gates")
  corrected_hash = data.get("artifacts", {}).get("corrected_dp")
  if len(str(corrected_hash or "")) != 64:
    raise ValueError("Stage-1 summary lacks the accepted corrected-DP artifact hash")
  if len(str(data.get("walker_hash") or "")) != 64:
    raise ValueError("Stage-1 summary lacks the accepted walker hash")
  return data


def validate_source(
  source_dir: Path,
  *,
  expected_tag: str,
  expected_walker: str = WALKER_PATH,
) -> dict[str, Any]:
  manifest_path = source_dir / "manifest.json"
  if not manifest_path.is_file():
    raise ValueError(f"{expected_tag}: missing {manifest_path}")
  manifest = json.loads(manifest_path.read_text())
  expected = {
    "expert_tag": expected_tag,
    "source_kind": "offline",
    "task_family": "navigation",
    "action_target": "end_to_end",
    "state_group": "state",
    "fps": FPS,
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "high_level_hold_ticks": HIGH_LEVEL_HOLD_TICKS,
  }
  failures = [
    f"{key}={manifest.get(key)!r}, expected {value!r}"
    for key, value in expected.items() if manifest.get(key) != value
  ]
  if canonical_path(str(manifest.get("low_level_policy_path", ""))) != canonical_path(
    expected_walker
  ):
    failures.append("low_level_policy_path does not match the accepted Stage-1 walker")
  for key in (
    "stage1_summary_sha256",
    "accepted_stage1_checkpoint_sha256",
    "low_level_checkpoint_sha256",
  ):
    if len(str(manifest.get(key, ""))) != 64:
      failures.append(f"missing/invalid {key}")

  episodes = sorted(source_dir.glob("ep_*.npz"))
  if not episodes:
    failures.append("no ep_*.npz episodes")
  frames = 0
  for path in episodes:
    with np.load(path) as episode:
      missing = {"depth", "state", "action", "done", "fps"} - set(episode.files)
      if missing:
        failures.append(f"{path.name}: missing {sorted(missing)}")
        continue
      depth, state, action = episode["depth"], episode["state"], episode["action"]
      length = depth.shape[0]
      if depth.shape != (length, *DEPTH_SHAPE):
        failures.append(f"{path.name}: depth shape {depth.shape}")
      if state.shape != (length, STATE_DIM):
        failures.append(f"{path.name}: state shape {state.shape}")
      if action.shape != (length, ACTION_DIM):
        failures.append(f"{path.name}: action shape {action.shape}")
      done = episode["done"]
      if done.shape != (length,) or not length or not bool(done[-1]) or bool(done[:-1].any()):
        failures.append(f"{path.name}: invalid episode boundary")
      if int(np.asarray(episode["fps"]).item()) != FPS:
        failures.append(f"{path.name}: fps is not {FPS}")
      if not all(np.isfinite(value).all() for value in (depth, state, action)):
        failures.append(f"{path.name}: non-finite data")
      if depth.size and (float(depth.min()) < -0.5001 or float(depth.max()) > 0.5001):
        failures.append(f"{path.name}: depth outside [-0.5,0.5]")
      if action.size and not np.any(action != 0):
        failures.append(f"{path.name}: all-zero actions")
      frames += length
  if failures:
    raise ValueError(f"invalid Stage-2 source {expected_tag}: " + "; ".join(failures))
  return {
    "tag": expected_tag,
    "terrain": manifest["terrain"],
    "frames": frames,
    "episodes": len(episodes),
    "manifest": manifest,
    "manifest_sha256": sha256_file(manifest_path),
  }


def validate_sources(
  source_dirs: Iterable[Path], expected_walker: str = WALKER_PATH
) -> list[dict[str, Any]]:
  by_name = {path.name: path for path in source_dirs}
  if set(by_name) != set(SOURCE_TAGS):
    raise ValueError(f"Stage-2 sources must be exactly {SOURCE_TAGS}, got {tuple(by_name)}")
  return [
    validate_source(by_name[tag], expected_tag=tag, expected_walker=expected_walker)
    for tag in SOURCE_TAGS
  ]


__all__ = [
  "ACTION_DIM", "CORRECTED_DATASET_NAME", "DATASET_NAME", "DEPTH_IMAGE_KEY",
  "DEPTH_SHAPE", "FPS", "HIGH_LEVEL_HOLD_TICKS", "SOURCE_TAGS", "STATE_DIM",
  "STATE_SLICES", "TERRAINS", "WALKER_PATH", "depth_to_policy_chw",
  "depth_to_uint8_hwc", "deterministic_episode_replication", "require_stage1_acceptance",
  "sha256_file", "validate_source", "validate_sources",
]
