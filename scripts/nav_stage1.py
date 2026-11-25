"""Shared, simulator-independent contracts for G11 Navigation Stage 1.

This module deliberately has no mjlab or LeRobot imports so dataset/protocol tests
can run on the host.  Runtime scripts import these constants instead of repeating
the 9-D/3-D, 5 Hz and matched-walker assumptions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

DATASET_NAME = "nav_stage1_offline"
CORRECTED_DATASET_NAME = "nav_stage1_corrected"
V2_CORRECTED_DATASET_NAME = "nav_stage1_v2_corrected"
SOURCE_TAGS = ("nav_flat", "nav_obstacles_flat")
TERRAINS = ("flat", "obstacles")
STATE_DIM = 9
ACTION_DIM = 3
FPS = 5
DEPTH_SHAPE = (1, 58, 87)
DEPTH_IMAGE_KEY = "observation.images.depth"
WALKER_PATH = "logs/rsl_rl/g1_velocity/2026-07-02_23-07-22_flat-ppo-lateral0"


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def resolve_model_checkpoint(path: Path) -> Path:
  """Resolve the exact model file selected by PreTrainedPolicyAction."""
  if path.is_file():
    return path
  candidates = sorted(
    path.glob("model_*.pt"), key=lambda item: int(item.stem.rsplit("_", 1)[1])
  )
  if not candidates:
    raise FileNotFoundError(f"no model_*.pt under {path}")
  return candidates[-1]


def canonical_path(value: str) -> str:
  """Normalize manifest paths without requiring them to exist on this machine."""
  return Path(value).as_posix().rstrip("/")


def validate_source(
  source_dir: Path,
  *,
  expected_tag: str,
  expected_walker: str = WALKER_PATH,
) -> dict[str, Any]:
  """Validate one neutral navigation archive before it enters Stage-1 training."""
  manifest_path = source_dir / "manifest.json"
  if not manifest_path.exists():
    raise ValueError(f"{expected_tag}: missing {manifest_path}")
  manifest = json.loads(manifest_path.read_text())
  failures: list[str] = []
  expected = {
    "expert_tag": expected_tag,
    "task_family": "navigation",
    "action_target": "high_level",
    "state_group": "state",
    "fps": FPS,
  }
  for key, value in expected.items():
    if manifest.get(key) != value:
      failures.append(f"{key}={manifest.get(key)!r}, expected {value!r}")
  walker = canonical_path(str(manifest.get("low_level_policy_path", "")))
  if walker != canonical_path(expected_walker):
    failures.append(
      f"low_level_policy_path={walker!r}, expected {canonical_path(expected_walker)!r}"
    )

  episode_paths = sorted(source_dir.glob("ep_*.npz"))
  if not episode_paths:
    failures.append("no ep_*.npz episodes")
  frame_count = 0
  for path in episode_paths:
    with np.load(path) as episode:
      required = {"depth", "state", "action", "fps"}
      missing = required - set(episode.files)
      if missing:
        failures.append(f"{path.name}: missing arrays {sorted(missing)}")
        continue
      depth, state, action = episode["depth"], episode["state"], episode["action"]
      if depth.ndim != 4 or tuple(depth.shape[1:]) != DEPTH_SHAPE:
        failures.append(f"{path.name}: depth shape {depth.shape}, expected (T,{DEPTH_SHAPE})")
      if state.ndim != 2 or state.shape[1] != STATE_DIM:
        failures.append(f"{path.name}: state shape {state.shape}, expected (T,{STATE_DIM})")
      if action.ndim != 2 or action.shape[1] != ACTION_DIM:
        failures.append(f"{path.name}: action shape {action.shape}, expected (T,{ACTION_DIM})")
      lengths = {depth.shape[0], state.shape[0], action.shape[0]}
      if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
        failures.append(f"{path.name}: inconsistent/empty frame counts")
      if int(np.asarray(episode["fps"]).item()) != FPS:
        failures.append(f"{path.name}: fps is not {FPS}")
      if not all(np.isfinite(x).all() for x in (depth, state, action)):
        failures.append(f"{path.name}: non-finite depth/state/action")
      if depth.size and (float(depth.min()) < -0.5001 or float(depth.max()) > 0.5001):
        failures.append(f"{path.name}: depth outside normalized [-0.5,0.5] range")
      if action.size and not np.any(action != 0):
        failures.append(f"{path.name}: all-zero actions")
      frame_count += int(depth.shape[0])

  if failures:
    raise ValueError(f"invalid Stage-1 source {expected_tag}: " + "; ".join(failures))
  return {
    "tag": expected_tag,
    "terrain": manifest["terrain"],
    "frames": frame_count,
    "episodes": len(episode_paths),
    "manifest": manifest,
    "manifest_sha256": sha256_file(manifest_path),
  }


def validate_sources(source_dirs: Iterable[Path], expected_walker: str = WALKER_PATH) -> list[dict]:
  by_name = {path.name: path for path in source_dirs}
  if set(by_name) != set(SOURCE_TAGS):
    raise ValueError(f"Stage-1 sources must be exactly {SOURCE_TAGS}, got {tuple(sorted(by_name))}")
  return [
    validate_source(by_name[tag], expected_tag=tag, expected_walker=expected_walker)
    for tag in SOURCE_TAGS
  ]


def depth_to_uint8_hwc(depth_chw: np.ndarray) -> np.ndarray:
  """Canonical archive ``(1,H,W) [-.5,.5]`` to DP image ``(H,W,3) uint8``."""
  if tuple(depth_chw.shape) != DEPTH_SHAPE:
    raise ValueError(f"depth shape must be {DEPTH_SHAPE}, got {depth_chw.shape}")
  gray = np.clip((depth_chw[0] + 0.5) * 255.0, 0, 255).astype(np.uint8)
  return np.repeat(gray[:, :, None], 3, axis=2)


def depth_to_policy_chw(depth: np.ndarray, quantize: bool = True) -> np.ndarray:
  """Canonical live ``(B,1,H,W)`` depth to the assembled DP image distribution."""
  if depth.ndim != 4 or tuple(depth.shape[1:]) != DEPTH_SHAPE:
    raise ValueError(f"depth shape must be (B,{DEPTH_SHAPE}), got {depth.shape}")
  image = np.clip(depth + 0.5, 0.0, 1.0)
  if quantize:
    image = np.floor(image * 255.0) / 255.0
  return np.repeat(image, 3, axis=1).astype(np.float32, copy=False)


def filter_failure_correction_episodes(
  episodes: list[tuple[Path, int, str, int]],
) -> tuple[list[tuple[Path, int]], list[dict[str, Any]]]:
  """The pre-registered nav_stage1_v2 intervention (configs/nav_stage1_v2.yaml).

  Drops every correction episode whose termination is not ``time_out``: those are
  the episodes in which the acting DP itself failed, so the teacher's labels there
  are unexecutable "recovery" targets (the P3.3 fall mechanism —
  docs/continuous/nav-stage1-failure-analysis.md). Returns the kept ``(path, length)`` pairs
  and a provenance record for every dropped episode.
  """
  kept: list[tuple[Path, int]] = []
  dropped: list[dict[str, Any]] = []
  for path, length, termination, seed in episodes:
    if termination == "time_out":
      kept.append((path, length))
    else:
      dropped.append({
        "episode": path.name,
        "seed": seed,
        "termination_reason": termination,
        "frames": length,
      })
  if not kept:
    raise ValueError("v2 filter dropped every correction episode")
  return kept, dropped


def deterministic_episode_replication(
  cells: dict[tuple[str, str], list[tuple[Path, int]]]
) -> dict[tuple[str, str], list[Path]]:
  """Balance source×terrain cells by cyclically replicating complete episodes.

  Every cell is expanded to at least the largest original cell frame count.  With
  fixed 12-second, 5 Hz navigation episodes this is exact; variable early-terminal
  episodes remain deterministic and are rejected if aggregate source balance lands
  outside the plan's 45–55% tolerance.
  """
  expected = {(s, t) for s in ("offline", "correction") for t in TERRAINS}
  if set(cells) != expected or any(not cells[key] for key in expected):
    raise ValueError(f"need non-empty cells {sorted(expected)}, got {sorted(cells)}")
  target = max(sum(length for _, length in values) for values in cells.values())
  result: dict[tuple[str, str], list[Path]] = {}
  totals: dict[tuple[str, str], int] = {}
  for key in sorted(cells):
    values = sorted(cells[key], key=lambda item: item[0].as_posix())
    chosen: list[Path] = []
    total = 0
    index = 0
    while total < target:
      path, length = values[index % len(values)]
      chosen.append(path)
      total += length
      index += 1
    result[key] = chosen
    totals[key] = total
  offline = sum(v for (source, _), v in totals.items() if source == "offline")
  correction = sum(v for (source, _), v in totals.items() if source == "correction")
  ratio = offline / (offline + correction)
  if not 0.45 <= ratio <= 0.55:
    raise ValueError(f"balanced view offline ratio {ratio:.3f} outside [0.45,0.55]")
  for source in ("offline", "correction"):
    terrain_totals = [totals[(source, terrain)] for terrain in TERRAINS]
    if min(terrain_totals) / max(terrain_totals) < 0.90:
      raise ValueError(f"{source} terrain cells differ by >10%: {terrain_totals}")
  return result
