"""Build the balanced P3.2 locomotion offline+correction fine-tuning view (O5 A1).

Locomotion analogue of ``assemble_nav_correction.py``: validates the four
privileged-correction rounds written by ``collect_loco_correction.py``, applies
the pre-declared A1 pre-fall trim (``configs/eval_o5_amendment_nas1.yaml``,
``correction_assembly``), balances offline vs correction per terrain by complete
deterministic episode replication, and assembles the DP-ready image view.

Runs in the lerobot-dp container (locally via podman, on JUWELS via
``containers/juwels-assemble.sh PROFILE=loco_corrected``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from assemble_lerobot import _build
from nav_stage1 import sha256_file

STATE_DIM = 98
ACTION_DIM = 29
FPS = 50
DEPTH_SHAPE = (1, 58, 87)
TERRAINS = ("flat", "rough", "pyramid", "inverted")
# O5 correction.teachers: flat labels come from the blind expert, the rest from
# the terrain's privileged expert.
TEACHER_MODES = {"flat": "blind", "rough": "privileged",
                 "pyramid": "privileged", "inverted": "privileged"}
# merged_locomotion offline sources per terrain (rough has both expert modes).
OFFLINE_TAGS = {
  "flat": ("flat_blind",),
  "rough": ("rough_blind", "rough_privileged"),
  "pyramid": ("pyramid_privileged",),
  "inverted": ("inverted_privileged",),
}
DATASET_NAME = "loco_corrected"
MIN_CORRECTION_SEED = 40000  # evaluation seeds live at 30000+; never overlap


def _episode_length(path: Path) -> int:
  with np.load(path) as episode:
    return int(episode["depth"].shape[0])


def _load_trim_declaration(amendment_path: Path) -> tuple[int, int, dict]:
  """Return (trim_ticks, min_len, declaration) from the ratified A1 amendment."""
  data = yaml.safe_load(amendment_path.read_text())
  if data.get("ratified") is not True:
    raise ValueError(f"{amendment_path}: amendment is not ratified")
  block = data.get("correction_assembly") or {}
  if block.get("fall_episode_handling") != "prefall_trim":
    raise ValueError(f"{amendment_path}: fall_episode_handling must be prefall_trim")
  trim = int(block["trim_ticks_before_fall"])
  min_len = int(block["min_episode_len_after_trim"])
  declaration = {
    "amendment": amendment_path.as_posix(),
    "amendment_sha256": sha256_file(amendment_path),
    "ratified_on": str(data.get("ratified_on")),
    **block,
  }
  return trim, min_len, declaration


def _validate_offline_source(directory: Path, terrain: str, tag: str) -> dict:
  manifest_path = directory / "manifest.json"
  if not manifest_path.exists():
    raise ValueError(f"missing offline manifest {manifest_path}")
  manifest = json.loads(manifest_path.read_text())
  expected = {"expert_tag": tag, "terrain": terrain, "fps": FPS}
  for key, value in expected.items():
    if manifest.get(key) != value:
      raise ValueError(f"{tag}: {key}={manifest.get(key)!r}, expected {value!r}")
  if len(str(manifest.get("checkpoint_sha256", ""))) != 64:
    raise ValueError(f"{tag}: missing/invalid checkpoint_sha256")
  episodes = sorted(directory.glob("ep_*.npz"))
  if not episodes:
    raise ValueError(f"{tag}: no ep_*.npz episodes")
  with np.load(episodes[0]) as episode:
    if (tuple(episode["depth"].shape[1:]) != DEPTH_SHAPE
        or episode["state"].shape[1] != STATE_DIM
        or episode["action"].shape[1] != ACTION_DIM):
      raise ValueError(f"{tag}: incompatible depth/state/action shapes")
  return {"tag": tag, "manifest_sha256": sha256_file(manifest_path),
          "num_episodes": len(episodes)}


def _validate_correction_round(
  root: Path, terrain: str
) -> tuple[list[tuple[Path, int, str, int]], dict]:
  """Validate one correction round; return (path, length, termination, seed) + manifest."""
  directory = root / f"correction_{terrain}"
  manifest_path = directory / "manifest.json"
  if not manifest_path.exists():
    raise ValueError(f"missing correction manifest {manifest_path}")
  manifest = json.loads(manifest_path.read_text())
  expected = {
    "source_kind": "correction",
    "task_family": "locomotion",
    "terrain": terrain,
    "teacher_mode": TEACHER_MODES[terrain],
    "state_group": "actor",
    "fps": FPS,
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "num_episodes_requested": 20,
  }
  for key, value in expected.items():
    if manifest.get(key) != value:
      raise ValueError(f"{directory.name}: {key}={manifest.get(key)!r}, expected {value!r}")
  for key in ("teacher_checkpoint_sha256", "dp_checkpoint_sha256"):
    if len(str(manifest.get(key, ""))) != 64:
      raise ValueError(f"{directory.name}: missing/invalid {key}")
  contract = manifest.get("server_contract") or {}
  if contract.get("n_action_steps") != 1:
    raise ValueError(f"{directory.name}: A1 requires server n_action_steps=1, "
                     f"got {contract.get('n_action_steps')!r}")
  if contract.get("state_dim") != STATE_DIM or contract.get("action_dim") != ACTION_DIM:
    raise ValueError(f"{directory.name}: server contract dims mismatch")

  result = []
  distinct = False
  seeds: set[int] = set()
  for path in sorted(directory.glob("ep_*.npz")):
    with np.load(path) as episode:
      depth, state = episode["depth"], episode["state"]
      teacher, executed = episode["action"], episode["executed_action"]
      length = depth.shape[0]
      if (depth.shape != (length, *DEPTH_SHAPE)
          or state.shape != (length, STATE_DIM) or teacher.shape != (length, ACTION_DIM)
          or executed.shape != (length, ACTION_DIM)):
        raise ValueError(f"{path}: incompatible depth/state/action shapes")
      done = episode["done"]
      if done.shape != (length,) or not bool(done[-1]) or bool(done[:-1].any()):
        raise ValueError(f"{path}: invalid episode termination boundary")
      termination = str(np.asarray(episode["termination_reason"]).item())
      if termination not in ("fell_over", "time_out"):
        raise ValueError(f"{path}: unexpected termination {termination!r}")
      seed = int(np.asarray(episode["seed"]).item())
      if seed < MIN_CORRECTION_SEED:
        raise ValueError(f"{path}: seed {seed} inside the evaluation seed range")
      if seed in seeds:
        raise ValueError(f"{directory}: duplicate correction seed {seed}")
      seeds.add(seed)
      if not all(np.isfinite(value).all() for value in (depth, state, teacher, executed)):
        raise ValueError(f"{path}: non-finite values")
      if not np.any(teacher != 0):
        raise ValueError(f"{path}: all-zero teacher labels")
      distinct |= not np.allclose(teacher, executed)
      result.append((path, length, termination, seed))
  if len(result) != 20:
    raise ValueError(f"{directory}: canonical correction round requires exactly 20 episodes")
  if not distinct:
    raise ValueError(f"{directory}: teacher labels never differ from executed DP actions")
  return result, manifest


def _trim_correction_episodes(
  validated: list[tuple[Path, int, str, int]],
  staging_dir: Path,
  trim_ticks: int,
  min_len: int,
) -> tuple[list[tuple[Path, int]], list[dict]]:
  """Write pre-fall-trimmed copies into ``staging_dir``; return kept + records."""
  staging_dir.mkdir(parents=True, exist_ok=True)
  kept: list[tuple[Path, int]] = []
  records: list[dict] = []
  for path, length, termination, seed in validated:
    keep = length - trim_ticks if termination == "fell_over" else length
    record = {"episode": path.name, "seed": seed, "termination": termination,
              "raw_len": length, "kept_len": keep}
    if keep < min_len:
      record["dropped"] = True
      records.append(record)
      continue
    staged = staging_dir / path.name
    with np.load(path) as episode:
      done = np.zeros(keep, dtype=np.bool_)
      done[-1] = True
      arrays = {
        key: np.asarray(episode[key][:keep])
        for key in ("depth", "state", "action", "executed_action")
      }
      passthrough = {
        key: np.asarray(episode[key])
        for key in ("termination_reason", "terrain", "mode", "expert_tag",
                    "seed", "episode_index", "fps")
      }
    np.savez(staged, **arrays, done=done, **passthrough)
    kept.append((staged, keep))
    records.append(record)
  if not kept:
    raise ValueError(f"{staging_dir}: no correction episodes survive the trim")
  return kept, records


def deterministic_episode_replication(
  cells: dict[tuple[str, str], list[tuple[Path, int]]]
) -> dict[tuple[str, str], list[Path]]:
  """Balance source×terrain cells by cyclically replicating complete episodes.

  Locomotion copy of ``nav_stage1.deterministic_episode_replication`` (that one
  hardcodes the navigation terrains; it stays untouched for reproducibility).
  Same invariants: every cell expands to at least the largest original cell's
  frame count, aggregate offline share within [0.45, 0.55], per-source terrain
  totals within 10%.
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


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--offline-root", type=Path, required=True,
                      help="merged_locomotion collection root (logs/collect).")
  parser.add_argument("--correction-root", type=Path, required=True)
  parser.add_argument("--out-root", type=Path, default=Path("datasets/lerobot_dp"))
  parser.add_argument("--amendment", type=Path,
                      default=Path("configs/eval_o5_amendment_nas1.yaml"))
  parser.add_argument("--repo-prefix", default="scaldp")
  args = parser.parse_args()

  trim_ticks, min_len, trim_declaration = _load_trim_declaration(args.amendment)

  staging_root = args.out_root / f"_staging_{DATASET_NAME}"
  if staging_root.exists():
    shutil.rmtree(staging_root)

  cells: dict[tuple[str, str], list[tuple[Path, int]]] = {}
  task_by_path: dict[Path, str] = {}
  offline_info = []
  correction_manifests = []
  trim_records: dict[str, list[dict]] = {}
  dp_hashes = set()
  for terrain in TERRAINS:
    offline: list[tuple[Path, int]] = []
    for tag in OFFLINE_TAGS[terrain]:
      directory = args.offline_root / tag
      offline_info.append(_validate_offline_source(directory, terrain, tag))
      for path in sorted(directory.glob("ep_*.npz")):
        offline.append((path, _episode_length(path)))
        task_by_path[path] = f"offline:{tag}"
    cells[("offline", terrain)] = offline

    validated, manifest = _validate_correction_round(args.correction_root, terrain)
    dp_hashes.add(manifest["dp_checkpoint_sha256"])
    kept, records = _trim_correction_episodes(
      validated, staging_root / f"correction_{terrain}", trim_ticks, min_len,
    )
    cells[("correction", terrain)] = kept
    trim_records[terrain] = records
    for path, _ in kept:
      task_by_path[path] = f"correction:{terrain}"
    manifest_path = args.correction_root / f"correction_{terrain}" / "manifest.json"
    correction_manifests.append({
      "terrain": terrain,
      "manifest_sha256": sha256_file(manifest_path),
      "manifest": manifest,
    })
  if len(dp_hashes) != 1:
    raise ValueError(f"correction rounds cite different DP checkpoints: {sorted(dp_hashes)}")

  selected = deterministic_episode_replication(cells)
  episodes: list[tuple[Path, str]] = []
  frame_totals = {}
  for (source, terrain), paths in sorted(selected.items()):
    frame_totals[f"{source}:{terrain}"] = sum(_episode_length(path) for path in paths)
    episodes.extend((path, task_by_path[path]) for path in paths)

  root = args.out_root / DATASET_NAME
  frames, num_episodes = _build(
    f"{args.repo_prefix}/{DATASET_NAME}", root, episodes, FPS,
    flatten_depth=False, depth_as_image=True,
  )
  offline_frames = sum(v for key, v in frame_totals.items() if key.startswith("offline:"))
  provenance = {
    "schema_version": 1,
    "profile": DATASET_NAME,
    "dataset_name": DATASET_NAME,
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "fps": FPS,
    "dp_checkpoint_sha256": next(iter(dp_hashes)),
    "balance_method": "complete deterministic episode replication",
    "fall_episode_handling": trim_declaration,
    "trim_records": trim_records,
    "offline_frame_ratio": offline_frames / frames,
    "frame_totals": frame_totals,
    "num_frames": frames,
    "num_episodes": num_episodes,
    "offline_sources": offline_info,
    "correction_sources": correction_manifests,
  }
  (root / "provenance.json").write_text(json.dumps(provenance, indent=2))
  shutil.rmtree(staging_root)
  print(f"[assemble-loco-correction] frames={frames} episodes={num_episodes} "
        f"cells={frame_totals}")
  print(f"[assemble-loco-correction] offline ratio="
        f"{provenance['offline_frame_ratio']:.3f} trim={trim_ticks} min_len={min_len}")
  print("[assemble-loco-correction] RESULT: PASS")


if __name__ == "__main__":
  main()
