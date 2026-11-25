"""Assemble per-episode ``.npz`` dumps into LeRobotDataset(s) (G11 Phase 1, P1.3).

Runs in the isolated **lerobot-dp container** (torch 2.10, lerobot 0.4.4), NOT the
sim image — lerobot forces torch 2.10 while the sim pins 2.12 (decision P0.3
ISOLATE). Reads the neutral intermediates written by ``scripts/collect_expert.py``
and builds:

* one **per-expert** LeRobotDataset per collected tag, and
* one **merged** multi-expert dataset carrying an episode-level ``terrain``/``mode``
  tag (encoded as the per-frame ``task`` string, e.g. ``rough_privileged``).

Depth is stored as a lossless multi-dim ``float32`` feature ``(1, 58, 87)`` (no
video codec), matching the P0.3 seam decision.

Run in the lerobot-dp container (built from ``containers/lerobot/``; see
``docs/current/deploy.md``). Locally with podman:

    podman run --rm \
      -v "$PWD/scripts:/workspace/scripts" \
      -v "$PWD/logs/collect:/workspace/collect" \
      -v "$PWD/datasets:/workspace/datasets" \
      -w /workspace lerobot-dp:latest \
      python /workspace/scripts/assemble_lerobot.py \
        --collect-root /workspace/collect --out-root /workspace/datasets

On the cluster this was wrapped by ``containers/juwels-assemble.sh`` (login node),
retired 2026-08-13 into ``containers/retired/juwels/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from nav_stage1 import (
  DATASET_NAME as NAV_STAGE1_DATASET_NAME,
  DEPTH_IMAGE_KEY,
  SOURCE_TAGS as NAV_STAGE1_SOURCE_TAGS,
  WALKER_PATH as NAV_STAGE1_WALKER_PATH,
  depth_to_uint8_hwc,
  validate_sources as validate_nav_stage1_sources,
)
from nav_stage2 import (
  DATASET_NAME as NAV_STAGE2_DATASET_NAME,
  SOURCE_TAGS as NAV_STAGE2_SOURCE_TAGS,
  validate_sources as validate_nav_stage2_sources,
)


def _episode_paths(expert_dir: Path) -> list[Path]:
  return sorted(expert_dir.glob("ep_*.npz"))


def _discover_experts(collect_root: Path, only: list[str] | None) -> list[Path]:
  dirs = [d for d in sorted(collect_root.iterdir()) if d.is_dir() and _episode_paths(d)]
  if only:
    wanted = set(only)
    dirs = [d for d in dirs if d.name in wanted]
    missing = wanted - {d.name for d in dirs}
    if missing:
      raise SystemExit(f"[assemble] no episodes found for experts: {sorted(missing)}")
  if not dirs:
    raise SystemExit(f"[assemble] no expert dumps under {collect_root}")
  return dirs


# depth_as_image: store depth as a LeRobot **image** feature (uint8 (H,W,3), PNG) under
# ``observation.images.depth`` so LeRobot types it VISUAL and stock resnet18 encodes it
# (LeRobot's per-channel image stats + /255 normalization only trigger for dtype
# 'image'/'video'). Depth [-0.5,0.5] -> uint8 [0,255]: 8-bit is how vision policies
# usually consume depth (a first-run simplification vs the lossless-float archive).
# Otherwise depth stays a float32 feature that LeRobot flattens as STATE (no CNN).
_DP_DEPTH_KEY = DEPTH_IMAGE_KEY


def _depth_to_uint8_hwc(depth_chw: np.ndarray) -> np.ndarray:
  """(1,H,W) float depth in [-0.5,0.5] -> (H,W,3) uint8 in [0,255]."""
  return depth_to_uint8_hwc(depth_chw)


def _features(depth_shape, state_dim: int, action_dim: int, flatten_depth: bool,
              depth_as_image: bool):
  if depth_as_image:
    h, w = int(depth_shape[-2]), int(depth_shape[-1])
    depth_feat = {_DP_DEPTH_KEY: {"dtype": "image", "shape": (h, w, 3),
                                  "names": ["height", "width", "channel"]}}
  else:
    dshape = (int(np.prod(depth_shape)),) if flatten_depth else tuple(int(x) for x in depth_shape)
    depth_feat = {"observation.depth": {"dtype": "float32", "shape": dshape, "names": None}}
  return {
    **depth_feat,
    "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
    "action": {"dtype": "float32", "shape": (action_dim,), "names": None},
  }


def _build(
  repo_id: str,
  root: Path,
  episodes: Iterable[tuple[Path, str]],
  fps: int,
  flatten_depth: bool,
  depth_as_image: bool = False,
) -> tuple[int, int]:
  """Create a LeRobotDataset from ``(npz_path, task_tag)`` episodes. Returns
  ``(num_frames, num_episodes)``."""
  if root.exists():
    shutil.rmtree(root)

  episodes = list(episodes)
  first = np.load(episodes[0][0])
  features = _features(first["depth"].shape[1:], first["state"].shape[1],
                       first["action"].shape[1], flatten_depth, depth_as_image)
  depth_key = _DP_DEPTH_KEY if depth_as_image else "observation.depth"

  ds = LeRobotDataset.create(
    repo_id=repo_id, fps=fps, features=features, root=root, use_videos=False,
  )
  n_frames = 0
  for npz_path, task in episodes:
    data = np.load(npz_path)
    depth, state, action = data["depth"], data["state"], data["action"]
    for t in range(depth.shape[0]):
      if depth_as_image:
        depth_val = np.ascontiguousarray(_depth_to_uint8_hwc(depth[t]))  # (H,W,3) uint8
      else:
        d = depth[t].reshape(-1) if flatten_depth else depth[t]
        depth_val = torch.from_numpy(np.ascontiguousarray(d))
      ds.add_frame({
        depth_key: depth_val,
        "observation.state": torch.from_numpy(state[t]),
        "action": torch.from_numpy(action[t]),
        "task": task,
      })
      n_frames += 1
    ds.save_episode()
  return n_frames, len(episodes)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--collect-root", type=Path, default=Path("logs/collect"))
  ap.add_argument("--out-root", type=Path, default=Path("datasets/lerobot"))
  ap.add_argument("--experts", nargs="*", default=None,
                  help="Expert tags to assemble (default: all under collect-root).")
  ap.add_argument("--repo-prefix", default="scaldp")
  ap.add_argument("--merged-name", default="merged_locomotion",
                  help="Name of the merged dataset ('' to skip).")
  ap.add_argument("--flatten-depth", action="store_true",
                  help="Store depth flattened (fallback if multi-dim is rejected).")
  ap.add_argument("--depth-as-image", action="store_true",
                  help="Store depth as observation.images.depth (3-ch) so LeRobot "
                       "types it VISUAL and a CNN encodes it (DP-ready view).")
  ap.add_argument("--profile", choices=("generic", "nav_stage1", "nav_stage2"),
                  default="generic",
                  help="nav_stage1 enforces the canonical two-source, flat-walker "
                       "9-D/3-D/5-Hz contract and emits provenance metadata.")
  ap.add_argument("--expected-walker", default=NAV_STAGE1_WALKER_PATH,
                  help="Exact walker path required by --profile nav_stage1.")
  args = ap.parse_args()

  if args.profile == "nav_stage1":
    if args.experts and tuple(args.experts) != NAV_STAGE1_SOURCE_TAGS:
      raise SystemExit(
        f"[assemble] nav_stage1 experts are fixed to {NAV_STAGE1_SOURCE_TAGS}; "
        f"got {tuple(args.experts)}"
      )
    args.experts = list(NAV_STAGE1_SOURCE_TAGS)
    args.merged_name = NAV_STAGE1_DATASET_NAME
    args.depth_as_image = True
  elif args.profile == "nav_stage2":
    if args.experts and tuple(args.experts) != NAV_STAGE2_SOURCE_TAGS:
      raise SystemExit(
        f"[assemble] nav_stage2 experts are fixed to {NAV_STAGE2_SOURCE_TAGS}; "
        f"got {tuple(args.experts)}"
      )
    args.experts = list(NAV_STAGE2_SOURCE_TAGS)
    args.merged_name = NAV_STAGE2_DATASET_NAME
    args.depth_as_image = True

  expert_dirs = _discover_experts(args.collect_root, args.experts)
  print(f"[assemble] experts: {[d.name for d in expert_dirs]}")

  nav_provenance = None
  if args.profile == "nav_stage1":
    try:
      sources = validate_nav_stage1_sources(expert_dirs, args.expected_walker)
    except ValueError as exc:
      raise SystemExit(f"[assemble] {exc}") from exc
    nav_provenance = {
      "schema_version": 1,
      "profile": "nav_stage1",
      "dataset_name": NAV_STAGE1_DATASET_NAME,
      "selected_tags": list(NAV_STAGE1_SOURCE_TAGS),
      "state_dim": 9,
      "action_dim": 3,
      "fps": 5,
      "depth_representation": DEPTH_IMAGE_KEY,
      "walker_path": args.expected_walker,
      "sources": sources,
    }
  elif args.profile == "nav_stage2":
    try:
      sources = validate_nav_stage2_sources(expert_dirs, args.expected_walker)
    except ValueError as exc:
      raise SystemExit(f"[assemble] {exc}") from exc
    nav_provenance = {
      "schema_version": 1,
      "profile": "nav_stage2",
      "dataset_name": NAV_STAGE2_DATASET_NAME,
      "selected_tags": list(NAV_STAGE2_SOURCE_TAGS),
      "state_dim": 98,
      "action_dim": 29,
      "fps": 50,
      "depth_representation": DEPTH_IMAGE_KEY,
      "walker_path": args.expected_walker,
      "sources": sources,
    }

  merged: list[tuple[Path, str]] = []
  fps_seen: set[int] = set()
  for d in expert_dirs:
    tag = d.name
    manifest = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    fps = int(manifest.get("fps", int(np.load(_episode_paths(d)[0])["fps"])))
    fps_seen.add(fps)
    eps = [(p, tag) for p in _episode_paths(d)]
    merged.extend(eps)

    root = args.out_root / tag
    n_frames, n_eps = _build(f"{args.repo_prefix}/{tag}", root, eps, fps,
                             args.flatten_depth, args.depth_as_image)
    print(f"[assemble] {tag}: frames={n_frames} episodes={n_eps} fps={fps} -> {root}")

  if args.merged_name:
    # A merged dataset needs one fps; only build it when all experts share it
    # (locomotion 50 Hz and navigation ~5 Hz must be assembled separately).
    if len(fps_seen) == 1:
      fps = next(iter(fps_seen))
      root = args.out_root / args.merged_name
      n_frames, n_eps = _build(
        f"{args.repo_prefix}/{args.merged_name}", root, merged, fps,
        args.flatten_depth, args.depth_as_image
      )
      print(f"[assemble] MERGED {args.merged_name}: frames={n_frames} episodes={n_eps} "
            f"fps={fps} tags={sorted({t for _, t in merged})} -> {root}")
      if nav_provenance is not None:
        nav_provenance["num_frames"] = n_frames
        nav_provenance["num_episodes"] = n_eps
        (root / "provenance.json").write_text(json.dumps(nav_provenance, indent=2))
        print(f"[assemble] provenance -> {root / 'provenance.json'}")
    else:
      print(f"[assemble] SKIP merged: mixed fps {sorted(fps_seen)} — assemble each "
            f"family separately (different --collect-root/--out-root).")

  print("[assemble] RESULT: PASS")


if __name__ == "__main__":
  main()
