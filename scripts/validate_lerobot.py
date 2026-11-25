"""Validate assembled LeRobotDataset(s) (G11 Phase 1, P1.4).

Runs in the isolated **lerobot-dp container** (NOT the sim image; see
``scripts/assemble_lerobot.py`` + ``docs/current/deploy.md``). Reloads each per-expert (and
the merged) dataset written by ``scripts/assemble_lerobot.py`` and checks the
properties a downstream diffusion policy relies on:

* feature shapes/dtypes: depth ``(1,58,87)`` float32 (fixed); state/action 1-D
  non-empty with dims read from the data (loco 98/29, nav 9/3)
* fps > 0 (loco 50 Hz, nav ~5 Hz)
* episode boundaries: contiguous, every episode non-empty, lengths sum to frames
* action ranges: finite and **not all-zero** (the regression the P0.3 spike missed)
* depth stats: finite and within the normalised ``[-0.5, 0.5]`` band
* spot-render a few depth frames to PNG for eyeballing

Locally with podman (``--render-dir`` must be a writable bind, not an image path):

    podman run --rm \
      -v "$PWD/scripts:/workspace/scripts" \
      -v "$PWD/datasets:/workspace/datasets" \
      -w /workspace lerobot-dp:latest \
      python /workspace/scripts/validate_lerobot.py \
        --out-root /workspace/datasets --render-dir /workspace/datasets/_validate_render

On the cluster this ran as the second step of ``containers/juwels-assemble.sh``,
retired 2026-08-13 into ``containers/retired/juwels/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from nav_stage1 import (
  ACTION_DIM as NAV_ACTION_DIM,
  CORRECTED_DATASET_NAME as NAV_CORRECTED_DATASET_NAME,
  DATASET_NAME as NAV_DATASET_NAME,
  DEPTH_IMAGE_KEY,
  FPS as NAV_FPS,
  SOURCE_TAGS as NAV_SOURCE_TAGS,
  STATE_DIM as NAV_STATE_DIM,
  V2_CORRECTED_DATASET_NAME as NAV_V2_CORRECTED_DATASET_NAME,
  WALKER_PATH as NAV_WALKER_PATH,
  canonical_path,
)
from nav_stage2 import (
  ACTION_DIM as NAV2_ACTION_DIM,
  CORRECTED_DATASET_NAME as NAV2_CORRECTED_DATASET_NAME,
  DATASET_NAME as NAV2_DATASET_NAME,
  FPS as NAV2_FPS,
  SOURCE_TAGS as NAV2_SOURCE_TAGS,
  STATE_DIM as NAV2_STATE_DIM,
)

# Depth is the one fixed feature across task families (same camera); state/action
# dims and fps are read from each dataset (loco: 98/29/50, nav: 9/3/5).
DEPTH_HW = (58, 87)
DEPTH_LO, DEPTH_HI = -0.5, 0.5
_TOL = 1e-3


def _depth_hw(depth: torch.Tensor, image_backed: bool) -> np.ndarray:
  arr = depth.detach().cpu().numpy().astype(np.float32)
  if image_backed:
    if arr.shape == (3, *DEPTH_HW):
      arr = arr[0]
    elif arr.shape == (*DEPTH_HW, 3):
      arr = arr[:, :, 0]
    else:
      raise ValueError(f"unexpected image-backed depth shape {arr.shape}")
    # LeRobot image decoder returns float CHW in [0,1]. Convert back to the
    # canonical archive band for shared finite/range/render checks.
    return arr * (DEPTH_HI - DEPTH_LO) + DEPTH_LO
  return arr.reshape(DEPTH_HW)


def _save_png(arr: np.ndarray, path: Path) -> None:
  # Normalise the [-0.5,0.5] band to 0..255 for viewing.
  vis = np.clip((arr - DEPTH_LO) / (DEPTH_HI - DEPTH_LO), 0.0, 1.0)
  img = (vis * 255).astype(np.uint8)
  path.parent.mkdir(parents=True, exist_ok=True)
  try:
    import imageio.v2 as imageio
    imageio.imwrite(path, img)
  except Exception:
    try:
      from PIL import Image
      Image.fromarray(img).save(path)
    except Exception:
      np.save(path.with_suffix(".npy"), arr)


def validate_one(
  name: str,
  root: Path,
  render_dir: Path,
  n_render: int,
  expected_state_dim: int | None = None,
  expected_action_dim: int | None = None,
  expected_fps: int | None = None,
  require_provenance: bool = False,
  provenance_profile: str | None = None,
  expected_walker: str | None = None,
) -> bool:
  ds = LeRobotDataset(f"scaldp/{name}", root=root)
  ok = True

  def check(cond: bool, msg: str) -> None:
    nonlocal ok
    flag = "ok " if cond else "FAIL"
    if not cond:
      ok = False
    print(f"    [{flag}] {msg}")

  print(f"  {name}: frames={ds.num_frames} episodes={ds.num_episodes} fps={ds.fps}")
  check(ds.num_frames > 0, "non-empty")
  check(ds.num_episodes > 0, "has episodes")
  check(bool(ds.fps) and ds.fps > 0, f"fps > 0 (got {ds.fps})")

  sample = ds[0]
  image_backed = DEPTH_IMAGE_KEY in sample
  depth_key = DEPTH_IMAGE_KEY if image_backed else "observation.depth"
  check(depth_key in sample, f"depth key is {depth_key}")
  depth, state, action = sample[depth_key], sample["observation.state"], sample["action"]
  expected_depth_numel = DEPTH_HW[0] * DEPTH_HW[1] * (3 if image_backed else 1)
  check(int(np.prod(depth.shape)) == expected_depth_numel,
        f"depth numel == {expected_depth_numel} (shape {tuple(depth.shape)})")
  if image_backed:
    depth_arr = depth.detach().cpu().numpy()
    if depth_arr.shape[0] == 3:
      repeated = np.array_equal(depth_arr[0], depth_arr[1]) and np.array_equal(
        depth_arr[0], depth_arr[2]
      )
    else:
      repeated = np.array_equal(depth_arr[:, :, 0], depth_arr[:, :, 1]) and np.array_equal(
        depth_arr[:, :, 0], depth_arr[:, :, 2]
      )
    check(repeated, "image-backed depth repeats one channel exactly three times")
  check(state.ndim == 1 and state.shape[0] > 0,
        f"state 1-D non-empty (dim {tuple(state.shape)})")
  check(action.ndim == 1 and action.shape[0] > 0,
        f"action 1-D non-empty (dim {tuple(action.shape)})")
  check(str(depth.dtype) == "torch.float32", f"decoded depth dtype {depth.dtype}")
  if expected_state_dim is not None:
    check(state.shape == (expected_state_dim,), f"state dim == {expected_state_dim}")
  if expected_action_dim is not None:
    check(action.shape == (expected_action_dim,), f"action dim == {expected_action_dim}")
  if expected_fps is not None:
    check(ds.fps == expected_fps, f"fps == {expected_fps}")
  check(str(action.dtype) == "torch.float32", f"action dtype {action.dtype}")

  # Episode boundaries (lerobot >=0.4: per-episode rows in ds.meta.episodes).
  try:
    epmeta = ds.meta.episodes
    frm = list(epmeta["dataset_from_index"])
    to = list(epmeta["dataset_to_index"])
    lengths = list(epmeta["length"])
    check(len(lengths) == ds.num_episodes, "episode count matches boundaries")
    check(all(length > 0 for length in lengths), "no empty episodes")
    check(sum(lengths) == ds.num_frames, "episode lengths sum to num_frames")
    check(all(to[i] - frm[i] == lengths[i] for i in range(len(frm))),
          "episode from/to spans match lengths")
    check(frm[0] == 0 and all(frm[i] == to[i - 1] for i in range(1, len(frm))),
          "episode boundaries contiguous")
  except Exception as exc:  # noqa: BLE001
    check(False, f"episode boundary inspection failed: {exc}")

  # Scan a stride of frames for action / depth stats.
  stride = max(1, ds.num_frames // 256)
  a_absmax, d_min, d_max = 0.0, np.inf, -np.inf
  finite = True
  for i in range(0, ds.num_frames, stride):
    s = ds[i]
    a = s["action"].numpy()
    state_v = s["observation.state"].numpy()
    dv = _depth_hw(s[depth_key], image_backed)
    a_absmax = max(a_absmax, float(np.abs(a).max()))
    d_min, d_max = min(d_min, float(dv.min())), max(d_max, float(dv.max()))
    finite = (finite and bool(np.isfinite(a).all()) and bool(np.isfinite(state_v).all())
              and bool(np.isfinite(dv).all()))
  check(finite, "action + state + depth all finite")
  check(a_absmax > 0.0, f"action not all-zero (abs max {a_absmax:.4f})")
  check(d_min >= DEPTH_LO - _TOL and d_max <= DEPTH_HI + _TOL,
        f"depth within [{DEPTH_LO},{DEPTH_HI}] (got [{d_min:.3f},{d_max:.3f}])")

  # Spot-render.
  for k in range(min(n_render, ds.num_frames)):
    i = k * max(1, ds.num_frames // max(1, n_render))
    _save_png(_depth_hw(ds[i][depth_key], image_backed),
              render_dir / name / f"frame_{i:06d}.png")
  print(f"    rendered {min(n_render, ds.num_frames)} depth frames -> {render_dir / name}")

  provenance_path = root / "provenance.json"
  provenance_profile = provenance_profile or ("nav_stage1" if require_provenance else None)
  if provenance_profile:
    check(provenance_path.exists(), "provenance.json exists")
    if provenance_path.exists():
      try:
        provenance = json.loads(provenance_path.read_text())
        if provenance_profile in ("nav_stage1", "nav_stage2"):
          source_tags = NAV_SOURCE_TAGS if provenance_profile == "nav_stage1" else NAV2_SOURCE_TAGS
          check(provenance.get("selected_tags") == list(source_tags),
                f"selected tags are exactly {source_tags}")
          check(list(ds.meta.tasks.index) == list(source_tags),
                f"dataset task tags are exactly {source_tags}")
        else:
          corrected_tags = [
            "correction:flat", "correction:obstacles", "offline:flat", "offline:obstacles"
          ]
          check(list(ds.meta.tasks.index) == corrected_tags,
                f"corrected task tags are exactly {corrected_tags}")
          ratio = provenance.get("offline_frame_ratio", -1.0)
          check(0.45 <= ratio <= 0.55,
                f"offline/correction frame ratio within 45-55% (got {ratio})")
          totals = provenance.get("frame_totals", {})
          check(set(totals) == set(corrected_tags), "all source×terrain cells present")
          check(sum(totals.values()) == ds.num_frames, "balanced cell frames sum to dataset")
        check(provenance.get("state_dim") == expected_state_dim,
              f"provenance state_dim == {expected_state_dim}")
        check(provenance.get("action_dim") == expected_action_dim,
              f"provenance action_dim == {expected_action_dim}")
        check(provenance.get("fps") == expected_fps, f"provenance fps == {expected_fps}")
        check(canonical_path(provenance.get("walker_path", "")) == canonical_path(
              expected_walker or NAV_WALKER_PATH), "provenance walker identity matches")
        check(provenance.get("num_frames") == ds.num_frames,
              "provenance frame count matches dataset")
        check(provenance.get("num_episodes") == ds.num_episodes,
              "provenance episode count matches dataset")
        if provenance_profile in ("nav_stage1", "nav_stage2"):
          source_tags = NAV_SOURCE_TAGS if provenance_profile == "nav_stage1" else NAV2_SOURCE_TAGS
          sources = provenance.get("sources", [])
          check([source.get("tag") for source in sources] == list(source_tags),
                "source provenance is complete and ordered")
        else:
          source_tags = (
            NAV_SOURCE_TAGS
            if provenance_profile in ("nav_stage1_corrected", "nav_stage1_v2")
            else NAV2_SOURCE_TAGS
          )
          offline_sources = provenance.get("offline_sources", [])
          correction_sources = provenance.get("correction_sources", [])
          check([source.get("tag") for source in offline_sources] == list(source_tags),
                "corrected view retains both ordered offline sources")
          check([source.get("terrain") for source in correction_sources]
                == ["flat", "obstacles"], "both correction sources are present")
      except Exception as exc:  # noqa: BLE001
        check(False, f"provenance inspection failed: {exc}")
  return ok


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-root", type=Path, default=Path("datasets/lerobot"))
  ap.add_argument("--datasets", nargs="*", default=None,
                  help="Dataset names to validate (default: all under out-root).")
  ap.add_argument("--render-dir", type=Path, default=Path("logs/validate"))
  ap.add_argument("--n-render", type=int, default=4)
  ap.add_argument("--profile", choices=(
                    "generic", "nav_stage1", "nav_stage1_corrected", "nav_stage1_v2",
                    "nav_stage2", "nav_stage2_corrected",
                  ),
                  default="generic")
  ap.add_argument("--expected-state-dim", type=int, default=None)
  ap.add_argument("--expected-action-dim", type=int, default=None)
  ap.add_argument("--expected-fps", type=int, default=None)
  ap.add_argument("--expected-walker", default=NAV_WALKER_PATH)
  args = ap.parse_args()

  if args.profile == "nav_stage1":
    args.datasets = [NAV_DATASET_NAME]
    args.expected_state_dim = NAV_STATE_DIM
    args.expected_action_dim = NAV_ACTION_DIM
    args.expected_fps = NAV_FPS
  elif args.profile == "nav_stage1_corrected":
    args.datasets = [NAV_CORRECTED_DATASET_NAME]
    args.expected_state_dim = NAV_STATE_DIM
    args.expected_action_dim = NAV_ACTION_DIM
    args.expected_fps = NAV_FPS
  elif args.profile == "nav_stage1_v2":
    args.datasets = [NAV_V2_CORRECTED_DATASET_NAME]
    args.expected_state_dim = NAV_STATE_DIM
    args.expected_action_dim = NAV_ACTION_DIM
    args.expected_fps = NAV_FPS
  elif args.profile == "nav_stage2":
    args.datasets = [NAV2_DATASET_NAME]
    args.expected_state_dim = NAV2_STATE_DIM
    args.expected_action_dim = NAV2_ACTION_DIM
    args.expected_fps = NAV2_FPS
  elif args.profile == "nav_stage2_corrected":
    args.datasets = [NAV2_CORRECTED_DATASET_NAME]
    args.expected_state_dim = NAV2_STATE_DIM
    args.expected_action_dim = NAV2_ACTION_DIM
    args.expected_fps = NAV2_FPS

  names = args.datasets or [
    d.name for d in sorted(args.out_root.iterdir())
    if d.is_dir() and (d / "meta").exists()
  ]
  if not names:
    raise SystemExit(f"[validate] no datasets under {args.out_root}")

  all_ok = True
  for name in names:
    print(f"[validate] {name}")
    all_ok &= validate_one(
      name, args.out_root / name, args.render_dir, args.n_render,
      expected_state_dim=args.expected_state_dim,
      expected_action_dim=args.expected_action_dim,
      expected_fps=args.expected_fps,
      provenance_profile=args.profile if args.profile != "generic" else None,
      expected_walker=args.expected_walker,
    )
  print("[validate] RESULT:", "PASS" if all_ok else "FAIL")
  if not all_ok:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
