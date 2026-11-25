#!/usr/bin/env python
"""Backfill rollout videos into already-synced wandb runs.

The safe driver only started logging videos to wandb on 2026-07-07; earlier REPPO/P3O
runs synced with metrics but *no videos*. Their mp4s still exist on disk, so here we
resume each finished online run by id and log its clips as ``Videos/train`` media, then
wandb uploads them. The JUWELS login nodes this targeted are retired (2026-08-13);
the command is kept for reproduction. Run inside the container (needs internet):

  WANDB_API_KEY=$(cat ~/wandb-api-key.key) apptainer exec \
    --env WANDB_API_KEY --env WANDB_MODE=online \
    --bind <scratch>/scaldp-logs:/workspace/unitree_rl_mjlab/logs \
    <sif> python /workspace/scripts/backfill_wandb_videos.py [run_id ...]

Optional args restrict to specific run ids (default: all). Idempotent-ish: re-running
re-logs the clips (wandb appends), so run once.
"""

from __future__ import annotations

import glob
import os
import sys

import wandb

LOGS = os.environ.get("LOGS_BASE", "/workspace/unitree_rl_mjlab/logs")

# (project, run_id, video_dir relative to LOGS). REPPO = plain g1_velocity;
# P3O = g1_velocity_safe. PPO runs already carry videos in wandb, so they're omitted.
RUNS: list[tuple[str, str, str]] = [
  ("safe_rl", "bepqe2zz", "safe_rl/g1_velocity/2026-07-04_11-24-21_flat-reppo-lateral0/videos/train"),
  ("safe_rl", "gp9q0pqw", "safe_rl/g1_velocity/2026-07-04_11-24-24_rough-reppo-lateral0/videos/train"),
  ("safe_rl", "nmeeew1p", "safe_rl/g1_velocity/2026-07-04_11-24-26_pyramid-reppo-lateral0/videos/train"),
  ("safe_rl", "8e0de46e", "safe_rl/g1_velocity/2026-07-04_11-24-27_inverted-pyramid-reppo-lateral0/videos/train"),
  ("safe_rl", "hqwnkpho", "safe_rl/g1_velocity_safe/2026-07-02_23-07-36_flat-p3o-lateral0/videos/train"),
  ("safe_rl", "l5mcy5qb", "safe_rl/g1_velocity_safe/2026-07-02_23-07-35_rough-p3o-lateral0/videos/train"),
  ("safe_rl", "auyyibu2", "safe_rl/g1_velocity_safe/2026-07-02_23-07-38_pyramid-p3o-lateral0/videos/train"),
  ("safe_rl", "ka70n2ay", "safe_rl/g1_velocity_safe/2026-07-02_23-13-07_inverted-pyramid-p3o-lateral0/videos/train"),
]


def _vid_step(path: str) -> int:
  digits = "".join(c for c in os.path.basename(path) if c.isdigit())
  return int(digits) if digits else 0


def main() -> None:
  only = set(sys.argv[1:])
  for project, run_id, rel in RUNS:
    if only and run_id not in only:
      continue
    vdir = os.path.join(LOGS, rel)
    mp4s = sorted(glob.glob(os.path.join(vdir, "*.mp4")), key=_vid_step)
    if not mp4s:
      print(f"[skip] {run_id}: no mp4s under {vdir}")
      continue
    run = wandb.init(project=project, id=run_id, resume="must")
    base = run.step + 1
    for i, path in enumerate(mp4s):
      wandb.log({"Videos/train": wandb.Video(path, format="mp4")}, step=base + i)
    wandb.finish()
    print(f"[ok] {run_id}: logged {len(mp4s)} video(s)")


if __name__ == "__main__":
  main()
