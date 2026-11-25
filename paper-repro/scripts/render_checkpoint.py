#!/usr/bin/env python3
"""Render a saved policy and, optionally, attach the clip to the run that made it.

    uv run python scripts/render_checkpoint.py \
        --checkpoint runs/CheetahRun/ours/policy_14417920.pt --task CheetahRun

Add `--attach` to log the video into the ORIGINAL wandb run rather than a new one.
That reads the run id from the checkpoint's own metadata, so a clip can never be
filed against a run that did not produce it.

This exists because campaign 6726574 finished without video and without checkpoints.
Checkpoints are now written (`repro/checkpoints.py`), so from the next run onward the
video is recoverable on a workstation and does not need cluster time.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SUBDIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUBDIR))

# Must precede any jax import; same reasoning as repro/arms/ours.py.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from repro.arms.ours import WANDB_ENTITY, WANDB_PROJECT  # noqa: E402
from repro.checkpoints import load_policy  # noqa: E402
from repro import recipe  # noqa: E402
from repro.registry import load_tasks  # noqa: E402
from repro.render import as_wandb_video, make_render_env, render_episode  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=sorted(load_tasks()))
    parser.add_argument("--seed", type=int, default=None, help="default: the checkpoint's own seed")
    parser.add_argument("--out", type=Path, default=None, help="also write the frames as an .npy")
    parser.add_argument("--attach", action="store_true", help="log into the checkpoint's own wandb run")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"no such checkpoint: {args.checkpoint}")

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = load_tasks()[args.task]
    plan = recipe.plan(task, seed=0, num_videos=1)

    render_env = make_render_env(plan, seed=0)
    trainer, payload = load_policy(args.checkpoint, num_envs=1, device=device)
    metadata = payload.get("metadata", {}) or {}
    seed = args.seed if args.seed is not None else metadata.get("seed")
    print(f"{args.task} seed={seed} at {payload.get('global_transitions')} transitions")

    frames = render_episode(
        render_env,
        act=lambda normalized: trainer.actor.sample(normalized, sampler="ode"),
        normalize=lambda raw: trainer.actor_normalizer(raw),
    )
    if frames is None:
        raise SystemExit("render produced no frames")
    print(f"rendered {len(frames)} frames")

    if args.out:
        import numpy as np

        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, frames)
        print(f"frames written: {args.out}")

    if args.attach:
        run_id = metadata.get("wandb_run")
        if not run_id:
            raise SystemExit(
                "this checkpoint records no wandb run id, so there is nothing to attach it "
                "to. Re-render without --attach, or log it by hand against a run you have "
                "confirmed produced this policy."
            )
        import wandb

        # resume="must": if the id is wrong we want an error, not a new empty run
        # quietly created beside the real one.
        wandb.init(id=run_id, resume="must", project=WANDB_PROJECT, entity=WANDB_ENTITY)
        wandb.log({"eval/render_video": as_wandb_video(frames)})
        wandb.finish()
        print(f"attached to wandb run {run_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
