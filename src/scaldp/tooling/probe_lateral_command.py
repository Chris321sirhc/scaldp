#!/usr/bin/env python
"""Does the C-TruDi env actually emit a nonzero lateral velocity command?

The benchmark contract pins twist.ranges.lin_vel_y to (0, 0) at
unitree_rl_mjlab/src/tasks/velocity/config/g1/env_cfgs.py:88. The base rough
recipe also installs a "command_vel" curriculum term (velocity_env_cfg.py:376)
whose stage 0 assigns lin_vel_y = (-0.5, 0.5). Curriculum terms run after the
config is built, so whichever wins is a runtime question, not a config question.

Reports the configured range and the observed range of observation dimension 7
(command[1]) at reset and after stepping, with the curriculum on and off.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

import torch

LATERAL_DIM = 7


def probe(task_id: str, curriculum: bool, steps: int, envs: int, device: str) -> None:
    from scaldp.envs.mjlab import build_mjlab_env

    kwargs = {} if curriculum else {"curriculum": False}
    env = build_mjlab_env(task_id, envs, device, seed=0, **kwargs)
    try:
        cfg_range = env.env.command_manager.get_term("twist").cfg.ranges.lin_vel_y
        print(f"  configured lin_vel_y at build: {tuple(float(v) for v in cfg_range)}")

        actor, _ = env.reset()
        at_reset = actor[:, LATERAL_DIM]
        print(
            f"  obs[7] at reset:  min={at_reset.min():+.4f} max={at_reset.max():+.4f} std={at_reset.std():.4f}"
        )

        collected = []
        action = torch.zeros((env.num_envs, 29), device=env.device)
        for _ in range(steps):
            actor, _, _, _, _, _ = env.step(action)
            collected.append(actor[:, LATERAL_DIM].clone())
        stepped = torch.cat(collected)
        print(
            f"  obs[7] over {steps} steps: min={stepped.min():+.4f} max={stepped.max():+.4f} std={stepped.std():.4f}"
        )

        after = env.env.command_manager.get_term("twist").cfg.ranges.lin_vel_y
        print(
            f"  configured lin_vel_y after stepping: {tuple(float(v) for v in after)}"
        )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Unitree-G1-Stairs")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    sys.path[:0] = [
        str(REPO_ROOT / "src"),
        str(REPO_ROOT),
        str(REPO_ROOT / "unitree_rl_mjlab"),
    ]
    os.environ.setdefault("MUJOCO_GL", "egl")

    for curriculum in (True, False):
        print(f"\n=== {args.task}, curriculum={curriculum} ===")
        probe(args.task, curriculum, args.steps, args.envs, args.device)


if __name__ == "__main__":
    main()
