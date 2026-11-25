#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.envs.mjlab import build_mjlab_env  # noqa: E402


TASKS = ("Unitree-G1-Stairs", "Unitree-G1-Slopes", "Unitree-G1-RandomRough", "Unitree-G1-Waves")
# The v1-noisy counterparts, which the cluster campaign trains on. Same 285/300
# contract: the corruption replaces the actor's height scan, it does not resize it.
NOISY_TASKS = tuple(f"{task}-Noisy" for task in TASKS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset and step all four C-TruDi specialist environments")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--noisy", action="store_true", help="smoke the -Noisy variants instead")
    args = parser.parse_args()
    for task in NOISY_TASKS if args.noisy else TASKS:
        env = build_mjlab_env(task, args.num_envs, args.device, 0)
        try:
            actor, critic = env.reset()
            action = torch.zeros(args.num_envs, 29, device=args.device)
            next_actor, next_critic, reward, terminated, truncated, _ = env.step(action)
            assert actor.shape == next_actor.shape == (args.num_envs, 285)
            assert critic.shape == next_critic.shape == (args.num_envs, 300)
            assert reward.shape == terminated.shape == truncated.shape == (args.num_envs,)
            assert all(torch.isfinite(value).all() for value in (actor, critic, next_actor, next_critic, reward))
            print(f"[trudi] {task}: reset+step PASS", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
