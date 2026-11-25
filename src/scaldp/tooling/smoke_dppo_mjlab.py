#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

import torch

from scaldp.checkpoints.io import (
    load_checkpoint,
    save_checkpoint,
)
from scaldp.trainers.dppo import (
    DiffusionPPO,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-iteration DPPO mjlab smoke")
    parser.add_argument("task", nargs="?", default="Unitree-G1-Stairs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=2)
    args = parser.parse_args()

    sys.path[:0] = [
        str(REPO_ROOT / "src"),
        str(REPO_ROOT),
        str(REPO_ROOT / "unitree_rl_mjlab"),
    ]
    os.environ.setdefault("MUJOCO_GL", "egl")

    from scaldp.envs.mjlab import build_mjlab_env

    env = build_mjlab_env(args.task, args.num_envs, args.device, 0)
    algorithm = DiffusionPPO(285, 29, diffusion_steps=5, device=args.device)
    actor_obs, _ = env.reset()
    try:
        for _ in range(args.iterations):
            action, trace = algorithm.collect(actor_obs)
            before = algorithm.log_prob(actor_obs, trace)
            if not torch.allclose(before, trace.log_prob_steps, atol=1e-6, rtol=1e-6):
                raise RuntimeError(
                    "old/new DPPO log probabilities differ before optimizer step"
                )
            next_actor, _, reward, _, _, _ = env.step(action)
            advantage = reward - reward.mean()
            metrics = algorithm.update(actor_obs, trace, advantage)
            print(metrics, flush=True)
            actor_obs = next_actor
        path = REPO_ROOT / "logs/dppo_smoke/model_final.pt"
        save_checkpoint(path, algorithm.checkpoint_payload({"task_id": args.task}))
        clone = DiffusionPPO(285, 29, diffusion_steps=5, device=args.device)
        clone.load_checkpoint_payload(
            load_checkpoint(path, args.device), restore_rng=False
        )
        for left, right in zip(
            algorithm.actor.parameters(), clone.actor.parameters(), strict=True
        ):
            if not torch.equal(left, right):
                raise RuntimeError("DPPO checkpoint round trip differs")
    finally:
        env.close()


if __name__ == "__main__":
    main()
