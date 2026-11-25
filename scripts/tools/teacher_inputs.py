#!/usr/bin/env python
"""Test whether the C-TruDi observation stream matches what a PPO teacher expects.

A teacher's running observation normalizer is a recorded summary of the
distribution it was trained on. If the environment we feed it agrees, the
observations we collect should standardize to roughly zero mean and unit
variance under that normalizer. Dimensions that do not are dimensions where the
contract is broken — the widths match at 285, so a mismatch can only be found by
comparing distributions, not shapes.

This distinguishes "the terrain is hard" from "the teacher is mis-wired", which
the evaluation numbers alone cannot.

Scope: teacher_inputs CLI admission and execution; delegates learning, environment and records to their existing owners.
Non-goals: No algorithm, logging payload or evaluation changes.
Shapes: Original argparse namespace and family configuration.
Dtype/device: Original defaults and explicit device overrides.
RNG: Preserve construction, seeding and execution order.
Gradients: CLI owns no training math.
State identity: Existing profile, checkpoint and run identities.
Configuration: Original arguments, defaults and cwd-relative path resolution.
"""

from __future__ import annotations

__all__ = ['parser', 'main']

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.supervision.manifests import (  # noqa: E402
    DEFAULT_TEACHER_MANIFEST,
    canonical_family,
    load_teacher_records,
    verify_record,
)
from scaldp.config import load_config  # noqa: E402
from scaldp.envs.mjlab import build_mjlab_env  # noqa: E402
from scaldp.supervision.ppo import load_ppo_teacher  # noqa: E402

MANIFEST = REPO_ROOT / DEFAULT_TEACHER_MANIFEST
CONFIGS = {
    "stairs": "configs/trudi/stairs.yaml",
    "slopes": "configs/trudi/slopes.yaml",
    "rough": "configs/trudi/rough.yaml",
    "waves": "configs/trudi/waves.yaml",
}


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare env observations against a teacher's normalizer")
    parser.add_argument("terrain", choices=sorted(CONFIGS))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output")
    return parser


def main() -> None:
    parser_instance = parser()
    args = parser_instance.parse_args()

    records = load_teacher_records(MANIFEST)
    record = records[canonical_family(args.terrain)]
    teacher = load_ppo_teacher(verify_record(record, REPO_ROOT), device=args.device)
    config = load_config(REPO_ROOT / CONFIGS[args.terrain])

    env = build_mjlab_env(config["task_id"], args.envs, args.device, config["seed"])
    collected = []
    try:
        obs, _ = env.reset()
        for _ in range(args.steps):
            collected.append(obs.detach().clone())
            # Drive with zero actions: the point is to sample the observation
            # space, and the teacher's own actions would bias it toward whatever
            # states its (possibly broken) policy drives into.
            obs, _, _, _, _, _ = env.step(torch.zeros_like(teacher(obs)))
    finally:
        env.close()

    sample = torch.cat(collected, dim=0)
    standardized = teacher.obs_normalizer(sample)
    per_dim = standardized.abs().mean(dim=0)

    train_mean = teacher.obs_normalizer._mean[0]
    train_std = teacher.obs_normalizer._std[0]
    env_mean = sample.mean(dim=0)
    env_std = sample.std(dim=0)

    order = torch.argsort(per_dim, descending=True)
    worst = []
    for i in order[:15].tolist():
        worst.append(
            {
                "dim": i,
                "standardized_abs_mean": round(float(per_dim[i]), 3),
                "teacher_mean": round(float(train_mean[i]), 4),
                "teacher_std": round(float(train_std[i]), 4),
                "env_mean": round(float(env_mean[i]), 4),
                "env_std": round(float(env_std[i]), 4),
            }
        )

    report = {
        "terrain": args.terrain,
        "task_id": config["task_id"],
        "samples": int(sample.shape[0]),
        # Under a matching contract this sits near 0.8 (the mean |z| of a standard
        # normal). Much above ~2 means the environment is not the one the teacher
        # was trained on.
        "standardized_abs_mean_overall": round(float(per_dim.mean()), 3),
        "dims_over_3_sigma": int((per_dim > 3).sum()),
        "dims_over_10_sigma": int((per_dim > 10).sum()),
        "worst_dims": worst,
    }
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
