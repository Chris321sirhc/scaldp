#!/usr/bin/env python
"""Rollout video for one Ant-Flat campaign checkpoint (phase 3 material).

Loads a checkpoint through the same loading paths the shared evaluator uses
(`load_ppo_teacher` for rsl_rl PPO, `load_ctrudi_checkpoint` for Base TruDi)
and records one single-environment clip through
`trudi.media.video.record_deployment_clip` with ``fix_terrain=False`` — the flat-task
path. This is NOT the training-time video path: Ant-Flat has no terrain tensors
(S-C12), and the deployment clip needs none.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

from scaldp.config import load_config  # noqa: E402
from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint  # noqa: E402
from scaldp.supervision.ppo import load_ppo_teacher  # noqa: E402
from scaldp.media.video import record_deployment_clip  # noqa: E402


class _DeterministicPpoActor:
    """The `.sample(observation, sampler, generator)` surface the clip recorder calls."""

    def __init__(self, teacher) -> None:
        self._teacher = teacher

    def sample(self, observation, sampler=None, generator=None):
        del sampler, generator  # a PPO actor is deterministic: the mean action
        with torch.no_grad():
            return self._teacher(observation)


class _PpoTrainerStandIn:
    """What record_deployment_clip touches: .actor.sample and .actor_normalizer."""

    def __init__(self, teacher) -> None:
        self.actor = _DeterministicPpoActor(teacher)
        self.global_transitions = 0

    @staticmethod
    def actor_normalizer(raw):
        # FrozenPpoTeacher normalizes internally; identity here, as in the evaluator.
        return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Record one Ant-Flat rollout clip")
    parser.add_argument("--arm", choices=("ppo", "trudi", "am"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=0, help="training seed, recorded in the filename only")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_config(REPO_ROOT / "configs/trudi/ant_flat_vs_ppo.yaml")
    contract = config["contract"]
    expected_contract = (
        int(contract["actor_observation_dim"]),
        int(contract["critic_observation_dim"]),
        int(contract["action_dim"]),
    )
    expected_step_dt = 1.0 / int(contract["control_frequency_hz"])

    if args.arm == "trudi":
        trainer, _payload = load_ctrudi_checkpoint(args.checkpoint, args.device)
        clip_config = _payload["resolved_config"]
    elif args.arm == "am":
        # The A3 action-matching student: the same fail-closed marked loading
        # path the evaluator's trudi_student loader takes. The trainer facade
        # exposes the same .actor.sample / .actor_normalizer surface the clip
        # recorder touches, and the checkpoint's own resolved config carries
        # the sampler and deployment seed (deterministic ODE at c = 1.0).
        from scaldp.runs.action_matching_checkpoint import (
            load_action_matching_checkpoint,
        )

        trainer, _payload = load_action_matching_checkpoint(args.checkpoint, args.device)
        clip_config = _payload["resolved_config"]
    else:
        teacher = load_ppo_teacher(
            args.checkpoint, device=args.device, expected_contract=(48, 8)
        )
        trainer = _PpoTrainerStandIn(teacher)
        clip_config = config

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = record_deployment_clip(
        trainer,
        clip_config,
        args.device,
        output,
        seconds=args.seconds,
        fix_terrain=False,
        expected_contract=expected_contract,
        expected_step_dt=expected_step_dt,
    )
    print(f"[ant-vs-ppo-video] wrote {result}", flush=True)


if __name__ == "__main__":
    main()
