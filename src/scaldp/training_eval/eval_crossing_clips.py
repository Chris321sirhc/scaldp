#!/usr/bin/env python
"""Scope: evaluation.eval_crossing_clips; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

BX qualitative crossing clips; no evaluation metrics or training changes.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CLI_DESCRIPTION = (
    "BX qualitative crossing clips; no evaluation metrics or training changes."
)

from scaldp.training_eval.eval_routed_stratified import (
    _load_router,
    _ppo_arm,
    _training_seed,
    protocol_digest,
)
from scaldp.checkpoints.io import (
    load_checkpoint,
)
from scaldp.config_guided import parse_guided_settings
from scaldp.supervision.manifests import sha256
from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint
from scaldp.training_eval.routed_stratified import (
    OracleRouterActor,
    OracleRouterTrainer,
    record_matched_clips,
)


def resolve_arm(args):
    """Load the arm behind --policy; returns trainer, grid config, identity extras.

    `expert`/`control`/`kd` keep the BX behaviour: one routed checkpoint
    supplies both the policy and the grid. `ppo` splits them -- the grid comes
    from `--protocol-checkpoint` (the routed checkpoint whose resolved config
    defines the tiles, spawn and command seeds), the actor is one frozen PPO
    checkpoint through `SinglePpoActor`, family-blind like every ppo path.
    """
    if args.policy == "expert":
        payload = load_checkpoint(args.checkpoint, map_location="cpu")
        config = payload["resolved_config"]
        trainer = OracleRouterTrainer(
            OracleRouterActor(_load_router(config, args.device), mode="unclipped"),
            parse_guided_settings(config),
        )
        # R9 retained: trainer.iteration only in resolve_arm, resolve_arm. Populate only the legacy
        # checkpoint clocks used by the existing clip/evaluation protocol. Never claim a resumed
        # training clock or managed-attempt identity, import offline analysis, or alter the learner
        # state.
        trainer.iteration = int(payload.get("iteration", 0))
        # R9 retained: trainer.global_transitions only in resolve_arm, resolve_arm. Populate only
        # the legacy checkpoint clocks used by the existing clip/evaluation protocol. Never claim a
        # resumed training clock or managed-attempt identity, import offline analysis, or alter the
        # learner state.
        trainer.global_transitions = int(payload.get("global_transitions", 0))
        return trainer, config, {}
    if args.policy == "ppo":
        from scaldp.training_eval.routed_stratified import (
            SinglePpoActor,
            SinglePpoTrainer,
        )
        from scaldp.supervision.ppo import load_ppo_teacher

        if not args.protocol_checkpoint:
            raise SystemExit(
                "--policy ppo needs --protocol-checkpoint: the routed checkpoint "
                "that supplies the grid, seeds and contract; the PPO checkpoint "
                "records none of them"
            )
        protocol = load_checkpoint(args.protocol_checkpoint, map_location="cpu")
        config = protocol["resolved_config"]
        contract = config["contract"]
        teacher = load_ppo_teacher(
            args.checkpoint,
            args.device,
            expected_contract=(
                int(contract["actor_observation_dim"]),
                int(contract["action_dim"]),
            ),
        )
        trainer = SinglePpoTrainer(
            SinglePpoActor(teacher), parse_guided_settings(config)
        )
        # An RSL-RL checkpoint records neither clock, and both clip fields would
        # otherwise inherit the protocol run's -- reading like measurements.
        # R9 retained: trainer.iteration only in resolve_arm. Populate only the legacy checkpoint
        # clocks used by the existing clip/evaluation protocol. Never claim a resumed training clock
        # or managed-attempt identity, import offline analysis, or alter the learner state.
        trainer.iteration = 0
        # R9 retained: trainer.global_transitions only in resolve_arm. Populate only the legacy
        # checkpoint clocks used by the existing clip/evaluation protocol. Never claim a resumed
        # training clock or managed-attempt identity, import offline analysis, or alter the learner
        # state.
        trainer.global_transitions = 0
        return (
            trainer,
            config,
            {
                "arm": _ppo_arm(args.checkpoint),
                "training_seed": _training_seed(args.checkpoint),
                "protocol_checkpoint": args.protocol_checkpoint,
                "protocol_checkpoint_sha256": sha256(args.protocol_checkpoint),
            },
        )
    trainer, payload = load_ctrudi_checkpoint(args.checkpoint, args.device)
    # R9 retained: trainer.iteration only in resolve_arm, resolve_arm. Populate only the legacy
    # checkpoint clocks used by the existing clip/evaluation protocol. Never claim a resumed
    # training clock or managed-attempt identity, import offline analysis, or alter the learner
    # state.
    trainer.iteration = int(payload.get("iteration", 0))
    # R9 retained: trainer.global_transitions only in resolve_arm, resolve_arm. Populate only the
    # legacy checkpoint clocks used by the existing clip/evaluation protocol. Never claim a resumed
    # training clock or managed-attempt identity, import offline analysis, or alter the learner
    # state.
    trainer.global_transitions = int(payload.get("global_transitions", 0))
    return trainer, payload["resolved_config"], {}


def build_parser():
    parser = argparse.ArgumentParser(description=CLI_DESCRIPTION)
    parser.add_argument("task")
    parser.add_argument(
        "--policy", choices=("expert", "control", "kd", "ppo"), required=True
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--protocol-checkpoint",
        help="routed checkpoint supplying the grid config (--policy ppo)",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--families", nargs="+", default=["stairs", "slopes", "rough", "waves"]
    )
    parser.add_argument("--rows", nargs="+", type=int, default=[0, 6])
    parser.add_argument("--rough-row", type=int, default=6)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main():
    args = build_parser().parse_args()
    roots = [
        str(REPO_ROOT / "src"),
        str(REPO_ROOT),
        str(REPO_ROOT / "unitree_rl_mjlab"),
    ]
    sys.path[:0] = [p for p in roots if p not in sys.path]
    os.environ.setdefault("MUJOCO_GL", "egl")
    trainer, config, identity_extra = resolve_arm(args)
    if config["task_id"] != args.task:
        raise SystemExit("checkpoint task differs from requested task")
    records = record_matched_clips(
        trainer,
        config,
        args.device,
        args.output,
        policy=args.policy,
        rows=args.rows,
        families=args.families,
        rough_row=args.rough_row,
        sampler="ode",
        seconds=args.seconds,
    )
    identity = dict(
        checkpoint_path=args.checkpoint,
        checkpoint_sha256=sha256(args.checkpoint),
        protocol_digest=protocol_digest(config),
        working_commit=os.environ.get("SCALDP_WORKING_COMMIT", "development"),
        job_id=os.environ.get("SLURM_JOB_ID"),
        hostname=os.uname().nodename,
        expert_action_mode="unclipped" if args.policy == "expert" else None,
        **identity_extra,
    )
    for record in records:
        record.update(identity)
        path = Path(args.output) / record["path"]
        record["clip_sha256"] = sha256(path)
        path.with_suffix(".json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        print(f"[crossing] {path.name}: {record['crossing']}", flush=True)
    (Path(args.output) / f"{args.policy}-manifest.json").write_text(
        json.dumps(dict(identity=identity, clips=records), indent=2, sort_keys=True)
        + "\n"
    )


if __name__ == "__main__":
    main()

__all__ = [
    "OracleRouterActor",
    "OracleRouterTrainer",
    "Path",
    "REPO_ROOT",
    "annotations",
    "argparse",
    "build_parser",
    "json",
    "load_checkpoint",
    "load_ctrudi_checkpoint",
    "main",
    "os",
    "parse_guided_settings",
    "protocol_digest",
    "record_matched_clips",
    "resolve_arm",
    "sha256",
    "sys",
]
