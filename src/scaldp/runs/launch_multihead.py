#!/usr/bin/env python
"""Train the retained multi-head KD candidate on the mixed-family grid, under oracle routing.

Shared initialization and cleanup come from runs.lifecycle.RunSession.
The mixed-family twin of ``scripts/train_trudi_mjlab.py``. Its argument surface is
deliberately the same one, minus the per-family task argument: the student trains on the
single mixed grid, so the task is not a choice.

This script is not the current action-matching student path. That future path is one
canonical-reverse TruDi policy with an oracle-routed PPO teacher action-distance reward,
with no per-teacher heads or KD. This script launches nothing on its own and adds no
container target. Running it is a compute decision.

Scope: launch_multihead CLI admission and execution; delegates learning, environment and records to their existing owners.
Non-goals: No algorithm, logging payload or evaluation changes.
Shapes: Original argparse namespace and family configuration.
Dtype/device: Original defaults and explicit device overrides.
RNG: Preserve construction, seeding and execution order.
Gradients: CLI owns no training math.
State identity: Existing profile, checkpoint and run identities.
Configuration: Original arguments, defaults and cwd-relative path resolution.
"""

from __future__ import annotations

__all__ = [
    "parser",
    "build_env",
    "load_teachers",
    "preflight",
    "target_minibatches",
    "main",
]

import argparse
import copy
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "unitree_rl_mjlab")]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.runs.lifecycle import RunSession
from scaldp.runs import naming as kit_naming  # noqa: E402
from scaldp.config import load_student_config  # noqa: E402
from scaldp.envs.builders import build_mixed_family_env  # noqa: E402
from scaldp.runs.multihead_runner import (
    StudentMjlabRunner,
)
from scaldp.supervision.ppo import load_teacher_manifest  # noqa: E402

# Same markers as train_trudi_mjlab.py: warp reports exhaustion as a plain RuntimeError
# whose message never says "out of memory".
OUT_OF_MEMORY_MARKERS = ("out of memory", "failed to allocate")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    result.add_argument("--config", default="configs/trudi/student.yaml")
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--resume")
    result.add_argument("--num-envs", type=int)
    result.add_argument(
        "--max-iterations", type=int, help="bounded smoke/debug override"
    )
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument(
        "--smoke", action="store_true", help="shorten only the smoke rollout/update"
    )
    result.add_argument(
        "--seed",
        type=int,
        help=(
            "override the config's TRAINING seed (network init, environment, exploration). "
            "The evaluation protocol seeds are deliberately NOT touched: they define the "
            "measurement, not the run."
        ),
    )
    result.add_argument("--run-dir")
    result.add_argument("--target-minibatch-size", type=int)
    result.add_argument(
        "--run-name",
        help=(
            "wandb display name; see docs/current/run-naming-convention.md. Defaults to "
            "the legacy 'trudi-student-<run-dir>' string."
        ),
    )
    result.add_argument(
        "--wandb",
        action="store_true",
        help="capture metrics and evaluation clips to wandb",
    )
    result.add_argument(
        "--wandb-project", default=os.environ.get("WANDB_PROJECT", "scaldp-trudi")
    )
    result.add_argument("--video-seconds", type=float, default=10.0)
    return result


def build_env(config: dict, num_envs: int, device: str):
    terrain = config["terrain"]
    return build_mixed_family_env(
        num_envs,
        device,
        int(config["seed"]),
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        terrain_seed=int(terrain["seed"]),
        difficulty_range=tuple(terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(
            terrain["restrict_to_teacher_subterrains"]
        ),
    )


def load_teachers(config: dict, device: str):
    manifest = REPO_ROOT / config["teacher_manifest"]
    return load_teacher_manifest(manifest, REPO_ROOT, device=device)


def preflight(config: dict, device: str) -> int:
    """Probe the locked capacity ladder, one full collection and update per candidate."""
    errors: list[str] = []
    teachers = load_teachers(config, device)
    for num_envs in config["capacity_preflight"]["candidates"]:
        env = None
        try:
            print(f"[student] capacity preflight: {num_envs} environments", flush=True)
            env = build_env(config, num_envs, device)
            runner = StudentMjlabRunner(
                env,
                copy.deepcopy(config),
                REPO_ROOT / "logs/trudi/student-preflight",
                REPO_ROOT,
                teachers,
            )
            runner.collect_and_update()
            return num_envs
        except torch.cuda.OutOfMemoryError as error:
            errors.append(f"{num_envs}: {error}")
            torch.cuda.empty_cache()
        except RuntimeError as error:
            if not any(
                marker in str(error).lower() for marker in OUT_OF_MEMORY_MARKERS
            ):
                raise
            errors.append(f"{num_envs}: {error}")
            torch.cuda.empty_cache()
        finally:
            if env is not None:
                env.close()
    raise RuntimeError(
        "all capacity candidates ran out of memory: " + "; ".join(errors)
    )


def target_minibatches(rollout_steps: int, num_envs: int, target_size: int) -> int:
    samples = rollout_steps * num_envs
    if samples % target_size:
        raise SystemExit(
            f"{samples} transitions per iteration is not divisible by minibatch size {target_size}"
        )
    return samples // target_size


def main() -> None:
    args = parser().parse_args()
    config = load_student_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.smoke:
        smoke_envs = args.num_envs or 64
        config["training"].update(
            total_transitions=8 * smoke_envs,
            rollout_steps=4,
            epochs=1,
            minibatches=1,
            checkpoint_interval_transitions=4 * smoke_envs,
            evaluation_interval_transitions=4 * smoke_envs,
        )
        config["evaluation"]["episodes"] = 0
    num_envs = args.num_envs or config.get("resolved_num_envs")
    if num_envs is None:
        num_envs = preflight(config, args.device)
    config["resolved_num_envs"] = num_envs
    config["resolved_device"] = args.device
    if args.target_minibatch_size:
        config["training"]["minibatches"] = target_minibatches(
            config["training"]["rollout_steps"], num_envs, args.target_minibatch_size
        )
    if args.preflight_only:
        output = REPO_ROOT / "logs/trudi/preflight" / "student.resolved.yaml"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(output)
        return
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else (REPO_ROOT / "logs/trudi/student" / f"{stamp}_s{config['seed']}")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    # Explicit, for the same reason as the per-family launcher: config["seed"] otherwise
    # reaches only the environment and the exploration generators, so a "seed sweep"
    # would vary the environment alone and leave every network initialised identically.
    torch.manual_seed(config["seed"])
    teachers = load_teachers(config, args.device)
    env = build_env(config, num_envs, args.device)
    training_error = None
    try:
        with RunSession.open(
            args.wandb,
            project=args.wandb_project,
            # §4.1 default via the twin (H-E31); the legacy token stays the algorithm.
            run_name=args.run_name
            or kit_naming.run_name(
                config["task_id"], algo="trudi-student", seed=config["seed"]
            ),
            config=config,
            log_root=REPO_ROOT / "logs",
        ) as logger:
            runner = StudentMjlabRunner(
                env, config, run_dir, REPO_ROOT, teachers, logger, args.video_seconds
            )
            if args.resume:
                runner.load(args.resume)
            final = runner.train(max_iterations=args.max_iterations)
            print(f"[student] final checkpoint: {final}")
    except BaseException as error:
        training_error = error
        raise
    finally:
        try:
            env.close()
        except BaseException as cleanup_error:
            if training_error is not None:
                raise training_error from cleanup_error
            raise


if __name__ == "__main__":
    main()
