#!/usr/bin/env python3
"""Run a bounded Go2 depth routed-DAgger smoke.
Scope: launch_depth_dagger CLI admission and execution; delegates learning, environment and records to their existing owners.
Non-goals: No algorithm, logging payload or evaluation changes.
Shapes: Original argparse namespace and family configuration.
Dtype/device: Original defaults and explicit device overrides.
RNG: Preserve construction, seeding and execution order.
Gradients: CLI owns no training math.
State identity: Existing profile, checkpoint and run identities.
Configuration: Original arguments, defaults and cwd-relative path resolution.
"""

__all__ = [
    "smoke_budget",
    "stamp_resolved_budget",
    "parser",
    "resolve_depth_run",
    "create_depth_logger",
    "depth_dagger_training_row",
    "next_checkpoint_transition",
    "save_initial_depth_encoder",
    "DepthDaggerVideoClock",
    "DepthDaggerEvalFacade",
    "record_final_smoke",
    "main",
]
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
ROLLOUT, MAX_UPDATES, MAX_TRANSITIONS = 24, 50, 5_000_000


def smoke_budget(num_envs, updates, *, completed_cycles=0, prior_transitions=0):
    if (
        type(num_envs) is not int
        or num_envs < 1
        or type(updates) is not int
        or updates < 1
    ):
        raise ValueError("num_envs and updates must be positive integers")
    transitions = num_envs * ROLLOUT * updates
    if (
        completed_cycles + updates > MAX_UPDATES
        or prior_transitions + transitions > MAX_TRANSITIONS
    ):
        raise ValueError(
            f"smoke exceeds {MAX_UPDATES} updates / {MAX_TRANSITIONS} transitions"
        )
    return transitions


def stamp_resolved_budget(config, num_envs, updates, *, completed_cycles=0):
    training = config["training"]
    config["resolved_num_envs"] = num_envs
    training["rollout_steps"] = ROLLOUT
    training["total_transitions"] = num_envs * ROLLOUT * (completed_cycles + updates)
    return config


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\nScope:", 1)[0])
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/trudi/candidate_a_go2_depth_smoke.yaml",
    )
    p.add_argument("--manifest", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dry-run", action="store_true")
    return p


def _absolute(path, label):
    if not path.is_absolute():
        raise ValueError(f"{label} path must be absolute: {path}")
    return path.resolve()


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def _requests_training_eval(config_path):
    import yaml

    overlay = yaml.safe_load(config_path.read_text()) or {}
    return overlay.get("logging", {}).get("eval", {}).get("enabled") is True


def resolve_depth_run(config, seed, *, training_eval_requested=False):
    if training_eval_requested:
        raise ValueError(
            "training evaluation is unsupported for depth DAgger; use post-hoc depth evaluation"
        )
    from scaldp.runs.naming import run_name, run_uid, wandb_fields
    from scaldp.runs.logging import depth_dagger_metadata

    config["seed"] = seed
    config.update(depth_dagger_metadata(config))
    config["run_profile"] = "go2-depth"
    config["logging"]["eval"].update(
        enabled=False,
        reason="DAgger has no periodic training evaluator; use post-hoc depth evaluation.",
    )
    extra = ["observation:depth", "actor-scan:none", "depth-pixel-noise:none"]
    name = run_name(
        config["task_id"],
        algo="dagger",
        terrain="mixed",
        mode="uniformnoise",
        env="",
        kind="",
        purpose="smoke",
        seed=seed,
        uid=os.environ.get("RUN_UID") or run_uid(),
    )
    fields = wandb_fields(
        config["task_id"],
        algo="dagger",
        terrain="mixed",
        mode="uniformnoise",
        seed=seed,
        profile="go2-depth",
        campaign="",
        site="kit",
        purpose="smoke",
        env="",
        kind="",
        extra_tags=extra,
    )
    return name, fields


def create_depth_logger(output, config, name, fields):
    from scaldp.runs.telemetry import RunLogger

    os.environ["WANDB_MODE"] = "offline"
    project = (
        os.environ.get("TRUDI_WANDB_PROJECT")
        or os.environ.get("WANDB_PROJECT")
        or "mjlab"
    )
    return RunLogger(
        True,
        project=project,
        run_name=name,
        config=config,
        log_root=output,
        run_dir=output,
        group=fields["group"],
        job_type=fields["job_type"],
        tags=fields["tags"],
    )


def depth_dagger_training_row(
    collection,
    update,
    *,
    iteration,
    transitions,
    optimizer_steps,
    learning_rate,
    collection_seconds,
    learning_seconds,
):
    row = {
        key: value
        for key, value in collection.items()
        if key != "rollout_transitions"
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }
    row.update(
        {
            "dagger/valid_rows": update["valid"],
            "dagger/update_skipped": int(update["skipped"]),
            "dagger/optimizer_steps": optimizer_steps,
            "dagger/learning_rate": learning_rate,
            "iteration": iteration,
            "transitions": transitions,
            "Perf/collection_time": collection_seconds,
            "Perf/learning_time": learning_seconds,
            "Perf/total_fps": collection["rollout_transitions"]
            / max(collection_seconds + learning_seconds, 1e-9),
        }
    )
    if update["loss"] is not None:
        row["dagger/mse"] = update["loss"]
    return row


def next_checkpoint_transition(transitions, interval):
    if interval <= 0:
        raise ValueError("checkpoint interval must be positive")
    return (transitions // interval + 1) * interval


def save_initial_depth_encoder(runner, config, output):
    from scaldp.runs.depth_witness import write_initial_encoder

    return write_initial_encoder(
        task_id=config["task_id"], encoder=runner.student.cnns["camera"], run_dir=output
    )


class DepthDaggerVideoClock:
    def __init__(self, runner):
        self.runner = runner

    @property
    def iteration(self):
        return self.runner.completed_cycles + int(self.runner._collecting)

    @property
    def global_transitions(self):
        return (
            self.runner.transitions
            + (self.runner.storage.step + int(self.runner._collecting))
            * self.runner.env.num_envs
        )


class DepthDaggerEvalFacade:
    """Deployment recorder adapter for a frozen grouped CNN policy."""

    def __init__(self, student, camera_shape):
        self.student, self.camera_shape = student.eval(), tuple(camera_shape)
        for parameter in self.student.parameters():
            parameter.requires_grad_(False)
        self.actor = self
        self.actor_normalizer = lambda packed: packed

    def sample(self, packed, *, sampler="ode", **_kwargs):
        if sampler != "ode":
            raise ValueError("final depth preview requires deterministic ODE")
        from tensordict import TensorDict

        groups = {
            "actor": packed[:, :47],
            "camera": packed[:, 47:].reshape(-1, *self.camera_shape),
        }
        return self.student(
            TensorDict(groups, batch_size=[packed.shape[0]], device=packed.device)
        )


def _require_playable_clip(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("final-smoke clip is missing or empty")
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    try:
        frame = reader.get_data(0)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError("final-smoke clip has no playable RGB frame")
    finally:
        reader.close()


def record_final_smoke(
    payload, config, output, *, seed, iteration, transitions, device, logger
):
    from scaldp.runs.depth_dagger import (
        DepthDaggerRunner,
    )
    from scaldp.training_eval.publish import record_media_status
    from scaldp.media.video import record_deployment_clip

    path = output / "videos" / f"final-smoke_{transitions}.mp4"
    status = None
    try:
        preview_config = copy.deepcopy(config)
        preview_config.setdefault("diffusion", {})["deployment_seed"] = seed
        policy = DepthDaggerRunner.from_checkpoint(payload, device=device)
        facade = DepthDaggerEvalFacade(
            policy.student, config["contract"]["camera_shape"]
        )
        record_deployment_clip(
            facade,
            preview_config,
            device,
            path,
            seconds=10,
            fps=30,
            curriculum=False,
            difficulty=0.8,
            expected_contract=(47, 261, 12),
            expected_step_dt=0.02,
            fix_terrain=True,
            wandb_run_id=getattr(logger, "run_id", None),
        )
        _require_playable_clip(path)
        sidecar = path.with_suffix(".capture.json")
        sidecar.write_text(
            json.dumps(
                {
                    "variant": "final-smoke",
                    "task_id": config["task_id"],
                    "iteration": iteration,
                    "transitions": transitions,
                    "seed": seed,
                    "difficulty": 0.8,
                    "fps": 30,
                    "seconds": 10,
                },
                sort_keys=True,
            )
            + "\n"
        )
        if not sidecar.is_file() or sidecar.stat().st_size == 0:
            raise RuntimeError("final-smoke capture sidecar is missing")
        logger.set_axes(iteration=iteration, transitions=transitions)
        logger.log_video(
            path,
            step=transitions,
            key="media/clip",
            iteration=iteration,
            transitions=transitions,
        )
        status = record_media_status(
            logger, status, written=True, step=transitions, variant="final-smoke"
        )
        return path
    except Exception as error:
        record_media_status(
            logger,
            status,
            written=False,
            step=transitions,
            reason=f"{type(error).__name__}: {error}",
            variant="final-smoke",
        )
        return None


def main(argv=None):
    args = parser().parse_args(argv)
    config_path, output = (
        _absolute(args.config, "config"),
        _absolute(args.output, "output"),
    )
    resume_path = _absolute(args.resume, "resume") if args.resume else None
    if not config_path.is_file():
        raise ValueError(f"config does not exist: {config_path}")
    from scaldp.config import load_config
    from scaldp.supervision.guided_kd import resolve_guided_config
    from scaldp.config_guided import parse_guided_settings

    config = load_config(config_path)
    run_name, run_fields = resolve_depth_run(
        config, args.seed, training_eval_requested=_requests_training_eval(config_path)
    )
    manifest = args.manifest or Path(
        config["guided_distillation"]["teacher"]["manifest"]
    )
    if not manifest.is_absolute():
        manifest = ROOT / manifest
    manifest = _absolute(manifest, "teacher manifest")
    if not manifest.is_file():
        raise ValueError(f"teacher manifest does not exist: {manifest}")
    config["guided_distillation"]["teacher"]["manifest"] = str(manifest)
    resolve_guided_config(config, None, ROOT)
    settings = parse_guided_settings(config)
    resume = None
    prior_cycles = prior_transitions = 0
    resume_config = None
    if resume_path:
        from scaldp.checkpoints.io import (
            load_checkpoint,
        )
        from scaldp.runs.depth_dagger import (
            DepthDaggerRunner,
        )

        resume = load_checkpoint(resume_path)
        resume_config, _ = DepthDaggerRunner._validate_payload(resume)
        prior_cycles, prior_transitions = (
            resume["clocks"]["completed_cycles"],
            resume["clocks"]["transitions"],
        )
    stamp_resolved_budget(
        config, args.num_envs, args.updates, completed_cycles=prior_cycles
    )
    if resume_config is not None and resume_config != config:
        raise ValueError("resume checkpoint config differs from this run")
    transitions = smoke_budget(
        args.num_envs,
        args.updates,
        completed_cycles=prior_cycles,
        prior_transitions=prior_transitions,
    )
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    _seed(args.seed)
    summary = {
        "robot": "Unitree Go2",
        "task": "Unitree-Go2-Rough-G1Cmd-Depth",
        "config": str(config_path),
        "manifest": str(manifest),
        "output": str(output),
        "num_envs": args.num_envs,
        "rollout_steps": ROLLOUT,
        "updates": args.updates,
        "transitions": transitions,
        "seed": args.seed,
        "run_name": run_name,
        "wandb_group": run_fields["group"],
        "wandb_job_type": run_fields["job_type"],
        "wandb_tags": run_fields["tags"],
    }
    if args.dry_run:
        print(json.dumps(summary, sort_keys=True))
        return 0
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    from scaldp.checkpoints.io import (
        save_checkpoint,
    )
    from scaldp.runs.depth_dagger import (
        DepthDaggerRunner,
    )

    output.mkdir(parents=True)
    logger = create_depth_logger(output, config, run_name, run_fields)
    runner = None
    try:
        runner = DepthDaggerRunner.from_config(
            config,
            settings,
            args.num_envs,
            args.device,
            args.seed,
            repo_root=ROOT,
            run_dir=output,
        )
        runner.logger = logger
        if resume:
            runner.load_checkpoint_payload(resume, training=True)
        video = config["logging"]["video"]
        if video["enabled"]:
            from scaldp.media.training import (
                align_training_video_step,
                bind_training_video,
            )

            align_training_video_step(
                runner.env, runner.transitions, runner.env.num_envs
            )
            bind_training_video(
                runner.env, logger, DepthDaggerVideoClock(runner), output
            )
        save_initial_depth_encoder(runner, config, output)
        from scaldp.checkpoints.io import (
            save_checkpoint,
        )

        checkpoint_interval = int(
            config["logging"]["checkpoint"]["interval_transitions"]
        )
        next_checkpoint = next_checkpoint_transition(
            runner.transitions, checkpoint_interval
        )
        for _ in range(args.updates):
            started = time.perf_counter()
            collection = runner.collect_rollout()
            collection_seconds = time.perf_counter() - started
            started = time.perf_counter()
            update = runner.update()
            learning_seconds = time.perf_counter() - started
            row = depth_dagger_training_row(
                collection,
                update,
                iteration=runner.completed_cycles,
                transitions=runner.transitions,
                optimizer_steps=runner.optimizer_steps,
                learning_rate=runner.optimizer.param_groups[0]["lr"],
                collection_seconds=collection_seconds,
                learning_seconds=learning_seconds,
            )
            runner.logger.set_axes(
                iteration=runner.completed_cycles, transitions=runner.transitions
            )
            runner.logger.log(row, step=runner.transitions)
            if runner.transitions >= next_checkpoint:
                save_checkpoint(
                    output / f"model_{runner.transitions}.pt",
                    runner.checkpoint_payload(),
                )
                while next_checkpoint <= runner.transitions:
                    next_checkpoint += checkpoint_interval
        payload = runner.checkpoint_payload()
        DepthDaggerRunner._validate_payload(payload)
        save_checkpoint(output / "model_final.pt", payload)
        runner.env.close()
        runner.env = None
        if runner.transitions < 50_000_000:
            record_final_smoke(
                payload,
                config,
                output,
                seed=args.seed,
                iteration=runner.completed_cycles,
                transitions=runner.transitions,
                device=args.device,
                logger=logger,
            )
    finally:
        if runner is not None and runner.env is not None:
            runner.env.close()
        logger.finish()
    print(
        json.dumps(
            summary
            | {
                "clocks": {
                    k: getattr(runner, k)
                    for k in ("transitions", "completed_cycles", "optimizer_steps")
                }
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
