#!/usr/bin/env python
"""Action-matching CLI and contracts; composes runs.lifecycle.RunSession for shared run duties.
Scope: launch_action_matching CLI admission and execution; delegates learning, environment and records to their existing owners.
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
    "action_rate_route_half_widths",
    "apply_runtime_config_overrides",
    "checkpoint_wandb_run_id",
    "parser",
    "main",
]

import argparse
import json
import os
import signal
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "unitree_rl_mjlab")]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402
import yaml  # noqa: E402

from scaldp.runs.lifecycle import RunSession
from scaldp.runs import naming as kit_naming  # noqa: E402
from scaldp.eval.preflight import (
    check_environment,
    prepare_trudi,
    check_trudi_live,
    stamp_runner,
    write_record,
    resume_candidate,
)
from scaldp.actions.bounds import (
    assert_log_det,
    parse_action_bounds_option,
    resolve_action_bounds,
)
from scaldp.config_action_matching import (
    ACTION_MATCHING_TASK_CONTRACTS,
    load_action_matching_config,
)
from scaldp.actions.projection import (
    config_action_support,
)
from scaldp.runs.action_matching_runner import (
    ActionMatchingMjlabRunner,
)
from scaldp.checkpoints.io import (
    load_checkpoint,
)
from scaldp.envs.curriculum_seed import refuse_seed_without_resume  # noqa: E402
from scaldp.supervision.ppo import (
    TeacherRouter,
    load_ppo_teacher,
    load_teacher_manifest,
)  # noqa: E402
from scaldp.envs.builders import (
    build_flat_task_env,
    build_mixed_family_env,
    build_mixed_run_env,
)  # noqa: E402
from scaldp.runs.complete import enforce_complete_run, expected_training_iterations
from scaldp.config_logging import apply_logging_cli
from scaldp.runs.telemetry import run_provenance, write_provenance  # noqa: E402
from scaldp.runs.identity import (
    prepare_run,
    persist_run,
    record_leg_history,
    slurm_log_path,
)  # noqa: E402
from scaldp.runs.legs import finish_leg, list_legs, start_leg  # noqa: E402
from scaldp.runs.startup import (  # noqa: E402
    CLOCK_MODE_RANDOMIZED,
    refuse_clocks_without_resume,
)
from scaldp.media.training import (  # noqa: E402
    align_training_video_step,
    bind_training_video,
    DEFAULT_TRAINING_VIDEO_INTERVAL,
    DEFAULT_TRAINING_VIDEO_LENGTH,
    build_training_env,
    positive_int,
)


def action_rate_route_half_widths(config: dict) -> tuple[float, ...] | None:
    """The tanh route's per-joint half-widths, from the config's own support resolution.

    The reward route and the actor must read one box: the half-widths come from
    ``config_action_support`` -- the resolution the trainer repeats and verifies against
    the live action term -- and never from a second bounds path.
    """
    if (config.get("rewards") or {}).get("action_rate_space", "raw") != "tanh":
        return None
    return tuple(float(value) for value in config_action_support(config).c)


def apply_runtime_config_overrides(
    config: dict, *, disable_monitor_current: bool
) -> dict:
    """Apply per-process CLI overrides without changing the source config."""
    if disable_monitor_current:
        config["monitor_current"] = dict(
            config.get("monitor_current") or {}, enabled=False
        )
    return config


def checkpoint_wandb_run_id(path: str | Path) -> str | None:
    """Read the W&B identity from a resume checkpoint without touching CUDA."""
    payload = load_checkpoint(path, map_location="cpu")
    metadata = payload.get("metadata") or {}
    run_id = metadata.get("wandb_run_id")
    if run_id is None:
        return None
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(
            "resume checkpoint metadata wandb_run_id must be a non-empty string"
        )
    return run_id


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__.split("\nScope:", 1)[0])
    result.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs/trudi/action_matching_student.yaml"),
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--num-envs", type=int, default=64)
    result.add_argument("--max-iterations", type=int)
    result.add_argument(
        "--target-minibatch-size",
        type=int,
        help=(
            "derive training.minibatches from the resolved environment count so each "
            "minibatch holds this many transitions (the recipes' "
            "training.target_minibatch_size applies when the flag is absent)"
        ),
    )
    result.add_argument("--run-dir")
    result.add_argument("--resume")
    result.add_argument(
        "--initial-episode-clocks",
        choices=("off", "randomized"),
        help=(
            "randomize each environment's episode clock at startup so resumed "
            "episodes do not end in synchronized waves. Resumed legs only: "
            "refused without --resume, as in scripts/train_trudi_mjlab.py"
        ),
    )
    result.add_argument("--disable-monitor-current", action="store_true")
    result.add_argument(
        "--curriculum-audit",
        action="store_true",
        help=(
            "record terrain reset transitions to curriculum_audit.jsonl with the "
            "same outputs as the Base trainer. Requires the mixed-family grid: "
            "the audit reads the terrain-levels curriculum term, which a "
            "gridless task does not run"
        ),
    )
    result.add_argument("--seed", type=int)
    result.add_argument("--wandb", action="store_true")
    result.add_argument(
        "--wandb-project", default=os.environ.get("WANDB_PROJECT", "scaldp-trudi")
    )
    result.add_argument("--run-name")
    result.add_argument("--video-seconds", type=float, default=10.0)
    result.add_argument("--smoke", action="store_true")
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--stop-on-signal", action="store_true")
    result.add_argument("--total-transitions", type=int)
    result.add_argument("--checkpoint-interval-transitions", type=int)
    result.add_argument("--evaluation-interval-transitions", type=int)
    result.add_argument("--video-every-n-evaluations", type=int)
    result.add_argument(
        "--require-complete",
        action="store_true",
        help=(
            "fail unless training reaches its full transition budget without a "
            "signal stop and wrote every evaluation a full run owes, recording "
            "run_complete.json (v2) on success. New campaigns pass it; legacy "
            "invocations are unchanged"
        ),
    )
    result.add_argument(
        "--training-video", action=argparse.BooleanOptionalAction, default=True
    )
    result.add_argument(
        "--training-video-interval",
        type=positive_int,
        default=DEFAULT_TRAINING_VIDEO_INTERVAL,
        help="Global transitions between training captures",
    )
    result.add_argument(
        "--training-video-length",
        type=positive_int,
        default=DEFAULT_TRAINING_VIDEO_LENGTH,
    )
    # W-0g. The student config is task-agnostic and canonical, so the box comes from the
    # launcher rather than from a duplicate config that would drift from it. Accepts a
    # bare scalar (the pre-W-0g form) or `rule[:parameter]`.
    result.add_argument("--action-bounds")
    result.add_argument("--expect-action-bounds-log-det", type=float)
    result.add_argument(
        "--teacher",
        help=(
            "path to a frozen PPO teacher checkpoint, for a task with no teacher "
            "manifest (Ant-Flat; its overlay sets teacher_manifest: null). Loaded "
            "under the task's own (observation, action) contract and routed as the "
            "single family the overlay declares. The path is resolved and recorded "
            "in the run config, so checkpoints hash the exact bytes they "
            "distilled from and a resume reproduces the same config digest."
        ),
    )
    result.add_argument(
        "--eval-preflight-only",
        action="store_true",
        help="check declared eval compatibility without allocation or run registration",
    )
    result.add_argument(
        "--eval-preflight",
        help="training-intent/v1 YAML for the declared evaluation suite",
    )
    result.add_argument(
        "--legacy-eval-resume",
        action="store_true",
        help="explicit historical continuation with an existing checkpoint",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    # Resume-only options are refused before the config is read or an environment
    # exists, with the Base trainer's refusals (Decisions 6 and 7 of
    # docs/stale/resume-seed-fix.md). The seed knob is read only inside trudi/.
    refuse_seed_without_resume(args.resume)
    refuse_clocks_without_resume(args.initial_episode_clocks, args.resume)
    config = load_action_matching_config(args.config)
    if args.eval_preflight:
        config["eval_preflight"] = str(Path(args.eval_preflight).resolve())
    compatibility_record = None
    if (
        args.eval_preflight_only
        or not args.dry_run
        or config.get("eval_preflight")
        or args.legacy_eval_resume
    ):
        compatibility_record = prepare_trudi(
            config,
            resume=resume_candidate(args.resume, args.run_dir),
            legacy_resume=args.legacy_eval_resume,
        )
    if args.eval_preflight_only:
        print(json.dumps(compatibility_record, sort_keys=True))
        return
    task = ACTION_MATCHING_TASK_CONTRACTS[str(config["task_id"])]
    if args.teacher is not None:
        if config.get("teacher_manifest"):
            raise ValueError(
                "--teacher names a bare checkpoint and the config already names a "
                "teacher_manifest; a run distils from exactly one teacher source"
            )
        config["teacher_path"] = str(Path(args.teacher).resolve())
    elif task.gridless:
        raise ValueError(
            f"{task.task_id} has no teacher_manifest; pass --teacher with the frozen "
            "PPO checkpoint to distil from"
        )
    if args.action_bounds is not None:
        config.setdefault("diffusion", {})["action_bounds"] = (
            parse_action_bounds_option(args.action_bounds)
        )
    if args.expect_action_bounds_log_det is not None:
        # Before anything is built. A box that is not the pre-registered one must stop
        # the job, not produce a run whose evidence is filed against the wrong support.
        resolved = resolve_action_bounds(
            (config.get("diffusion") or {}).get("action_bounds"),
            int(config["contract"]["action_dim"]),
        )
        assert_log_det(resolved, args.expect_action_bounds_log_det)
        print(
            f"[action-matching] action bounds verified: rule={resolved.rule!r} "
            f"cap={resolved.cap!r} sum(log c)={resolved.log_det!r}",
            flush=True,
        )
    apply_runtime_config_overrides(
        config, disable_monitor_current=args.disable_monitor_current
    )
    if args.seed is not None:
        config["seed"] = args.seed
    if args.initial_episode_clocks is not None:
        # Explicit-only, as in the Base trainer: existing resolved configs gain no
        # off-valued key. The startup coordinator reads the field after runner.load.
        config["initial_episode_clocks"] = args.initial_episode_clocks
    if args.smoke:
        config["training"].update(
            total_transitions=args.num_envs * 8,
            rollout_steps=4,
            epochs=1,
            minibatches=1,
            checkpoint_interval_transitions=args.num_envs * 4,
            evaluation_interval_transitions=args.num_envs * 4,
        )
        config["evaluation"]["episodes"] = 0
    if args.total_transitions is not None:
        config["training"]["total_transitions"] = args.total_transitions
    if args.checkpoint_interval_transitions is not None:
        config["training"]["checkpoint_interval_transitions"] = (
            args.checkpoint_interval_transitions
        )
    if args.evaluation_interval_transitions is not None:
        config["training"]["evaluation_interval_transitions"] = (
            args.evaluation_interval_transitions
        )
    if args.video_every_n_evaluations is not None:
        config["training"]["video_every_n_evaluations"] = args.video_every_n_evaluations
    apply_logging_cli(config, args)
    if not args.dry_run:
        from scaldp.config import require_recipe_launch_parameters

        require_recipe_launch_parameters(config)
    if config.get("contract", {}).get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
        from scaldp.supervision.guided_kd import resolve_depth_am_config

        resolve_depth_am_config(config, REPO_ROOT)
    config["resolved_num_envs"] = args.num_envs
    config["resolved_device"] = args.device
    from scaldp.config import (
        apply_target_minibatch_size,
        enforce_scope_env_counts,
    )

    # The same env-count switch the Base trainer runs: the recipe fixes the
    # minibatch size, the count follows the env count, and a final or H1a
    # recipe refuses an env count outside the two ratified options.
    enforce_scope_env_counts(config, args.num_envs)
    effective_target = args.target_minibatch_size or config["training"].get(
        "target_minibatch_size"
    )
    if effective_target:
        minibatches = apply_target_minibatch_size(
            config, args.num_envs, cli_target=args.target_minibatch_size
        )
        print(
            f"[action-matching] minibatches={minibatches} for "
            f"{effective_target}-transition minibatches at {args.num_envs} environments",
            flush=True,
        )
    if args.dry_run:
        print(
            yaml.safe_dump(
                {
                    "eval_preflight": compatibility_record
                    or {"mode": "unconfigured_preview", "admitted": False},
                    "mode": "action_matching",
                    "config": args.config,
                    "device": args.device,
                    "num_envs": args.num_envs,
                    "seed": config["seed"],
                    "smoke": args.smoke,
                },
                sort_keys=False,
            ),
            end="",
        )
        return

    families = tuple(config["student"]["families"])
    requested_name = args.run_name or kit_naming.run_name(
        config["task_id"], algo="trudi-action-matching", seed=config["seed"],
        terrain=kit_naming.recipe_terrain(config),
            actor_reads_camera=config.get("contract", {}).get("actor_reads_camera"),
    )
    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else (
            Path(args.resume).parent
            if args.resume
            else REPO_ROOT / "logs/trudi/action_matching" / requested_name
        )
    )
    identity = prepare_run(
        run_dir, config, explicit_resume=args.resume, requested_name=requested_name
    )
    args.resume = (
        str(identity["checkpoint"]) if identity["checkpoint"] is not None else None
    )
    compatibility_record = prepare_trudi(
        config,
        resume=args.resume,
        legacy_resume=args.legacy_eval_resume,
    )
    resume_id = checkpoint_wandb_run_id(args.resume) if args.resume else None
    if args.resume and args.wandb and resume_id is None:
        raise RuntimeError(
            "resume checkpoint is missing metadata.wandb_run_id; refusing to fork W&B history"
        )
    runner = None
    stop_requested = False
    if args.stop_on_signal:

        def request_stop(_signum: int, _frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True
            if runner is not None:
                runner.request_stop()

        RunSession.install_stop_handler(lambda signum: request_stop(signum, None))
    start_leg(
        run_dir,
        start_transitions=identity["start_transitions"],
        start_iterations=identity["start_iterations"],
        target_transitions=int(config["training"]["total_transitions"]),
        target_iterations=expected_training_iterations(config, args.num_envs),
        slurm_log_path=slurm_log_path(),
    )
    env = None
    logger = None
    try:
        persist_run(identity["identity"], run_dir)
        (run_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        torch.manual_seed(int(config["seed"]))
        if task.gridless:
            env = build_training_env(
                build_flat_task_env,
                args.num_envs,
                args.device,
                int(config["seed"]),
                task_id=task.task_id,
                family=families[0],
                expected_contract=(
                    task.actor_obs_dim,
                    task.critic_obs_dim,
                    task.action_dim,
                ),
                expected_step_dt=task.dt,
                trudi_config=config,
                training_video=args.training_video,
                run_dir=run_dir,
                interval=args.training_video_interval,
                length=args.training_video_length,
            )
        elif config.get("contract", {}).get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
            env = build_training_env(
                build_mixed_run_env,
                config,
                args.num_envs,
                args.device,
                int(config["seed"]),
                training_video=args.training_video,
                run_dir=run_dir,
                interval=args.training_video_interval,
                length=args.training_video_length,
            )
        else:
            terrain = config["terrain"]
            env = build_training_env(
                build_mixed_family_env,
                args.num_envs,
                args.device,
                int(config["seed"]),
                task_id=task.task_id,
                families=families,
                num_rows=int(terrain["num_rows"]),
                num_cols=int(terrain["num_cols"]),
                terrain_seed=int(terrain["seed"]),
                difficulty_range=tuple(terrain["difficulty_range"]),
                restrict_to_teacher_subterrains=bool(
                    terrain["restrict_to_teacher_subterrains"]
                ),
                family_allocation=str(terrain.get("family_allocation", "proportional")),
                action_rate_half_widths=action_rate_route_half_widths(config),
                action_support=config_action_support(config),
                training_video=args.training_video,
                run_dir=run_dir,
                interval=args.training_video_interval,
                length=args.training_video_length,
            )
        if task.gridless:
            teacher = load_ppo_teacher(
                config["teacher_path"],
                device=args.device,
                expected_contract=(task.actor_obs_dim, task.action_dim),
            )
            teachers = TeacherRouter({families[0]: teacher}, families)
        elif config.get("contract", {}).get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
            from scaldp.supervision.guided_kd import load_depth_am_gate

            teachers = load_depth_am_gate(config, REPO_ROOT, device=args.device)
            teachers.validate_environment(env)
            teachers.validate_routing(env.oracle.families)
        else:
            teachers = load_teacher_manifest(
                REPO_ROOT / config["teacher_manifest"],
                REPO_ROOT,
                device=args.device,
                families=families,
            )
        check_environment(compatibility_record, env)
        logger = RunSession.open(
            args.wandb,
            project=args.wandb_project,
            run_name=identity["run_name"],
            config=config,
            log_root=REPO_ROOT / "logs",
            run_dir=run_dir,
            resume_id=resume_id,
        )
        # Provenance in the W&B config and on disk, like the Base trainer (LA cadence).
        provenance = run_provenance(run_dir, run_dir / "resolved_config.yaml")
        logger.note("provenance", provenance)
        write_provenance(run_dir / "provenance.json", provenance)
        # Captured before logger.finish() clears the run; the completion marker carries it.
        wandb_run_id = logger.run_id
    except BaseException:
        finish_leg(
            run_dir,
            ended="failed",
            end_transitions=None,
            end_iterations=None,
            slurm_log=slurm_log_path(),
        )
        if (run_dir / "run_identity.json").exists():
            record_leg_history(
                identity["identity"],
                run_dir,
                ended="failed",
                end_transitions=None,
                end_iterations=None,
            )
        if logger is not None:
            logger.finish()
        if env is not None:
            env.close()
        raise
    final = None
    training_error = None
    try:
        runner = ActionMatchingMjlabRunner(
            env,
            config,
            run_dir,
            REPO_ROOT,
            teachers,
            logger,
            args.video_seconds,
            curriculum_audit=args.curriculum_audit,
        )
        if args.resume:
            runner.load(args.resume)
        compatibility_record = check_trudi_live(compatibility_record, env, runner)
        stamp_runner(runner, compatibility_record)
        write_record(run_dir, compatibility_record)
        if args.training_video:
            align_training_video_step(
                env,
                int(runner.trainer.global_transitions),
                int(env.num_envs),
            )
            bind_training_video(env, logger, runner.trainer, run_dir)
        # Seeded resume (docs/stale/resume-seed-fix.action-matching-port.md). The shared
        # coordinator applies the resume seed file, runs one curriculum-suppressed reset
        # of every environment so the robots stand on their seeded tiles, optionally
        # staggers the episode clocks, and refreshes the observation caches -- all before
        # the first action. Without the knob and without --initial-episode-clocks
        # randomized it returns before touching anything.
        startup = runner.seeded_startup()
        if startup is not None:
            print(
                f"[action-matching] startup relocation applied: {startup['num_envs']} envs "
                f"onto seeded tiles (version {startup['version']}, "
                f"startup seed {startup['startup_seed']})",
                flush=True,
            )
            if startup.get("seed_note"):
                print(f"[action-matching] {startup['seed_note']}", flush=True)
            clocks = startup.get("initial_episode_clocks") or {}
            if clocks.get("mode") == CLOCK_MODE_RANDOMIZED:
                offsets = clocks.get("offsets") or []
                print(
                    f"[action-matching] initial episode clocks randomized over "
                    f"[0, {clocks['max_episode_length']}): min {min(offsets)}, "
                    f"max {max(offsets)}, pending first episodes "
                    f"{len(clocks['pending_envs'])}",
                    flush=True,
                )
        final = runner.train(max_iterations=args.max_iterations)
        print(f"[action-matching] final checkpoint: {final}")
        if final is not None and final.name == "model_final.pt" and not stop_requested:
            enforce_complete_run(
                run_dir,
                config,
                runner,
                final,
                stop_requested=stop_requested,
                target_transitions=int(config["training"]["total_transitions"]),
                expected_iterations=expected_training_iterations(config, args.num_envs),
                task=str(config["task_id"]),
                profile=config["algorithm_profile"]
                if config.get("contract", {}).get("camera_shape")
                else None,
                seed=int(config["seed"]),
                algorithm="trudi-action-matching",
                wandb_run_id=wandb_run_id,
                wandb_project=args.wandb_project,
                resolved_config_sha256=provenance["resolved_config_sha256"],
            )
    except BaseException as error:
        training_error = error
    finally:
        try:
            try:
                if runner is not None:
                    runner.close()
                transitions = getattr(
                    getattr(runner, "trainer", None), "global_transitions", None
                )
                iterations = getattr(
                    getattr(runner, "trainer", None), "iteration", None
                )
                leg_status = (
                    "failed"
                    if training_error is not None
                    else (
                        "stopped"
                        if stop_requested
                        or final is None
                        or final.name != "model_final.pt"
                        else "complete"
                    )
                )
                finish_leg(
                    run_dir,
                    ended=leg_status,
                    end_transitions=int(transitions)
                    if transitions is not None
                    else None,
                    end_iterations=int(iterations) if iterations is not None else None,
                    slurm_log=slurm_log_path(),
                )
                record_leg_history(
                    identity["identity"],
                    run_dir,
                    ended=leg_status,
                    end_transitions=int(transitions)
                    if transitions is not None
                    else None,
                    end_iterations=int(iterations) if iterations is not None else None,
                )
                logger.note("legs", list_legs(run_dir))  # type: ignore[arg-type]  # W&B config accepts lists
            finally:
                logger.close(
                    cleanup=env.close,
                    flush_media=logger.training_media_flush(
                        run_dir / "videos" / "train",
                        enabled=args.training_video,
                        num_envs=int(env.num_envs),
                        final_transition_step=int(
                            getattr(
                                getattr(runner, "trainer", None),
                                "global_transitions",
                                0,
                            )
                        ),
                    ),
                )
        except BaseException as cleanup_error:
            if training_error is not None:
                raise training_error from cleanup_error
            raise
    if training_error is not None:
        raise training_error


if __name__ == "__main__":
    main()
