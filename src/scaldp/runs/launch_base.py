#!/usr/bin/env python
"""Base TruDi CLI and admission; composes runs.lifecycle.RunSession for shared run duties.
Scope: launch_base CLI admission and execution; delegates learning, environment and records to their existing owners.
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
    "load_profile_config",
    "profile_slug",
    "nonnegative_int",
    "resolve_video_override",
    "apply_video_override",
    "apply_evaluation_interval_override",
    "expected_training_iterations",
    "depth_smoke_transition_counts",
    "require_complete_run",
    "resolve_resume_wandb_id",
    "apply_budget_override",
    "parser",
    "resolve_training_difficulty_range",
    "validate_d1_gate",
    "install_stop_handler",
    "build_run_env",
    "preflight",
    "target_minibatches",
    "capacity_check",
    "main",
]

import argparse
import copy
import json
import os
import re
import signal
import sys
from collections.abc import Callable
from typing import Any
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
D1_TASK = "Unitree-G1-Slopes"
D1_RANGE = (0.0, 0.6)
D1_RUN_NAME = "w0d-d1-slopes-cap0p6-bare-unoise-seed0-iter48"
D1_PARENT_BASELINE_COMMIT = "31d4d8d"
D1_SUBMODULE_PIN = "b9ca950fbff26724dd631a42fe697074aa87a1a7"
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "unitree_rl_mjlab")]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.runs.lifecycle import RunSession
from scaldp.checkpoints.contracts import (
    checkpoint_format_for_config,
)
from scaldp.actions.bounds import assert_log_det, resolve_action_bounds  # noqa: E402
from scaldp.runs import naming as kit_naming  # noqa: E402
from scaldp.eval.preflight import (
    check_environment,
    prepare_trudi,
    check_trudi_live,
    stamp_runner,
    write_record,
)
from scaldp.config import (  # noqa: E402
    load_config,
    load_config_sources,
    validate_config,
    validate_monitor_current,
)
from scaldp.supervision.guided_kd import resolve_guided_config  # noqa: E402
from scaldp.envs.mjlab import build_mjlab_env  # noqa: E402
from scaldp.tasks import get_task_spec  # noqa: E402
from scaldp.envs.curriculum_seed import refuse_seed_without_resume  # noqa: E402
from scaldp.runs.startup import (  # noqa: E402
    CLOCK_MODE_RANDOMIZED,
    refuse_clocks_without_resume,
    maybe_seeded_startup,
)
from scaldp.envs.builders import build_run_env
from scaldp.envs.spawn_lift import spawn_lift_requested, spawn_lift_rule
from scaldp.runs.runner import CTrudiMjlabRunner
from scaldp.media.schedule import (
    assert_video_artifact,
    assert_video_schedule,
    scheduled_video_evaluation_indices,
)
from scaldp.runs.complete import (
    enforce_complete_run,
    expected_training_iterations as run_complete_expected_training_iterations,
)
from scaldp.config_logging import apply_logging_cli
from scaldp.runs.telemetry import run_provenance, write_provenance  # noqa: E402
from scaldp.runs.identity import (
    prepare_run,
    persist_run,
    record_leg_history,
    slurm_log_path,
)  # noqa: E402
from scaldp.runs.legs import finish_leg, list_legs, start_leg  # noqa: E402
from scaldp.media.training import (  # noqa: E402
    align_training_video_step,
    bind_training_video,
    DEFAULT_TRAINING_VIDEO_INTERVAL,
    DEFAULT_TRAINING_VIDEO_LENGTH,
    build_training_env,
    positive_int,
)


CANONICAL_PROFILE = "canonical_reverse_base"
FORWARD_PROFILE = "forward_trajectory_kl_base"
# H-E70: the Gaussian student arm; same trust region family, different actor.
GAUSSIAN_PROFILE = "gaussian_reverse_base"
SUPPORTED_PROFILES = (CANONICAL_PROFILE, FORWARD_PROFILE, GAUSSIAN_PROFILE)
DEPTH_TASK_ID = "Unitree-Go2-Rough-G1Cmd-Depth"
DEPTH_SMOKE_TRANSITION_CAP = 5_000_000
DEPTH_SMOKE_UPDATE_CAP = 50


def _deep_merge(base: dict, overlay: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_profile(cli_profile: str | None) -> str:
    env_profile = os.environ.get("PROFILE")
    if cli_profile and env_profile and cli_profile != env_profile:
        raise SystemExit(
            f"profile mismatch: --profile {cli_profile!r} != PROFILE={env_profile!r}"
        )
    profile = cli_profile or env_profile or CANONICAL_PROFILE
    if profile not in SUPPORTED_PROFILES:
        raise SystemExit(
            f"unsupported Base profile {profile!r}; choose from {SUPPORTED_PROFILES}"
        )
    return profile


def load_profile_config(path: str | Path, profile: str) -> dict:
    """Load terrain-owned config and merge the selected objective-only overlay."""
    path = Path(path)
    _, source = load_config_sources(path)
    declared_profile = source.get("algorithm_profile")
    if declared_profile is not None and declared_profile != profile:
        raise SystemExit(
            f"profile mismatch: config {path} declares {declared_profile!r}, requested {profile!r}"
        )
    config = load_config(path)
    if profile == FORWARD_PROFILE:
        overlay_path = REPO_ROOT / "configs/trudi/profile_forward.yaml"
        with overlay_path.open(encoding="utf-8") as stream:
            overlay = yaml.safe_load(stream) or {}
        if any(key in overlay for key in ("task_id", "terrain_family", "teacher")):
            raise SystemExit(
                f"profile overlay {overlay_path} must not override terrain identity"
            )
        config = _deep_merge(config, overlay)
    config["algorithm_profile"] = profile
    validate_config(config)
    return config


def profile_slug(profile: str) -> str:
    # The Gaussian arm's trust region is the reverse KL, so it shares the
    # reverse output root.
    return "forward" if profile == FORWARD_PROFILE else "reverse"


def nonnegative_int(value: str) -> int:
    """Argparse type for the paper-repro-style non-negative integer knob."""
    if not re.fullmatch(r"[0-9]+", value):
        raise argparse.ArgumentTypeError(
            f"must be a non-negative integer, got {value!r}"
        )
    return int(value)


def resolve_video_override(cli_value: int | None) -> int | None:
    """Resolve VIDEO without turning an unset launcher knob into a config override."""
    raw = os.environ.get("VIDEO")
    env_value = None
    if raw not in (None, ""):
        try:
            env_value = nonnegative_int(raw)
        except argparse.ArgumentTypeError as error:
            raise SystemExit(f"VIDEO {error}") from error
    return cli_value if cli_value is not None else env_value


def apply_video_override(config: dict, override: int | None) -> int:
    """Apply the resolved cadence and return the effective value."""
    if override is not None:
        config["training"]["video_every_n_evaluations"] = override
    return int(config["training"].get("video_every_n_evaluations", 1))


def apply_evaluation_interval_override(config: dict, interval: int | None) -> None:
    """Keep the config cadence unless the caller supplies a CLI interval."""
    if interval is not None:
        config["training"]["evaluation_interval_transitions"] = interval


def expected_training_iterations(config: dict, num_envs: int | None) -> int | None:
    """Return the whole-rollout count implied by the configured transition target.

    The formula lives in trudi/run_complete.py so the student's gate derives
    the same number the Base gate does.
    """
    return run_complete_expected_training_iterations(config, num_envs)


def depth_smoke_transition_counts(
    config: dict, env_counts: list[int], max_iterations: int | None
) -> dict[int, int]:
    requested = int(config["training"]["total_transitions"])
    rollout = int(config["training"]["rollout_steps"])
    represented = {}
    for envs in env_counts:
        if envs <= 0:
            raise SystemExit("depth smoke environment count must be positive")
        updates = expected_training_iterations(config, envs) or 0
        if max_iterations is not None:
            updates = min(updates, max_iterations)
        transitions = updates * rollout * envs
        if (
            requested > DEPTH_SMOKE_TRANSITION_CAP
            or updates > DEPTH_SMOKE_UPDATE_CAP
            or transitions > DEPTH_SMOKE_TRANSITION_CAP
        ):
            raise SystemExit(
                f"depth smoke cap exceeded: {updates} updates / {transitions} transitions "
                f"(limits {DEPTH_SMOKE_UPDATE_CAP} / {DEPTH_SMOKE_TRANSITION_CAP})"
            )
        represented[envs] = transitions
    return represented


def require_complete_run(
    run_dir: Path,
    runner: object,
    final: Path | None,
    *,
    stop_requested: bool,
    target_transitions: int,
    expected_iterations: int | None,
    task: str,
    profile: str,
    seed: int,
    algorithm: str,
    wandb_run_id: str | None,
    wandb_project: str,
    resolved_config_sha256: str | None,
    config: dict,
) -> Path:
    """Base TruDi's completion gate; the shared rule is AZ WP2's, in trudi/run_complete.py."""
    return enforce_complete_run(
        run_dir,
        config,
        runner,
        final,
        stop_requested=stop_requested,
        target_transitions=target_transitions,
        expected_iterations=expected_iterations,
        task=task,
        profile=profile,
        seed=seed,
        algorithm=algorithm,
        wandb_run_id=wandb_run_id,
        wandb_project=wandb_project,
        resolved_config_sha256=resolved_config_sha256,
    )


def resolve_resume_wandb_id(
    resume_payload: dict | None, *, wandb: bool, new_run_on_resume: bool
) -> str | None:
    """The checkpoint's W&B run id, or None for a deliberate fresh run (AZ WP9).

    With --wandb on, resuming a checkpoint whose metadata carries no
    wandb_run_id would fork the history -- the same refusal the student's
    entry point has always raised -- unless --new-wandb-run-on-resume says the
    fork is deliberate. A checkpoint written with wandb disabled resumes as a
    fresh run by design only when it is allowed to.
    """
    resume_wandb_id = (resume_payload or {}).get("metadata", {}).get("wandb_run_id")
    if resume_wandb_id:
        return str(resume_wandb_id)
    if wandb and not new_run_on_resume:
        raise RuntimeError(
            "resume checkpoint is missing metadata.wandb_run_id; refusing to fork "
            "W&B history. Pass --new-wandb-run-on-resume to start a new run "
            "deliberately (it will be tagged purpose:resume)."
        )
    return None


def apply_budget_override(config: dict, total_transitions: int | None) -> None:
    """Replace training.total_transitions with --total-transitions, when given.

    A campaign .env then holds one budget for every cell, whichever config each
    cell names (H-E47). Absent flag, absent change.
    """
    if total_transitions is not None:
        config["training"]["total_transitions"] = int(total_transitions)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train a C-TruDi specialist in mjlab")
    result.add_argument("task")
    result.add_argument("--config", required=True)
    result.add_argument("--profile", choices=SUPPORTED_PROFILES)
    result.add_argument(
        "--difficulty-range",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="training terrain-generator difficulty range; requires the terrain curriculum",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--resume")
    result.add_argument(
        "--new-wandb-run-on-resume",
        action="store_true",
        help=(
            "with --wandb and --resume, allow starting a NEW wandb run when the "
            "checkpoint carries no metadata.wandb_run_id (the default refuses, "
            "since a forked history is a broken result). The new run is tagged "
            "purpose:resume and notes resumed_from_checkpoint with the path and "
            "sha256 of the checkpoint it continues"
        ),
    )
    result.add_argument(
        "--initial-episode-clocks",
        choices=("off", "randomized"),
        help=(
            "randomize each environment's episode clock at startup so resumed "
            "episodes do not end in synchronized waves. Resumed legs only: "
            "refused without --resume and never applied to a fresh run "
            "(Decision 6). Default off."
        ),
    )
    result.add_argument("--num-envs", type=int)
    result.add_argument(
        "--max-iterations", type=int, help="bounded smoke/debug override"
    )
    result.add_argument(
        "--total-transitions",
        type=positive_int,
        help=(
            "override training.total_transitions, the run's budget, so a campaign .env holds "
            "one budget for every cell (H-E47). Applied to the resolved config before any "
            "check reads it; --smoke still replaces it with the smoke budget"
        ),
    )
    result.add_argument(
        "--curriculum-audit",
        action="store_true",
        help="record terrain reset transitions to curriculum_audit.jsonl",
    )
    result.add_argument(
        "--stop-on-signal",
        action="store_true",
        help="turn SIGTERM into a clean stop after the current learner iteration",
    )
    result.add_argument(
        "--require-complete",
        action="store_true",
        help="fail unless training reaches its full transition budget without a signal stop",
    )
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument(
        "--capacity-check",
        action="store_true",
        help="probe --num-envs in this process only; exit 3 if it runs out of memory",
    )
    result.add_argument(
        "--smoke", action="store_true", help="shorten only the smoke rollout/update"
    )
    result.add_argument(
        "--seed",
        type=int,
        help=(
            "override the config's TRAINING seed (network init, environment, exploration). "
            "The evaluation protocol seeds -- evaluation.terrain_seed, evaluation.command_seed "
            "and diffusion.deployment_seed -- are deliberately NOT touched: they define the "
            "measurement, not the run, and must stay identical across every policy or the "
            "matched comparison stops being matched."
        ),
    )
    result.add_argument("--run-dir")
    result.add_argument(
        "--target-minibatch-size",
        type=int,
        help=(
            "derive training.minibatches from the resolved environment count so each "
            "minibatch holds this many transitions (locked config keeps a fixed count, "
            "which shrinks minibatches on low-capacity terrains)"
        ),
    )
    result.add_argument(
        "--run-name",
        help=(
            "wandb display name. Defaults to the legacy '<task>-<run-dir>' string, which "
            "names the task and the timestamp but NOT the algorithm -- the defect "
            "docs/current/run-naming-convention.md exists to fix. The cluster driver "
            "scripts/train_trudi_four.sh passes a conforming name; this default is kept "
            "so a direct invocation behaves as it always did."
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
    result.add_argument("--video-every-n-evaluations", type=nonnegative_int)
    result.add_argument(
        "--checkpoint-interval-transitions",
        type=positive_int,
        help="override training.checkpoint_interval_transitions",
    )
    result.add_argument(
        "--evaluation-interval-transitions",
        type=positive_int,
        help="override training.evaluation_interval_transitions",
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
    # W-0g. The Base arm carries its box in a terrain overlay, the way the W-0f arms
    # did; this pins what that overlay resolves to. `sum_j log c_j` moves if any joint's
    # box moves, and a rule is re-derived at launch from the live action scale.
    result.add_argument("--expect-action-bounds-log-det", type=float)
    result.add_argument(
        "--no-fix-evaluation-terrain",
        action="store_true",
        help=(
            "leave the evaluation environment's terrain difficulty unpinned. A task "
            "with no procedural terrain generator (Ant-Flat) has nothing to pin and "
            "must pass this; G1 tasks keep the default pinning"
        ),
    )
    result.add_argument(
        "--no-twist-metrics",
        action="store_true",
        help=(
            "disable the E3 twist/fall evaluation metrics. They read the task's "
            "'twist' command and 'fell_over' termination, which a task without "
            "either (Ant-Flat) cannot produce; G1 tasks keep the default metrics"
        ),
    )
    result.add_argument(
        "--teacher",
        help=(
            "frozen PPO teacher checkpoint for a config with a guided_distillation "
            "block (Candidate A, H-E21). Resolved, sha256-pinned and written into the "
            "run config; gate G checks it against the task before the first transition"
        ),
    )
    result.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved launch without starting simulation",
    )
    result.add_argument(
        "--d1-gate",
        action="store_true",
        help="enable the hard-locked W-0d D1 completion gate",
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
        help="historical fallback when no suite is declared; requires an existing checkpoint without managed suite provenance",
    )
    return result


def resolve_training_difficulty_range(
    config: dict, cli_range: list[float] | None
) -> tuple[float, float] | None:
    """Resolve the one permitted W-0d training environment override.

    A YAML value and an explicit CLI value must agree exactly. The resulting value
    is copied into the resolved config before any preflight or environment build.
    """
    yaml_value = config.get("training_difficulty_range")
    parsed_yaml: tuple[float, float] | None = None
    if yaml_value is not None:
        if not isinstance(yaml_value, (list, tuple)) or len(yaml_value) != 2:
            raise SystemExit(
                "training_difficulty_range must contain exactly [low, high]"
            )
        parsed_yaml = (float(yaml_value[0]), float(yaml_value[1]))
    parsed_cli = (
        (float(cli_range[0]), float(cli_range[1])) if cli_range is not None else None
    )
    if parsed_yaml is not None and parsed_cli is not None and parsed_yaml != parsed_cli:
        raise SystemExit(
            f"difficulty-range mismatch: YAML {parsed_yaml!r} != CLI {parsed_cli!r}"
        )
    resolved = parsed_cli or parsed_yaml
    if resolved is None:
        config.pop("training_difficulty_range", None)
        return None
    low, high = resolved
    if not 0.0 <= low < high <= 1.0:
        raise SystemExit(
            f"training difficulty range must increase within [0, 1], got {resolved!r}"
        )
    if config.get("task_id") != D1_TASK or resolved != D1_RANGE:
        raise SystemExit(
            "training_difficulty_range is reserved for the W-0d D1 Slopes contract "
            f"({D1_TASK}, {D1_RANGE!r})"
        )
    config["training_difficulty_range"] = [low, high]
    return resolved


def validate_d1_gate(run_dir: Path) -> dict:
    """Write the D1 completion artifact and return a fail-closed gate report."""
    failures: list[str] = []
    progress_path = run_dir / "d1_progress.jsonl"
    summary_path = run_dir / "curriculum_audit_summary.json"
    rows = []
    if progress_path.is_file():
        rows = [
            json.loads(line)
            for line in progress_path.read_text(encoding="utf-8").splitlines()
        ]
    else:
        failures.append("missing d1_progress.jsonl")
    iterations = [int(row["iteration"]) for row in rows]
    if iterations != list(range(1, 49)):
        failures.append(f"expected iterations 1..48, got {iterations!r}")
    final_row = rows[-1] if rows else None
    final_terrain_level_mean = (
        float(final_row["terrain_level_mean"]) if final_row else None
    )
    if final_terrain_level_mean is None or final_terrain_level_mean <= 0.33:
        failures.append(
            f"iteration 48 terrain_level_mean must exceed 0.33, got {final_terrain_level_mean!r}"
        )
    summary = None
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        failures.append("missing curriculum_audit_summary.json")
    reset_count = int(summary["reset_count"]) if summary is not None else None
    replay_count = (
        int(summary["replay_consistency_count"]) if summary is not None else None
    )
    if reset_count is None or replay_count != reset_count:
        failures.append(
            f"replay consistency {replay_count!r} does not equal reset count {reset_count!r}"
        )
    report = {
        "gate": "w0d-d1-slopes-cap0p6",
        "expected_iteration": 48,
        "observed_iteration": int(final_row["iteration"]) if final_row else None,
        "terrain_level_mean": final_terrain_level_mean,
        "reset_count": reset_count,
        "replay_consistency_count": replay_count,
        "passed": not failures,
        "failures": failures,
    }
    (run_dir / "d1_gate.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


# Torch reports exhaustion as OutOfMemoryError, but the warp allocator behind
# mujoco_warp raises a plain RuntimeError whose message never says "out of memory"
# (e.g. "Failed to allocate 4221804 bytes on device 'cuda:0'"). Both must fall back
# to the next candidate instead of aborting the ladder.
OUT_OF_MEMORY_MARKERS = ("out of memory", "failed to allocate")


def install_stop_handler(on_stop: Callable[[int], None]) -> None:
    """Forward Slurm's advance SIGTERM into a clean runner stop request."""
    RunSession.install_stop_handler(
        on_stop, message="[trudi] signal {signum}; stopping after the current iteration"
    )


def preflight(
    config: dict,
    device: str,
    training_difficulty_range: tuple[float, float] | None = None,
    *,
    compatibility_record: dict | None = None,
) -> int:
    compatibility_record = compatibility_record or prepare_trudi(config)
    errors: list[str] = []
    for num_envs in config["capacity_preflight"]["candidates"]:
        env = None
        try:
            print(f"[trudi] capacity preflight: {num_envs} environments", flush=True)
            candidate = copy.deepcopy(config)
            env = build_run_env(config, num_envs, device, training_difficulty_range)
            runner = CTrudiMjlabRunner(
                env, candidate, REPO_ROOT / "logs/trudi/preflight", REPO_ROOT
            )
            check_trudi_live(compatibility_record, env, runner)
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
    """Minibatch count that gives each minibatch ``target_size`` transitions.

    `training.minibatches` is a fixed count, so a terrain that only fits a quarter of
    the environments also gets quarter-size minibatches and four times as many
    optimizer steps per transition as one that fits the full count. Deriving the count
    from the resolved capacity keeps both quantities equal across terrains.
    """
    samples = rollout_steps * num_envs
    if samples % target_size:
        raise SystemExit(
            f"{samples} transitions per iteration is not divisible by minibatch size {target_size}"
        )
    return samples // target_size


def capacity_check(
    config: dict,
    num_envs: int,
    device: str,
    training_difficulty_range: tuple[float, float] | None = None,
    *,
    compatibility_record: dict | None = None,
) -> int:
    """Probe one candidate and report the verdict as an exit code.

    Terrains differ in contact density, so a count that fits one task can exhaust
    the device building another. Each candidate needs its own process: a failed
    attempt leaves warp allocations behind that make later attempts in the same
    process look infeasible.
    """
    compatibility_record = compatibility_record or prepare_trudi(config)
    env = None
    try:
        env = build_run_env(config, num_envs, device, training_difficulty_range)
        runner = CTrudiMjlabRunner(
            env, copy.deepcopy(config), REPO_ROOT / "logs/trudi/preflight", REPO_ROOT
        )
        check_trudi_live(compatibility_record, env, runner)
        runner.collect_and_update()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if isinstance(error, RuntimeError) and not any(
            marker in str(error).lower() for marker in OUT_OF_MEMORY_MARKERS
        ):
            raise
        print(f"[trudi] capacity {num_envs} exhausted: {error}", flush=True)
        return 3
    finally:
        if env is not None:
            env.close()
    print(f"[trudi] capacity ok: {num_envs}", flush=True)
    return 0


def main() -> None:
    args = parser().parse_args()
    # Resume-only options are refused before anything else runs -- before any
    # config resolution, environment construction or mutation (Decisions 6
    # and 7). The seed knob itself is read only inside trudi/ (refuse_seed_
    # without_resume), never here.
    refuse_seed_without_resume(args.resume)
    refuse_clocks_without_resume(args.initial_episode_clocks, args.resume)
    video_override = resolve_video_override(args.video_every_n_evaluations)
    profile = _resolve_profile(args.profile)
    stop_requested = False
    runner = None

    if args.stop_on_signal:

        def request_stop(_signum: int) -> None:
            nonlocal stop_requested
            stop_requested = True
            if runner is not None:
                runner.request_stop()

        install_stop_handler(request_stop)

    config = load_profile_config(args.config, profile)
    if config.get("task_id") == DEPTH_TASK_ID and args.smoke:
        raise SystemExit(
            "depth smoke uses its overlay budget and rollout; omit generic --smoke"
        )
    video_every = apply_video_override(config, video_override)
    apply_budget_override(config, args.total_transitions)
    apply_evaluation_interval_override(config, args.evaluation_interval_transitions)
    if args.checkpoint_interval_transitions is not None:
        config["training"]["checkpoint_interval_transitions"] = (
            args.checkpoint_interval_transitions
        )
    if args.expect_action_bounds_log_det is not None:
        # Before the environment is built, before a transition is spent.
        resolved_bounds = resolve_action_bounds(
            (config.get("diffusion") or {}).get("action_bounds"),
            int(config["contract"]["action_dim"]),
        )
        assert_log_det(resolved_bounds, args.expect_action_bounds_log_det)
        print(
            f"[trudi] action bounds verified: rule={resolved_bounds.rule!r} "
            f"cap={resolved_bounds.cap!r} sum(log c)={resolved_bounds.log_det!r}",
            flush=True,
        )
    validate_monitor_current(config.get("monitor_current"))
    training_difficulty_range = resolve_training_difficulty_range(
        config, args.difficulty_range
    )
    # A terrain's -Noisy variant shares that terrain's config file. Accept either,
    # then make the REQUESTED task authoritative: the capacity preflight reads
    # config["task_id"], so leaving it unbound would probe the clean environment
    # and train in the noisy one.
    if args.task not in (config["task_id"], f"{config['task_id']}-Noisy"):
        raise SystemExit(
            f"task {args.task!r} does not match config task {config['task_id']!r}"
        )
    config["task_id"] = args.task
    if spawn_lift_requested(config):
        # H-E155: a run trained with the lift records the rule id in its
        # resolved config and W&B config, not just the boolean opt-in.
        config["terrain"]["spawn_lift_rule"] = spawn_lift_rule()["id"]
    # The --no-* flags stay accepted, but only where they agree with the task's
    # registry row (H-E27 Phase B): switching off a capability the task defines is
    # a config error, not a tuning choice. A launcher that agrees keeps working,
    # and no flag at all resolves the row's own default.
    task_spec = get_task_spec(config["task_id"])
    if args.no_twist_metrics and task_spec.has_twist_command:
        raise ValueError(
            f"--no-twist-metrics contradicts {task_spec.task_id!r}, whose registry "
            "row defines a twist command"
        )
    if args.no_fix_evaluation_terrain and task_spec.has_terrain_grid:
        raise ValueError(
            f"--no-fix-evaluation-terrain contradicts {task_spec.task_id!r}, whose "
            "registry row has a terrain grid"
        )
    config["profile"] = profile
    config["run_algorithm"] = os.environ.get("RUN_ALGO", config.get("run_algorithm", "ctrudi"))
    config["profile_config"] = (
        "configs/trudi/profile_forward.yaml"
        if profile == FORWARD_PROFILE
        else "configs/trudi/shared.yaml"
    )
    if args.seed is not None:
        # Bind before the capacity preflight: it builds environments from
        # config["seed"] too, and a ladder probed under a different seed than the
        # one trained is a different measurement.
        config["seed"] = args.seed
    if args.initial_episode_clocks is not None:
        # Explicit-only: the resolved config must not grow an off-valued key on
        # every existing run. The startup coordinator reads this field after
        # runner.load, where a randomized draw can only follow a real resume.
        config["initial_episode_clocks"] = args.initial_episode_clocks
    if args.eval_preflight:
        config["eval_preflight"] = str(Path(args.eval_preflight).resolve())
    from scaldp.eval.preflight import resume_candidate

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
    # Candidate A (H-E21): pin the teacher, resolve sigma_E's rule, label the arm.
    # A config without the block resolves to None and gains no key.
    guided_record = resolve_guided_config(config, args.teacher, REPO_ROOT)
    if guided_record is not None:
        kd_lambda = float(config["guided_distillation"]["lambda"])
        # Run-naming convention section 4.2.1: additive labels, no new algorithm
        # token. Candidate A is Base TruDi plus a KD term; lambda = 0 is its
        # zero-KD control and is Base TruDi exactly. The Gaussian arm (H-E70)
        # keeps algorithm trudi-base and adds its own arm labels: the policy
        # class changed, not the algorithm family.
        if config.get("algorithm_profile") == "gaussian_reverse_base":
            arm = (
                "candidate-a-gaussian"
                if kd_lambda > 0
                else "candidate-a-gaussian-zero-kd"
            )
        else:
            arm = "candidate-a" if kd_lambda > 0 else "candidate-a-zero-kd"
        config["run_labels"] = {
            "algorithm": "trudi-base",
            "profile": "reverse-trajectory-kl",
            "arm": arm,
            "kd_lambda": kd_lambda,
        }
        print(f"[trudi] guided_distillation resolved: {guided_record}", flush=True)
    checkpoint_format = checkpoint_format_for_config(config)
    sampler = str(config.get("evaluation", {}).get("sampler", "ode"))
    if args.d1_gate:
        if os.environ.get("SCALDP_BASELINE_COMMIT") != D1_PARENT_BASELINE_COMMIT:
            raise SystemExit(
                f"D1 requires SCALDP_BASELINE_COMMIT={D1_PARENT_BASELINE_COMMIT!r}"
            )
        if os.environ.get("SCALDP_SUBMODULE_COMMIT") != D1_SUBMODULE_PIN:
            raise SystemExit(
                f"D1 requires SCALDP_SUBMODULE_COMMIT={D1_SUBMODULE_PIN!r}"
            )
        if (
            args.task != D1_TASK
            or training_difficulty_range != D1_RANGE
            or int(config["seed"]) != 0
            or args.num_envs != 2048
            or args.max_iterations != 48
            or not args.curriculum_audit
            or args.run_name != D1_RUN_NAME
        ):
            raise SystemExit(
                "D1 gate requires Slopes, seed 0, --num-envs 2048, --max-iterations 48, "
                "--difficulty-range 0.0 0.6, --curriculum-audit, and the locked run name"
            )
        config["d1_gate"] = {
            "name": "w0d-d1-slopes-cap0p6",
            "expected_iteration": 48,
            "minimum_terrain_level_mean": 0.33,
            "required_replay_consistency": "reset_count",
        }
        # D1 predates the profile checkpoint formats and is pinned to its own.
        config["checkpoint_format"] = 1
        config["d1_provenance"] = {
            "parent_baseline_commit": D1_PARENT_BASELINE_COMMIT,
            "parent_working_commit": os.environ.get(
                "SCALDP_WORKING_COMMIT", os.environ.get("SCALDP_COMMIT", "unrecorded")
            ),
            "unitree_rl_mjlab_pin": D1_SUBMODULE_PIN,
        }
    depth_represented = None
    if (
        config.get("task_id") == DEPTH_TASK_ID
        and (config.get("recipe_parameters") or {}).get("scope")
        not in {"campaign_pending_grid", "campaign", "h1a"}
    ):
        requested_envs = args.num_envs or config.get("resolved_num_envs")
        env_counts = (
            [int(requested_envs)]
            if requested_envs
            else [int(n) for n in config["capacity_preflight"]["candidates"]]
        )
        depth_represented = depth_smoke_transition_counts(
            config, env_counts, args.max_iterations
        )
    if args.dry_run:
        capacity = args.num_envs or config.get("resolved_num_envs")
        if capacity is None:
            capacity = "preflight:" + ",".join(
                str(value) for value in config["capacity_preflight"]["candidates"]
            )
        run_name = args.run_name or kit_naming.run_name(
            args.task, algo=config["run_algorithm"], seed=config["seed"],
            terrain=kit_naming.recipe_terrain(config),
            actor_reads_camera=config.get("contract", {}).get("actor_reads_camera"),
        )
        output = (
            Path(args.run_dir)
            if args.run_dir
            else (
                REPO_ROOT / "logs/trudi" / profile_slug(profile) / args.task / run_name
            )
        )
        print(
            yaml.safe_dump(
                {
                    "eval_preflight": compatibility_record
                    or {"mode": "unconfigured_preview", "admitted": False},
                    "profile": profile,
                    "task": args.task,
                    "config": str(Path(args.config)),
                    "seed": int(config["seed"]),
                    "run_name": run_name,
                    "output": str(output),
                    "wandb": {
                        "enabled": bool(args.wandb),
                        "project": args.wandb_project,
                    },
                    "capacity": capacity,
                    "requested_transitions": int(
                        config["training"]["total_transitions"]
                    ),
                    "represented_transitions": depth_represented,
                    "camera_shape": config.get("contract", {}).get("camera_shape"),
                    "teacher_observation_dim": config.get("contract", {}).get(
                        "teacher_observation_dim"
                    ),
                    "teacher_experts": (config.get("guided_distillation") or {})
                    .get("teacher", {})
                    .get("experts"),
                    "video_every_n_evaluations": video_every,
                    "num_envs": args.num_envs,
                    "max_iterations": args.max_iterations,
                    "curriculum_audit": bool(args.curriculum_audit),
                    "difficulty_range": training_difficulty_range,
                    "checkpoint_format": int(
                        config.get("checkpoint_format", checkpoint_format)
                    ),
                    "d1_gate": config.get("d1_gate"),
                    "d1_provenance": config.get("d1_provenance"),
                    "sampler": sampler,
                },
                sort_keys=False,
            ),
            end="",
            flush=True,
        )
        return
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
    from scaldp.config import require_recipe_launch_parameters

    require_recipe_launch_parameters(config)
    known_num_envs = args.num_envs or config.get("resolved_num_envs")
    if known_num_envs is not None:
        resume_run_dir = (
            Path(args.run_dir)
            if args.run_dir
            else (Path(args.resume).parent if args.resume else None)
        )
        if not resume_run_dir or not tuple(
            (resume_run_dir / "videos").glob("clip_*.mp4")
        ):
            assert_video_schedule(
                total_transitions=int(config["training"]["total_transitions"]),
                rollout_steps=int(config["training"]["rollout_steps"]),
                num_envs=int(known_num_envs),
                evaluation_interval_transitions=int(
                    config["training"]["evaluation_interval_transitions"]
                ),
                video_every_n_evaluations=video_every,
                max_iterations=args.max_iterations,
            )
    elif video_every > 0:
        # Capacity is selected by the preflight below. Permit the run when any locked
        # candidate can reach a video index; reject only when every possible rung is
        # unable to fire, so this guard cannot reject a runnable clip schedule.
        candidates = [
            int(value) for value in config["capacity_preflight"]["candidates"]
        ]
        candidate_indices = [
            scheduled_video_evaluation_indices(
                total_transitions=int(config["training"]["total_transitions"]),
                rollout_steps=int(config["training"]["rollout_steps"]),
                num_envs=candidate,
                evaluation_interval_transitions=int(
                    config["training"]["evaluation_interval_transitions"]
                ),
                max_iterations=args.max_iterations,
            )
            for candidate in candidates
        ]
        possible = [
            index
            for indices in candidate_indices
            for index in indices
            if index > 0 and index % video_every == 0
        ]
        if not possible:
            raise RuntimeError(
                "video schedule cannot produce a clip: "
                f"evaluation iteration count={max(map(len, candidate_indices), default=0)}, "
                f"video interval={video_every}, video burn-in=0 evaluation iterations, "
                f"capacity candidates={candidates}"
            )
    num_envs = args.num_envs or config.get("resolved_num_envs")
    if num_envs is None:
        num_envs = preflight(
            config,
            args.device,
            training_difficulty_range,
            compatibility_record=compatibility_record,
        )
    config["resolved_num_envs"] = num_envs
    config["resolved_device"] = args.device
    from scaldp.config import (
        apply_target_minibatch_size,
        enforce_scope_env_counts,
    )

    enforce_scope_env_counts(config, num_envs)
    effective_target = args.target_minibatch_size or config["training"].get(
        "target_minibatch_size"
    )
    if effective_target:
        minibatches = apply_target_minibatch_size(
            config, num_envs, cli_target=args.target_minibatch_size
        )
        print(
            f"[trudi] minibatches={minibatches} "
            f"for {effective_target}-transition minibatches at {num_envs} environments",
            flush=True,
        )
    if args.capacity_check:
        raise SystemExit(
            capacity_check(
                config,
                num_envs,
                args.device,
                training_difficulty_range,
                compatibility_record=compatibility_record,
            )
        )
    if args.preflight_only:
        output = (
            REPO_ROOT
            / "logs/trudi/preflight"
            / profile_slug(profile)
            / f"{args.task}.resolved.yaml"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(output)
        return
    requested_name = args.run_name or kit_naming.run_name(
        args.task, algo=config["run_algorithm"], seed=config["seed"],
        terrain=kit_naming.recipe_terrain(config),
            actor_reads_camera=config.get("contract", {}).get("actor_reads_camera"),
    )
    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else (
            Path(args.resume).parent
            if args.resume
            else (
                REPO_ROOT
                / "logs/trudi"
                / profile_slug(profile)
                / args.task
                / requested_name
            )
        )
    )
    apply_logging_cli(config, args)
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
    resume_wandb_id: str | None = None
    resume_payload: dict | None = None
    if args.resume:
        from scaldp.checkpoints.io import (
            load_checkpoint,
        )

        resume_payload = load_checkpoint(args.resume, map_location="cpu")
        resume_wandb_id = resolve_resume_wandb_id(
            resume_payload,
            wandb=args.wandb,
            new_run_on_resume=args.new_wandb_run_on_resume,
        )
    # Reserve before writing any identity/config/provenance or opening W&B.
    start_leg(
        run_dir,
        start_transitions=identity["start_transitions"],
        start_iterations=identity["start_iterations"],
        target_transitions=int(config["training"]["total_transitions"]),
        target_iterations=expected_training_iterations(config, num_envs),
        slurm_log_path=slurm_log_path(),
    )
    env = None
    logger = None
    try:
        persist_run(identity["identity"], run_dir)
        (run_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        # Explicit, because config["seed"] otherwise reaches only build_mjlab_env and the
        # per-environment exploration generators (trudi/algorithm.py). Without this the
        # actor/critic weights would initialise identically for every seed, and a "seed
        # sweep" would vary the environment alone.
        torch.manual_seed(config["seed"])
        # The task's validated contract gates BOTH the env adapter and the runner, so the
        # loud build-time check names the task actually being run: G1 values equal the
        # defaults, Ant-Flat names (48, 48, 8) at 60 Hz.
        contract_block = config["contract"]
        expected_contract = (
            int(contract_block["actor_observation_dim"]),
            int(contract_block["critic_observation_dim"]),
            int(contract_block["action_dim"]),
        )
        expected_step_dt = 1.0 / float(contract_block["control_frequency_hz"])
        env = build_training_env(
            build_run_env,
            config,
            num_envs,
            args.device,
            training_difficulty_range=training_difficulty_range,
            expected_contract=expected_contract,
            expected_step_dt=expected_step_dt,
            training_video=args.training_video,
            run_dir=run_dir,
            interval=args.training_video_interval,
            length=args.training_video_length,
        )
        # Read the wandb run id out of the checkpoint BEFORE opening the logger, so a resumed
        # run continues its original wandb run rather than starting a second one. The logger is
        # constructed before `runner.load()`, so the id cannot come from the runner. A checkpoint
        # written with wandb disabled carries no id: with --wandb on that is a refused fork
        # unless --new-wandb-run-on-resume makes it deliberate (AZ WP9).
        if args.resume:
            if resume_wandb_id:
                print(f"[trudi] resuming wandb run {resume_wandb_id}", flush=True)
            else:
                print(
                    "[trudi] checkpoint carries no wandb run id; starting a new run",
                    flush=True,
                )
        # AZ WP9: a deliberate fresh run over a checkpoint is marked, so the fork
        # is legible in W&B instead of looking like a continuation.
        deliberate_resume_fork = bool(
            args.resume and args.new_wandb_run_on_resume and args.wandb
        )
        resume_checkpoint_path = args.resume
        check_environment(compatibility_record, env)
        logger = RunSession.open(
            args.wandb,
            project=args.wandb_project,
            # Historical directories retain their original display name on resume.
            run_name=identity["run_name"],
            config=config,
            log_root=REPO_ROOT / "logs",
            run_dir=run_dir,
            resume_id=resume_wandb_id,
            tags=["purpose:resume"] if deliberate_resume_fork else None,
        )
        # LA cadence: the commit, Slurm ids, config hash and output root are recorded
        # where the run's evidence is read from, in W&B and on disk. The disk copy is
        # written even when --wandb is off.
        provenance = run_provenance(run_dir, run_dir / "resolved_config.yaml")
        logger.note("provenance", provenance)
        write_provenance(run_dir / "provenance.json", provenance)
        if (
            deliberate_resume_fork
            and resume_payload is not None
            and resume_checkpoint_path is not None
        ):
            from scaldp.config import sha256 as config_sha256  # noqa: PLC0415

            logger.note(
                "resumed_from_checkpoint",
                {
                    "path": str(Path(resume_checkpoint_path).resolve()),
                    "sha256": config_sha256(resume_checkpoint_path),
                },
            )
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
    training_error: BaseException | None = None
    final: Path | None = None
    try:
        print(
            f"[trudi] profile={profile} format=v{checkpoint_format} task={args.task} "
            f"seed={config['seed']} output={run_dir} sampler={sampler} "
            f"wandb={args.wandb} capacity={num_envs} video_every={video_every}",
            flush=True,
        )
        # The same validated contract gates the runner; the two --no-* flags
        # state False where the task's registry row agrees, and None resolves the
        # row's own default.
        runner = CTrudiMjlabRunner(
            env,
            config,
            run_dir,
            REPO_ROOT,
            logger,
            args.video_seconds,
            curriculum_audit=args.curriculum_audit,
            expected_contract=expected_contract,
            expected_step_dt=expected_step_dt,
            twist_metrics=False if args.no_twist_metrics else None,
            fix_evaluation_terrain=False if args.no_fix_evaluation_terrain else None,
        )
        if stop_requested:
            runner.request_stop()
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
        # Resume seeding: with TRUDI_CURRICULUM_SEED set, the startup relocation
        # (Fix A of docs/stale/resume-seed-fix.md, trudi/training_start.py)
        # applies the recorded occupancy and then runs one curriculum-suppressed
        # _reset_idx over all environments, so the robots stand on the seeded
        # tiles with fresh observations before the first rollout. Why the
        # suppression is load-bearing: the construction resets place robots on
        # mjlab's drawn tiles, the seed rewrites the assignment without moving
        # anyone, and an unsuppressed administrative reset computes the
        # curriculum term BEFORE placement (manager_based_rl_env.py:489–492) --
        # so it evaluates the robots' stale root positions against the freshly
        # seeded origins, a tile offset that can promote or demote erroneously.
        # (The label-only W-0i 6931466 resume showed the same stale-root
        # evaluation at its first real episode ends: 13.1/58.1 m mean
        # distances.) Without the knob -- and without --initial-episode-clocks
        # randomized, which is refused above unless --resume (Decision 6) --
        # the helper returns before touching anything.
        startup = maybe_seeded_startup(runner)
        if startup is not None:
            print(
                f"[trudi] startup relocation applied: {startup['num_envs']} envs "
                f"onto seeded tiles (version {startup['version']}, "
                f"startup seed {startup['startup_seed']})",
                flush=True,
            )
            if startup.get("seed_note"):
                print(f"[trudi] {startup['seed_note']}", flush=True)
            clocks = startup.get("initial_episode_clocks") or {}
            if clocks.get("mode") == CLOCK_MODE_RANDOMIZED:
                offsets = clocks.get("offsets") or []
                print(
                    f"[trudi] initial episode clocks randomized over "
                    f"[0, {clocks['max_episode_length']}): min {min(offsets)}, "
                    f"max {max(offsets)}, pending first episodes "
                    f"{len(clocks['pending_envs'])}",
                    flush=True,
                )
        final = runner.train(max_iterations=args.max_iterations)
        print(f"[trudi] final checkpoint: {final}")
        if args.d1_gate:
            gate = validate_d1_gate(run_dir)
            print(json.dumps(gate, sort_keys=True), flush=True)
            if not gate["passed"]:
                raise SystemExit(1)
        if final is not None and final.name == "model_final.pt":
            assert_video_artifact(run_dir, video_every)
        if final is not None and final.name == "model_final.pt" and not stop_requested:
            require_complete_run(
                run_dir,
                runner,
                final,
                stop_requested=stop_requested,
                target_transitions=int(config["training"]["total_transitions"]),
                expected_iterations=expected_training_iterations(config, num_envs),
                task=args.task,
                profile=profile,
                seed=int(config["seed"]),
                algorithm=str(config["run_algorithm"]),
                wandb_run_id=wandb_run_id,
                wandb_project=args.wandb_project,
                resolved_config_sha256=provenance["resolved_config_sha256"],
                config=config,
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
                        else "complete"
                        if final is not None and final.name == "model_final.pt"
                        else "stopped"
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
    if args.d1_gate:
        gate = validate_d1_gate(run_dir)
        print(json.dumps(gate, sort_keys=True), flush=True)
        if not gate["passed"]:
            raise SystemExit(1)
    if training_error is not None:
        raise training_error
    # A wall-clock signal deliberately returns the latest ordinary checkpoint so
    # the launcher can resume the same cell. It has not completed a run yet, so
    # only require its requested clip once model_final proves completion.


if __name__ == "__main__":
    main()
