"""Scope: run_complete records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.

The ``run_complete.json`` completion marker both trainers write (AZ WP2).

v2 keeps every v1 field and adds the identity and evidence-count facts the
logging authority's cadence rule asks for: which algorithm ran, which W&B run
and project own its history, which Slurm job produced it, which source commit
and resolved-config hash it trained under, and whether the evaluations and
clips a complete run owes are actually on disk.

One module owns the marker so the Base trainer and the action-matching student
cannot drift: same schema constant, same counting rules, same writer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

RUN_COMPLETE_SCHEMA_V2 = "trudi-run-complete/v2"
# v1 markers stay readable; every consumer accepts both (frozen records).
RUN_COMPLETE_SCHEMAS = ("trudi-run-complete/v1", RUN_COMPLETE_SCHEMA_V2)


def source_commit() -> str:
    """The commit the run trained under, or the honest ``unrecorded``."""
    return (
        os.environ.get("SCALDP_WORKING_COMMIT")
        or os.environ.get("SCALDP_COMMIT")
        or "unrecorded"
    )


def evaluations_expected(config: dict[str, Any]) -> int:
    """The evaluation count a full-budget run owes: floor(total / interval)."""
    if (config.get("logging") or {}).get("eval", {}).get("enabled") is False:
        return 0
    training = config.get("training") or {}
    total = int(training.get("total_transitions", 0))
    interval = int(training.get("evaluation_interval_transitions", 0))
    if interval <= 0:
        return 0
    return total // interval


def count_written_evaluations(run_dir: Path) -> int:
    """Evaluation records with episodes > 0; unreadable records do not count."""
    written = 0
    for path in Path(run_dir).glob("evaluation_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        episodes = payload.get("episodes")
        if type(episodes) is int and episodes > 0:
            written += 1
    return written


def count_written_clips(run_dir: Path) -> int:
    """Training clips on disk."""
    return sum(1 for _ in (Path(run_dir) / "videos").glob("clip_*.mp4"))


def count_failed_evaluations(run_dir: Path) -> int:
    """Failed-evaluation evidence files (AZ WP7), slices included."""
    failed = sum(1 for _ in Path(run_dir).glob("evaluation_failed_*.json"))
    failed += sum(1 for _ in Path(run_dir).glob("stairs_slice_failed_*.json"))
    return failed


def completion_marker(
    run_dir: Path,
    config: dict[str, Any],
    *,
    algorithm: str,
    task: str,
    profile: str | None,
    seed: int,
    target_transitions: int,
    actual_transitions: int | None,
    expected_iterations: int | None,
    actual_iterations: int | None,
    final_checkpoint: str,
    wandb_run_id: str | None,
    wandb_project: str,
    resolved_config_sha256: str | None,
) -> dict[str, Any]:
    """Assemble the v2 marker from the facts the caller already verified.

    ``slurm_job_id``/``slurm_array_task_id`` come from the environment and stay
    ``null`` outside Slurm; ``source_commit`` falls back to ``unrecorded``
    rather than a placeholder commit.
    """
    return {
        "schema_version": RUN_COMPLETE_SCHEMA_V2,
        "task": task,
        "profile": profile,
        "seed": int(seed),
        "target_transitions": int(target_transitions),
        "actual_transitions": actual_transitions,
        "expected_iterations": expected_iterations,
        "actual_iterations": actual_iterations,
        "final_checkpoint": final_checkpoint,
        "algorithm": algorithm,
        "wandb_run_id": wandb_run_id,
        "wandb_project": wandb_project,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "source_commit": source_commit(),
        "resolved_config_sha256": resolved_config_sha256,
        "evaluations_expected": evaluations_expected(config),
        "evaluations_written": count_written_evaluations(Path(run_dir)),
        # AZ WP7: the failure evidence files a complete run must not need --
        # a nonzero count here is exactly what the gate refuses below.
        "evaluations_failed": count_failed_evaluations(Path(run_dir)),
        "clips_written": count_written_clips(Path(run_dir)),
    }


def write_completion_marker(run_dir: Path, marker: dict[str, Any]) -> Path:
    """The one writer for ``run_complete.json``."""
    marker_path = Path(run_dir) / "run_complete.json"
    history: list[dict[str, int | None]] = []
    if marker_path.exists():
        old = json.loads(marker_path.read_text(encoding="utf-8"))
        if old.get("schema_version") not in RUN_COMPLETE_SCHEMAS:
            raise ValueError("cannot extend an unknown run completion marker")
        history = list(old.get("target_history") or [])
        if not history:
            history.append(
                {
                    "target_transitions": old["target_transitions"],
                    "expected_iterations": old.get("expected_iterations"),
                    "actual_transitions": old.get("actual_transitions"),
                    "actual_iterations": old.get("actual_iterations"),
                }
            )
    target = {
        "target_transitions": marker["target_transitions"],
        "expected_iterations": marker.get("expected_iterations"),
        "actual_transitions": marker.get("actual_transitions"),
        "actual_iterations": marker.get("actual_iterations"),
    }
    if not history or history[-1] != target:
        history.append(target)
    marker["target_history"] = history
    marker_path.write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return marker_path


def expected_training_iterations(
    config: dict[str, Any], num_envs: int | None
) -> int | None:
    """The whole-rollout count implied by the configured transition target."""
    if num_envs is None:
        return None
    rollout_steps = int((config.get("training") or {}).get("rollout_steps", 0))
    if rollout_steps <= 0 or num_envs <= 0:
        return None
    total = int((config.get("training") or {}).get("total_transitions", 0))
    transitions_per_iteration = rollout_steps * num_envs
    return (total + transitions_per_iteration - 1) // transitions_per_iteration


def enforce_complete_run(
    run_dir: Path,
    config: dict[str, Any],
    runner: object,
    final: Path | None,
    *,
    stop_requested: bool,
    target_transitions: int,
    expected_iterations: int | None,
    task: str,
    profile: str | None,
    seed: int,
    algorithm: str,
    wandb_run_id: str | None,
    wandb_project: str,
    resolved_config_sha256: str | None,
) -> Path:
    """The fail-closed completion gate both trainers run (AZ WP2).

    A run that stopped early, was signalled down, never reported
    ``model_final.pt``, or wrote fewer evaluations than a full budget owes,
    exits 1 without a marker. Only an ordinary full-budget return writes one.
    """
    trainer = getattr(runner, "trainer", None)
    try:
        actual_transitions = int(getattr(trainer, "global_transitions"))
    except (AttributeError, TypeError, ValueError):
        actual_transitions = None
    try:
        actual_iterations = int(getattr(trainer, "iteration"))
    except (AttributeError, TypeError, ValueError):
        actual_iterations = None

    failures: list[str] = []
    if actual_transitions is None:
        failures.append("trainer.global_transitions is unavailable")
    elif actual_transitions < target_transitions:
        failures.append(
            f"transitions {actual_transitions} below target {target_transitions}"
        )
    if stop_requested or bool(getattr(runner, "_stop_requested", False)):
        failures.append("training stopped by signal")
    if final is None or Path(final).name != "model_final.pt":
        failures.append("runner did not report normal completion")

    if config.get("task_id") == "Unitree-Go2-Rough-G1Cmd-Depth":
        try:
            from scaldp.checkpoints.contracts import (
                depth_checkpoint_schemas,
                validate_base_checkpoint_payload,
            )
            from scaldp.checkpoints.io import (
                load_checkpoint,
            )

            if task != config["task_id"] or profile != config.get("algorithm_profile"):
                raise ValueError("completion task/profile does not match depth config")
            payload = (
                load_checkpoint(final, map_location="cpu") if final is not None else {}
            )
            identity = validate_base_checkpoint_payload(payload)
            schemas = depth_checkpoint_schemas(config)
            if (
                identity.format_version != 5
                or payload.get("metadata", {}).get("task_id") != task
            ):
                raise ValueError("final checkpoint is not for this depth task")
            if any(
                payload.get(key) != schemas[key]
                for key in ("observation_schema", "actor_normalizer_schema")
            ):
                raise ValueError(
                    "final checkpoint depth schema does not match completion config"
                )
            if (
                payload.get("score_architecture", {}).get("depth_encoder")
                != schemas["depth_encoder"]
            ):
                raise ValueError(
                    "final checkpoint depth architecture does not match completion config"
                )
        except (
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            KeyError,
            AttributeError,
        ) as error:
            failures.append(f"depth checkpoint identity invalid: {error}")

    marker = completion_marker(
        run_dir,
        config,
        algorithm=algorithm,
        task=task,
        profile=profile,
        seed=seed,
        target_transitions=target_transitions,
        actual_transitions=actual_transitions,
        expected_iterations=expected_iterations,
        actual_iterations=actual_iterations,
        final_checkpoint=str(final) if final is not None else "",
        wandb_run_id=wandb_run_id,
        wandb_project=wandb_project,
        resolved_config_sha256=resolved_config_sha256,
    )
    if marker["evaluations_written"] < marker["evaluations_expected"]:
        failures.append(
            f"evaluations written {marker['evaluations_written']} below the "
            f"{marker['evaluations_expected']} a full run owes"
        )
    if marker["evaluations_failed"]:
        failures.append(
            f"{marker['evaluations_failed']} evaluation attempt(s) failed and left "
            "evidence files; a complete run records none"
        )

    if failures:
        print("[trudi] required completion failed: " + "; ".join(failures), flush=True)
        raise SystemExit(1)

    return write_completion_marker(run_dir, marker)


__all__ = [
    "Any",
    "Path",
    "RUN_COMPLETE_SCHEMAS",
    "RUN_COMPLETE_SCHEMA_V2",
    "completion_marker",
    "count_failed_evaluations",
    "count_written_clips",
    "count_written_evaluations",
    "enforce_complete_run",
    "evaluations_expected",
    "expected_training_iterations",
    "json",
    "os",
    "source_commit",
    "write_completion_marker",
]
