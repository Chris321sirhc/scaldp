"""Scope: schedule functions; family-specific loops preserve their contracts; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
from scaldp.media.video import ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES
from scaldp.media.video import ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES
from typing import Any
from pathlib import Path
from scaldp.media.video import TRAINING_CURRENT_SIDECAR_SCHEMAS
from scaldp.training_eval.common import _phase_sentinel
from scaldp.media.video import action_matching_clip_disturbances_path
from scaldp.runs.action_matching_checkpoint import action_matching_clip_snapshot
from scaldp.runs.action_matching_checkpoint import action_matching_metadata
import json
import os
from scaldp.training_eval.publish import record_media_status
from scaldp.training_eval.common import release_cached_memory
from scaldp.training_eval.common import select_modal_terrain_tile
from scaldp.training_eval.monitor import select_training_current_terrain
from scaldp.runs.telemetry import set_logger_axes
import signal
from scaldp.training_eval.monitor import snapshot_monitor_current_occupancy
import subprocess
import sys
import torch

VIDEO_BURN_IN_EVALUATIONS = 0


def scheduled_video_evaluation_indices(
    total_transitions: int,
    rollout_steps: int,
    num_envs: int,
    evaluation_interval_transitions: int,
    max_iterations: int | None = None,
) -> tuple[int, ...]:
    """Return the evaluation indices that Base TruDi's loop can reach.

    The runner advances by one whole rollout, may overshoot ``total_transitions``,
    and advances only one pending evaluation per training iteration. Reproducing
    those details here keeps the launch guard conservative without constructing an
    environment.
    """
    if total_transitions < 0:
        raise ValueError("video schedule requires a non-negative budget")
    if rollout_steps <= 0 or num_envs <= 0:
        raise ValueError(
            "video schedule requires positive rollout steps and environments"
        )
    if evaluation_interval_transitions <= 0:
        raise ValueError("video schedule requires a positive evaluation interval")
    if total_transitions == 0:
        return ()
    transitions_per_iteration = rollout_steps * num_envs
    iterations = (
        total_transitions + transitions_per_iteration - 1
    ) // transitions_per_iteration
    if max_iterations is not None:
        iterations = min(iterations, max(0, max_iterations))
    global_transitions = 0
    next_evaluation = evaluation_interval_transitions
    indices: list[int] = []
    for _ in range(iterations):
        global_transitions += transitions_per_iteration
        if global_transitions >= next_evaluation:
            indices.append(global_transitions // evaluation_interval_transitions)
            next_evaluation += evaluation_interval_transitions
    return tuple(indices)


def assert_video_schedule(
    *,
    total_transitions: int,
    rollout_steps: int,
    num_envs: int,
    evaluation_interval_transitions: int,
    video_every_n_evaluations: int,
    max_iterations: int | None = None,
) -> tuple[int, ...]:
    """Fail before environment construction when enabled video cannot fire."""
    if video_every_n_evaluations < 0:
        raise ValueError("video interval must be a non-negative integer")
    indices = scheduled_video_evaluation_indices(
        total_transitions=total_transitions,
        rollout_steps=rollout_steps,
        num_envs=num_envs,
        evaluation_interval_transitions=evaluation_interval_transitions,
        max_iterations=max_iterations,
    )
    if video_every_n_evaluations > 0 and not any(
        index % video_every_n_evaluations == 0
        for index in indices
        if index > VIDEO_BURN_IN_EVALUATIONS
    ):
        raise RuntimeError(
            "video schedule cannot produce a clip: "
            f"evaluation iteration count={len(indices)}, "
            f"video interval={video_every_n_evaluations}, "
            f"video burn-in={VIDEO_BURN_IN_EVALUATIONS} evaluation iterations, "
            f"scheduled evaluation indices={indices}"
        )
    return indices


def assert_video_artifact(run_dir: Path, video_every_n_evaluations: int) -> None:
    """Require a recorded clip after a successful enabled Base TruDi run."""
    if video_every_n_evaluations == 0:
        return
    if video_every_n_evaluations < 0:
        raise ValueError("video interval must be a non-negative integer")
    clips = tuple((run_dir / "videos").glob("clip_*.mp4"))
    if not clips:
        raise RuntimeError(
            f"video artifact missing: effective video interval={video_every_n_evaluations}; "
            f"expected {run_dir / 'videos' / 'clip_*.mp4'}"
        )
    for clip in clips:
        metadata_path = clip.with_suffix(".metadata.json")
        if not metadata_path.is_file():
            raise RuntimeError(
                f"training-current clip metadata missing: expected {metadata_path}"
            )
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"training-current clip metadata unreadable: {metadata_path}"
            ) from error
        # v1 is every clip recorded before the 2026-09-06 logging policy; v2 adds
        # declarations without changing any v1 field, so both verify identically.
        schema_version = (
            metadata.get("schema_version") if isinstance(metadata, dict) else None
        )
        required = {
            "role": "training-current",
            "curriculum_updates_disabled": True,
            "selected_pair_occupied_in_live_snapshot": True,
        }
        if schema_version not in TRAINING_CURRENT_SIDECAR_SCHEMAS or any(
            metadata.get(key) != value for key, value in required.items()
        ):
            raise RuntimeError(
                f"deployment clip metadata contract invalid: {metadata_path}"
            )
        selected = metadata.get("selected_terrain")
        if (
            not isinstance(selected, dict)
            or not isinstance(selected.get("row"), int)
            or not isinstance(selected.get("column"), int)
        ):
            raise RuntimeError(
                f"deployment clip metadata selection invalid: {metadata_path}"
            )
        occupancy = metadata.get("source_occupancy")
        if (
            not isinstance(occupancy, list)
            or len(occupancy) != 10
            or any(not isinstance(row, list) or len(row) != 20 for row in occupancy)
            or not metadata.get("selection_rule")
            or not 0 <= selected["row"] < 10
            or not 0 <= selected["column"] < 20
            or int(occupancy[selected["row"]][selected["column"]]) <= 0
            or int(metadata.get("live_count_selected_pair", 0))
            != int(occupancy[selected["row"]][selected["column"]])
        ):
            raise RuntimeError(
                f"deployment clip metadata source invalid: {metadata_path}"
            )


def base_record_clip(self) -> Path | None:
    clean = self._record_clip_variant(perturbed=False)
    if self.config.get("logging", {}).get("clip", {}).get("perturbed", False):
        self._record_clip_variant(perturbed=True)
    return clean


def base_record_clip_variant(self, *, perturbed: bool) -> Path | None:
    """Record a deployment-sampler clip for the current policy and log it.

    Recording failures must not end a multi-hour training run, so they are
    reported and skipped rather than raised.
    """
    from scaldp.media.video import record_deployment_clip

    set_logger_axes(self.logger, self.trainer)
    variant = "perturbed" if perturbed else "clean"
    suffix = "_perturbed" if perturbed else ""
    output = (
        self.log_dir / "videos" / f"clip{suffix}_{self.trainer.global_transitions}.mp4"
    )
    release_cached_memory()
    try:
        try:
            source_snapshot = snapshot_monitor_current_occupancy(self.env)
            selected_terrain = select_training_current_terrain(source_snapshot)
        except RuntimeError:
            # Generatorless compatibility tasks have no live terrain grid. They retain
            # the old diagnostic hook; G1 training always supplies the snapshot.
            underlying = self.env
            has_terrain = False
            seen: set[int] = set()
            while underlying is not None and id(underlying) not in seen:
                has_terrain = has_terrain or (
                    hasattr(underlying, "scene")
                    and hasattr(underlying.scene, "terrain")
                )
                seen.add(id(underlying))
                underlying = getattr(underlying, "env", None) or getattr(
                    underlying, "unwrapped", None
                )
            if has_terrain:
                raise
            source_snapshot = None
            selected_terrain = None
        record_deployment_clip(
            self.trainer,
            self.config,
            self.env.device,
            output,
            seconds=self.video_seconds,
            fps=self.config.get("logging", {}).get("clip", {}).get("fps", 30),
            curriculum=True,
            difficulty=None,
            # P9's pattern, carried to the clip path: the runner carries the
            # task's declared contract and terrain policy. G1 runners predate
            # those attributes and fall back to the G1 values the clip path
            # always assumed; a runner built without __init__ (the test stubs)
            # behaves exactly as before.
            expected_contract=getattr(self, "_expected_contract", None),
            expected_step_dt=getattr(self, "_expected_step_dt", None),
            fix_terrain=getattr(self, "_fix_evaluation_terrain", True),
            training_transition=int(self.trainer.global_transitions),
            source_snapshot=source_snapshot,
            selected_terrain=selected_terrain,
            # Sidecar v2 join key: clips become traceable to their wandb run.
            # getattr, not attribute access: test stubs build runners without
            # going through __init__ and carry SimpleNamespace loggers.
            wandb_run_id=getattr(self.logger, "run_id", None),
            perturbed=perturbed,
        )
    except Exception as error:  # noqa: BLE001 - training continues without the clip
        print(
            f"[trudi] clip recording failed at {self.trainer.global_transitions}: {error}",
            flush=True,
        )
        self._record_media_status(
            written=False,
            step=self.trainer.global_transitions,
            reason=str(error),
            variant=variant,
        )
        return None
    # S-T-LOG-MEDIA-STATUS: the clip's status reaches W&B as scalars, not only
    # as the sidecar metadata.json. log_video can still fail (encode, upload),
    # so the same accounting wraps it; the last failure's reason rides the
    # run's config note, because W&B scalars carry no strings.
    set_logger_axes(self.logger, self.trainer)
    try:
        self.logger.log_video(
            output,
            step=self.trainer.global_transitions,
            **({"key": "media/clip_perturbed"} if perturbed else {}),
        )
    except Exception as error:
        self._record_media_status(
            written=False,
            step=self.trainer.global_transitions,
            reason=str(error),
            variant=variant,
        )
        return None
    self._record_media_status(
        written=True, step=self.trainer.global_transitions, variant=variant
    )
    print(f"[trudi] clip: {output}", flush=True)
    return output


def base_record_media_status(
    self, *, written: bool, step: int, reason: str | None = None, variant: str = "clean"
) -> None:
    """Publish media/clip_* counters; the shared implementation (AZ WP4).

    getattr-guarded because test stubs build runners without __init__; the
    state dict stays on the runner, the emission lives in trudi/eval_publish.py.
    """
    set_logger_axes(self.logger, self.trainer)
    self._media_status = record_media_status(
        self.logger,
        getattr(self, "_media_status", None),
        written=written,
        step=step,
        reason=reason,
        variant=variant,
    )


def base_record_qualitative_clip(
    self,
    profile: str,
    row: int,
    column: int,
    output: Path,
    *,
    command: tuple[float, float, float] = (0.5, 0.0, 0.0),
    environment_seed: int | None = None,
    seconds: float = 10.0,
) -> dict[str, Any]:
    """Record explicit clean/stress media without touching fixed evaluation."""
    from scaldp.media.video import record_qualitative_clip

    result = record_qualitative_clip(
        self.trainer,
        self.config,
        self.env.device,
        output,
        profile=profile,
        row=row,
        column=column,
        command=command,
        environment_seed=environment_seed,
        seconds=seconds,
    )
    if self.logger.enabled:
        set_logger_axes(self.logger, self.trainer)
        self.logger.log_qualitative_video(
            result["path"], profile=profile, step=int(self.trainer.global_transitions)
        )
    return result


CLIP_WORKER_TIMEOUT_SECONDS = 180


CLIP_WORKER = "scripts/record_trudi_action_matching_clip.py"


def action_matching_record_clip(self, checkpoint: Path | None) -> Path | None:
    with _phase_sentinel("clip_recording", self.trainer.global_transitions):
        return self._record_clip(checkpoint)


def action_matching_clip_status(
    self,
    output: Path,
    checkpoint: Path | None,
    *,
    status: str,
    reason: str,
    returncode: int | None = None,
    error: str | None = None,
    selected_tile: dict[str, int] | None = None,
    disturbances: dict[str, Any] | None = None,
) -> None:
    # v2 adds the disturbance record. `disturbances` is the event manifest the worker
    # resolved, None until a worker has built its environment; the two lists name the
    # clean-qualitative set the clip runs without and with.
    payload: dict[str, Any] = {
        "schema_version": "trudi-action-matching-clip-status/v2",
        "step": int(self.trainer.global_transitions),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "output": str(output),
        "status": status,
        "reason": reason,
        "returncode": returncode,
        "signal": -returncode if returncode is not None and returncode < 0 else None,
        "timeout_seconds": CLIP_WORKER_TIMEOUT_SECONDS,
        # AZ WP5: the sidecar names the W&B run that carries the clip,
        # matching the Base lane's metadata sidecar join key.
        "wandb_run_id": getattr(self.logger, "run_id", None),
        "disturbances": disturbances,
        "variant": getattr(self, "_clip_variant", "clean"),
        "removed_disturbances": []
        if getattr(self, "_clip_variant", "clean") == "perturbed"
        else list(ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES),
        "retained_disturbances": list(
            ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES
            + ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES
            if getattr(self, "_clip_variant", "clean") == "perturbed"
            else ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES
        ),
    }
    if selected_tile is not None:
        payload["selected_tile"] = dict(selected_tile)
        payload.update(
            terrain_row=selected_tile["row"],
            terrain_column=selected_tile["column"],
            terrain_count=selected_tile["count"],
            terrain_total=selected_tile["total"],
        )
    if error is not None:
        payload["error"] = error
    status_path = output.with_suffix(".status.json")
    temporary = status_path.with_suffix(status_path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, status_path)
    except OSError as status_error:
        print(f"[action-matching] clip status write failed: {status_error}", flush=True)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            print(
                f"[action-matching] clip status cleanup failed: {cleanup_error}",
                flush=True,
            )


def action_matching_terminate_clip_worker(process: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except OSError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        process.wait()


def action_matching_remove_clip_outputs(output: Path) -> list[str]:
    partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    errors: list[str] = []
    for path in (output, partial):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            message = f"{path}: {error}"
            errors.append(message)
            print(f"[action-matching] clip cleanup failed: {message}", flush=True)
    return errors


def action_matching_consume_clip_disturbances(output: Path) -> dict[str, Any] | None:
    """Read and delete the disturbance record the clip worker left behind.

    The worker records into the partial path, and the clip helper in `trudi.media.video`
    writes its record beside the path it is handed. The manifest moves into the
    status sidecar, so the separate file does not outlive this call.
    """
    partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    path = action_matching_clip_disturbances_path(partial)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        print(
            f"[action-matching] clip disturbance record unreadable: {error}", flush=True
        )
        record = None
    try:
        path.unlink()
    except OSError as error:
        print(
            f"[action-matching] clip disturbance record cleanup failed: {error}",
            flush=True,
        )
    return record.get("disturbances") if isinstance(record, dict) else None


def action_matching_record_media_status(
    self, *, written: bool, reason: str | None = None
) -> None:
    """AZ WP5: the Base lane's media/clip_* accounting, shared publisher.

    Every clip attempt -- skipped, failed, or written -- bumps the
    cumulative counters at the current step, and a failure's reason rides
    the media_clip_last_error config note (scalars carry no strings).
    """
    set_logger_axes(self.logger, self.trainer)
    self._media_status = record_media_status(
        self.logger,
        getattr(self, "_media_status", None),
        written=written,
        step=self.trainer.global_transitions,
        reason=reason,
        variant=getattr(self, "_clip_variant", "clean"),
    )


def action_matching_record_clip_impl(self, checkpoint: Path | None) -> Path | None:
    self._clip_variant = "clean"
    clean = self._record_clip_variant(checkpoint)
    if self.config.get("logging", {}).get("clip", {}).get("perturbed", False):
        self._clip_variant = "perturbed"
        try:
            self._record_clip_variant(checkpoint)
        finally:
            self._clip_variant = "clean"
    return clean


def action_matching_clip_output(self) -> Path:
    suffix = (
        "_perturbed" if getattr(self, "_clip_variant", "clean") == "perturbed" else ""
    )
    return (
        self.log_dir / "videos" / f"clip{suffix}_{self.trainer.global_transitions}.mp4"
    )


def action_matching_record_clip_variant(self, checkpoint: Path | None) -> Path | None:
    """Record a deployment-sampler clip without querying labels or teachers."""
    set_logger_axes(self.logger, self.trainer)
    if not self.logger.enabled:
        return None
    # Retain the original checkpoint path for lightweight/legacy runner
    # adapters that do not expose the live action contract or actor stack.
    if not hasattr(self, "action_contract"):
        if checkpoint is None or not checkpoint.is_file():
            output = self._clip_output()
            output.parent.mkdir(parents=True, exist_ok=True)
            self._clip_status(
                output, checkpoint, status="skipped", reason="missing_checkpoint"
            )
            self._record_media_status(written=False, reason="missing_checkpoint")
            return None
        return self._record_clip_from_snapshot(checkpoint, checkpoint)
    output = self._clip_output()
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path = output.with_suffix(".snapshot.pt")
    metadata = action_matching_metadata(
        self.config,
        self.repo_root,
        action_contract=self.action_contract,
        families=self.families,
    )
    snapshot = action_matching_clip_snapshot(
        self.trainer,
        self.config,
        metadata,
        self.trainer.global_transitions,
    )
    try:
        torch.save(snapshot, snapshot_path)
        return self._record_clip_from_snapshot(checkpoint, snapshot_path)
    finally:
        try:
            snapshot_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            print(
                f"[action-matching] clip snapshot cleanup failed: {error}", flush=True
            )


def action_matching_record_clip_from_snapshot(
    self, checkpoint: Path | None, snapshot_path: Path
) -> Path | None:
    set_logger_axes(self.logger, self.trainer)
    release_cached_memory()
    output = self._clip_output()
    output.parent.mkdir(parents=True, exist_ok=True)
    cleanup_errors = self._remove_clip_outputs(output)
    cleanup_error = "; ".join(cleanup_errors) if cleanup_errors else None
    # A record left by an earlier attempt at this step must not reach this sidecar.
    self._consume_clip_disturbances(output)
    occupancy_snapshot = snapshot_monitor_current_occupancy(
        self.env, grid_rows=10, grid_columns=20
    )
    selected_tile = select_modal_terrain_tile(occupancy_snapshot["occupancy"])
    worker = self.repo_root / CLIP_WORKER
    command = [
        sys.executable,
        "-u",
        str(worker),
        "--checkpoint",
        str(snapshot_path),
        "--output",
        str(output),
        "--device",
        str(self.env.device),
        "--seconds",
        str(self.video_seconds),
        "--fps",
        str(self.config.get("logging", {}).get("clip", {}).get("fps", 30)),
        "--expected-transitions",
        str(self.trainer.global_transitions),
        "--terrain-row",
        str(selected_tile["row"]),
        "--terrain-column",
        str(selected_tile["column"]),
        "--terrain-count",
        str(selected_tile["count"]),
        "--terrain-total",
        str(selected_tile["total"]),
    ]
    if getattr(self, "_clip_variant", "clean") == "perturbed":
        command.append("--perturbed")
    print(
        f"[action-matching] clip worker start step={self.trainer.global_transitions} "
        f"checkpoint={snapshot_path}",
        flush=True,
    )
    self._clip_status(
        output,
        checkpoint,
        status="running",
        reason="worker_started",
        error=cleanup_error,
        selected_tile=selected_tile,
    )
    try:
        process = subprocess.Popen(command, start_new_session=True)
    except OSError as error:
        print(
            f"[action-matching] clip worker result step={self.trainer.global_transitions} "
            f"status=failed reason=spawn_error error={error}",
            flush=True,
        )
        self._clip_status(
            output,
            checkpoint,
            status="failed",
            reason="spawn_error",
            error="; ".join(filter(None, (cleanup_error, str(error)))),
            selected_tile=selected_tile,
        )
        self._record_media_status(written=False, reason=f"spawn_error: {error}")
        return None
    try:
        returncode = process.wait(timeout=CLIP_WORKER_TIMEOUT_SECONDS)
        reason = "child_exit" if returncode else "completed"
    except subprocess.TimeoutExpired:
        self._terminate_clip_worker(process)
        disturbances = self._consume_clip_disturbances(output)
        cleanup_errors.extend(self._remove_clip_outputs(output))
        print(
            f"[action-matching] clip worker result step={self.trainer.global_transitions} "
            "status=failed reason=timeout",
            flush=True,
        )
        self._clip_status(
            output,
            checkpoint,
            status="failed",
            reason="timeout",
            error="; ".join(cleanup_errors) if cleanup_errors else None,
            selected_tile=selected_tile,
            disturbances=disturbances,
        )
        self._record_media_status(written=False, reason="timeout")
        return None
    disturbances = self._consume_clip_disturbances(output)
    if returncode != 0:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            pass
        cleanup_errors.extend(self._remove_clip_outputs(output))
        print(
            f"[action-matching] clip worker result step={self.trainer.global_transitions} "
            f"status=failed reason={reason} returncode={returncode}",
            flush=True,
        )
        self._clip_status(
            output,
            checkpoint,
            status="failed",
            reason=reason,
            returncode=returncode,
            error="; ".join(cleanup_errors) if cleanup_errors else None,
            selected_tile=selected_tile,
            disturbances=disturbances,
        )
        self._record_media_status(
            written=False, reason=f"{reason} returncode={returncode}"
        )
        return None
    if not output.is_file():
        cleanup_errors.extend(self._remove_clip_outputs(output))
        print(
            f"[action-matching] clip worker result step={self.trainer.global_transitions} "
            "status=failed reason=missing_output returncode=0",
            flush=True,
        )
        self._clip_status(
            output,
            checkpoint,
            status="failed",
            reason="missing_output",
            returncode=0,
            error="; ".join(cleanup_errors) if cleanup_errors else None,
            selected_tile=selected_tile,
            disturbances=disturbances,
        )
        self._record_media_status(written=False, reason="missing_output")
        return None
    print(
        f"[action-matching] clip worker result step={self.trainer.global_transitions} "
        "status=success returncode=0",
        flush=True,
    )
    print("[action-matching] W&B log begin", flush=True)
    try:
        set_logger_axes(self.logger, self.trainer)
        self.logger.log_video(
            output,
            step=self.trainer.global_transitions,
            **(
                {"key": "media/clip_perturbed"}
                if getattr(self, "_clip_variant", "clean") == "perturbed"
                else {}
            ),
        )
    except Exception as error:  # noqa: BLE001 - optional media must not block training
        print(f"[action-matching] W&B log end status=failed error={error}", flush=True)
        self._clip_status(
            output,
            checkpoint,
            status="failed",
            reason="wandb_error",
            returncode=0,
            error="; ".join(filter(None, (cleanup_error, str(error)))),
            selected_tile=selected_tile,
            disturbances=disturbances,
        )
        self._record_media_status(written=False, reason=f"wandb_error: {error}")
        return None
    print("[action-matching] W&B log end status=success", flush=True)
    self._clip_status(
        output,
        checkpoint,
        status="success",
        reason="completed",
        returncode=0,
        error=cleanup_error,
        selected_tile=selected_tile,
        disturbances=disturbances,
    )
    self._record_media_status(written=True)
    return output


def multihead_record_clip(self) -> Path | None:
    """Record an oracle-routed deployment clip. Failures never end a run."""
    if not self.logger.enabled:
        return None
    from scaldp.media.video import record_student_clip

    output = self.log_dir / "videos" / f"clip_{self.trainer.global_transitions}.mp4"
    release_cached_memory()
    try:
        record_student_clip(
            self.trainer,
            self.config,
            self.env.device,
            output,
            seconds=self.video_seconds,
        )
    except Exception as error:  # noqa: BLE001 - training continues without the clip
        print(
            f"[student] clip recording failed at {self.trainer.global_transitions}: {error}",
            flush=True,
        )
        return None
    self.logger.log_video(output, step=self.trainer.global_transitions)
    print(f"[student] clip: {output}", flush=True)
    return output


__all__ = [
    "CLIP_WORKER",
    "CLIP_WORKER_TIMEOUT_SECONDS",
    "VIDEO_BURN_IN_EVALUATIONS",
    "action_matching_clip_output",
    "action_matching_clip_status",
    "action_matching_consume_clip_disturbances",
    "action_matching_record_clip",
    "action_matching_record_clip_impl",
    "action_matching_record_clip_from_snapshot",
    "action_matching_record_clip_variant",
    "action_matching_record_media_status",
    "action_matching_remove_clip_outputs",
    "action_matching_terminate_clip_worker",
    "action_matching_record_clip",
    "assert_video_artifact",
    "assert_video_schedule",
    "multihead_record_clip",
    "base_record_clip_variant",
    "base_record_media_status",
    "base_record_clip",
    "base_record_qualitative_clip",
    "scheduled_video_evaluation_indices",
]
