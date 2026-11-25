"""Scope: telemetry records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import deque
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from scaldp.supervision.teacher_stats import TeacherActionStats

# Logging-authority namespace routing (docs/current/logging-authority.md). Keys in
# these families are meaning-sensitive diagnostic evidence, not update health, and
# a new-run chart must never put them beside gate series. The router keeps the
# exact key names and only chooses the namespace.
# `guided_kd/` is Candidate A (H-E21): the KD term, gate-G telemetry and the
# gradient split all depend on the teacher, delta, sigma_E and lambda, so they are
# meaning-sensitive by construction.
# `eta_bound/` is the H-E47 eta clamp (hub ADR 2026-09-30): how often it fires
# depends on the configured bound, so it sits beside `guided_kd/eta_*_live`.
DIAGNOSTIC_KEY_PREFIXES = ("env/", "curriculum_audit/", "guided_kd/", "eta_bound/")
DIAGNOSTIC_KEYS = frozenset(
    {"critic_truncation_mask_fraction", "critic_truncation_mask_enabled"}
)


def split_metric_namespaces(
    metrics: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split raw update metrics into algorithm and diagnostic groups.

    The engine and runner return algorithm health except the
    environment fan-out (`env/Episode_Reward/*`, `env/Metrics/*`, terminations), the
    curriculum audit (`curriculum_audit/*`), and the two named truncation-mask
    diagnostics. The public emitter maps both groups to their v2 namespaces.
    """
    train: dict[str, Any] = {}
    diag: dict[str, Any] = {}
    for key, value in metrics.items():
        if key.startswith(DIAGNOSTIC_KEY_PREFIXES) or key in DIAGNOSTIC_KEYS:
            diag[key] = value
        else:
            train[key] = value
    return train, diag


def finished_episode_metrics(
    owner: Any, returns: Sequence[float], lengths: Sequence[float]
) -> dict[str, float]:
    """Task return and length of the same last N finished episodes.

    Lazy construction also supports lightweight runner fixtures. Like rsl_rl's
    buffers, this history is process-local and is not checkpoint state. A trainer
    support restart does not replace the runner or clear these paired samples.
    """
    window = (
        (owner.config.get("logging") or {})
        .get("train", {})
        .get("return_window_episodes", 100)
    )
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ValueError(
            "logging.train.return_window_episodes must be a positive integer"
        )
    if len(returns) != len(lengths):
        raise ValueError("finished returns and lengths must describe the same episodes")
    history: deque[tuple[float, float]] | None = getattr(
        owner, "_finished_episode_history", None
    )
    if history is None or history.maxlen != window:
        history = deque(() if history is None else history, maxlen=window)
        owner._finished_episode_history = history
    history.extend(zip(returns, lengths, strict=True))
    if not history:
        return {}
    return {
        "rolling_task_return_mean": sum(value for value, _ in history) / len(history),
        "rolling_episode_length_mean": sum(length for _, length in history)
        / len(history),
    }


def live_actor_metrics(actor: Any) -> dict[str, float]:
    """Read the current actor's eta without KD snapshots, guards or RNG draws."""
    if (
        actor is None
        or not hasattr(actor, "schedule_snapshot")
        or not actor.architecture_manifest().get("kind") == "diffusion"
    ):
        # Older lightweight runner fixtures have only action/value stubs.
        return {}
    import torch

    with torch.no_grad():
        snapshot = actor.schedule_snapshot()
        eta = snapshot.eta
        return {
            "eta_min": float(eta.min()),
            "eta_max": float(eta.max()),
            "a_min": float((1.0 - eta / snapshot.prior_variance).min()),
        }


_TEACHER_UPDATE_KEYS = frozenset(
    {
        "task_reward_mean",
        "shaped_reward_mean",
        "matching_reward_mean",
        "task_episode_return_mean",
        "distance_mean",
        "distance_p50",
        "distance_p95",
        "distance_max",
        "distance_delta",
        "matching_penalty_mean",
        "matching_penalty_p50",
        "matching_penalty_p95",
        "matching_penalty_max",
        "lambda_value",
        "dt",
        "teacher_raw_max_abs",
        "teacher_raw_mean_abs",
        "teacher_raw_fraction_outside_support",
        "teacher_raw_fraction_coordinates_outside_support",
        "teacher_raw_fraction_envs_outside_support",
        "projection_delta_mean",
        "student_saturation_fraction",
        "action_support_unit_box",
        "action_support_mean_diameter",
        "teacher_queries",
        "teacher_query_seconds",
        "teacher_query_seconds_per_step",
    }
)


def public_update_key(key: str, *, student: bool = False) -> str | None:
    """One v2 destination per raw update key; internal keys remain untouched."""
    if key in {"iteration", "transitions"}:
        return key
    if key.startswith("eta_bound/"):
        return f"trudi/{key}"
    if key.startswith("teacher/"):
        return f"trudi/{key}"
    if key == "rolling_task_return_mean":
        return "Train/mean_reward"
    if key == "rolling_episode_length_mean":
        return "Train/mean_episode_length"
    if key == "episode_return_mean":
        return "trudi/teacher/shaped_return_mean" if student else None
    if key in {
        "episode_length_mean",
        "update_seconds",
        "step_seconds",
        "transitions_per_second",
    }:
        return None  # replaced by the rolling length or the standard Perf timers
    if key.startswith("env/"):
        return key[4:]
    if (
        key.startswith("curriculum_audit/")
        or key.startswith(("diag_value_", "diag_action_grad_"))
        or key in DIAGNOSTIC_KEYS
    ):
        return f"trudi/diag/{key}"
    if key.startswith("guided_kd/"):
        suffix = key[len("guided_kd/") :]
        if suffix in {"eta_min_live", "eta_max_live", "a_min_live"}:
            return None  # pre-update KD samples are not the current actor's L1 eta
        if suffix == "lambda":
            return "trudi/teacher/lambda_value"
        if suffix == "route/valid_fraction":
            return "trudi/teacher/oracle/valid_fraction"
        if suffix.startswith("route/share/"):
            return f"trudi/teacher/oracle/share_{suffix[len('route/share/') :]}"
        for field in ("teacher_projection_rate", "teacher_outside_box_rate"):
            prefix = f"{field}/family/"
            if suffix.startswith(prefix):
                return f"trudi/teacher/family/{suffix[len(prefix) :]}/guided_kd/{field}"
        for field in ("active_rows", "ell_a_active_mean", "kl_active_mean"):
            prefix = f"{field}/"
            if suffix.startswith(prefix):
                return f"trudi/teacher/family/{suffix[len(prefix) :]}/guided_kd/{field}"
        return f"trudi/teacher/guided_kd/{suffix}"
    if student and (
        key in _TEACHER_UPDATE_KEYS or key.startswith(("oracle/", "family/"))
    ):
        return f"trudi/teacher/{key}"
    return f"trudi/{key}"


def public_update_metrics(
    metrics: dict[str, Any],
    *,
    student: bool,
    learning_seconds: float,
    rollout_transitions: int,
    guided_kd_enabled: bool = True,
) -> dict[str, Any]:
    """Map the real update at the logger boundary, without mutating stdout data."""
    payload = {}
    for key, value in metrics.items():
        if (
            not student
            and not guided_kd_enabled
            and key.startswith(("guided_kd/", "teacher/"))
        ):
            continue  # zero-lambda arms publish L0/L1 only; raw engine diagnostics remain intact
        destination = public_update_key(key, student=student)
        if destination is not None:
            if destination in payload:
                raise ValueError(f"multiple raw metrics map to {destination}")
            payload[destination] = value
    elapsed = float(metrics["seconds"])
    payload.update(
        {
            "Perf/total_fps": rollout_transitions / elapsed if elapsed > 0 else 0.0,
            "Perf/collection_time": max(0.0, elapsed - learning_seconds),
            "Perf/learning_time": learning_seconds,
        }
    )
    return payload


def set_logger_axes(logger: Any, trainer: Any) -> None:
    """Bind a logger to the actual learner clocks, including standalone events."""
    setter = getattr(logger, "set_axes", None)
    if callable(setter) and hasattr(trainer, "global_transitions"):
        setter(
            iteration=int(getattr(trainer, "iteration", 0)),
            transitions=int(trainer.global_transitions),
        )


# "What gates a verdict" (docs/current/logging-authority.md): the fixed-protocol
# fields a verdict reads, and the completeness fields it is read beside. None of
# them may go missing from a canonical evaluation report, and the task-conditional
# trio is None when the task cannot measure it -- never zero.
GATE_METRIC_FIELDS = (
    "return_mean",
    "return_std",
    "episode_length_mean",
    "terminated_fraction",
    "velocity_tracking_error_mean",
    "velocity_tracking_error_yaw_mean",
    "fall_rate",
)
COMPLETENESS_FIELDS = ("episodes", "transitions")
TASK_CONDITIONAL_FIELDS = (
    "velocity_tracking_error_mean",
    "velocity_tracking_error_yaw_mean",
    "fall_rate",
)
# In the comparability table but not every task/report measures it: the gate
# view returns one of these only when the report carries it. Absent stays
# absent -- never zero, never a filled-in placeholder (AZ WP6).
OPTIONAL_GATE_FIELDS = ("episode_length_max",)


def evaluation_gate_view(
    report: dict[str, Any], *, twist_metrics_available: bool
) -> dict[str, Any]:
    """Validate one canonical evaluation report against the authority's gate set.

    Returns the gate and completeness fields for the ratified ``eval/`` namespace.
    A missing field raises instead of charting a hole, and a task-conditional field
    may be ``None`` only when the task genuinely cannot measure it. This is the
    never-substitute, never-fake-zero rule in code.
    """
    view: dict[str, Any] = {}
    for field in (*GATE_METRIC_FIELDS, *COMPLETENESS_FIELDS):
        if field not in report:
            raise RuntimeError(
                f"canonical evaluation report is missing gate field {field!r}; the "
                "authority forbids substituting or omitting a gate metric"
            )
        value = report[field]
        if value is None:
            if field not in TASK_CONDITIONAL_FIELDS or twist_metrics_available:
                raise RuntimeError(
                    f"gate field {field!r} is None but the task contract measures it; "
                    "unavailable fields must carry their reason, not silence"
                )
        elif not isinstance(value, (int, float)) or isinstance(value, bool):
            raise RuntimeError(f"gate field {field!r} is not a scalar: {value!r}")
        view[field] = value
    for field in OPTIONAL_GATE_FIELDS:
        # Present means charted; absent means the report does not measure it.
        # A None is absence, not a measurement, and is left out for the same
        # reason the gate set refuses fake zeros.
        value = report.get(field)
        if value is None:
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise RuntimeError(f"gate field {field!r} is not a scalar: {value!r}")
        view[field] = value
    return view


def _fallback_group(config: dict[str, Any]) -> str:
    """The §4.5 group for a caller that set neither group nor WANDB_RUN_GROUP.

    Rendered by the kit_naming twin (H-E31). The historical fallback -- the bare
    task id -- survives only for a task id the twin has no robot rule for, so an
    exotic task degrades to the pre-convention behaviour instead of failing a
    training run at logger construction.
    """
    from scaldp.runs import naming as kit_naming  # noqa: PLC0415

    task_id = config.get("task_id", "")
    try:
        return kit_naming.wandb_fields(
            task_id, algo=config.get("run_algorithm"),
            terrain=kit_naming.recipe_terrain(config),
        )[
            "group"
        ]
    except kit_naming.UnknownRobotError:
        return task_id


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_provenance(
    run_dir: str | Path,
    config_path: str | Path | None,
    *,
    resolved_config: dict[str, Any] | None = None,
    entry_point: str | None = None,
) -> dict[str, Any]:
    """The provenance block the logging authority asks every run to record.

    LA cadence: "Each run records and preserves the W&B id, cluster job id,
    resolved configuration and hash, source commit, output root". The W&B id
    itself lives on the logger; everything environment-shaped is collected here.
    A value the environment does not carry is ``null`` -- never guessed, never
    defaulted to a placeholder that could pass for evidence.

    ``resolved_config_sha256`` hashes the ``config_path`` file when one is given
    (the trainers' ``resolved_config.yaml``, verifiable on disk after copy-back);
    otherwise the canonical JSON of ``resolved_config`` (the evaluators' config,
    which exists only as the checkpoint payload's dict).
    """
    source_commit = os.environ.get("SCALDP_WORKING_COMMIT") or os.environ.get(
        "SCALDP_COMMIT"
    )
    config_sha: str | None = None
    if config_path is not None and Path(config_path).is_file():
        config_sha = _sha256_file(Path(config_path))
    elif resolved_config is not None:
        canonical = json.dumps(resolved_config, sort_keys=True, default=str)
        config_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "source_commit": source_commit,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "site": os.environ.get("RUN_SITE"),
        "campaign": os.environ.get("RUN_CAMPAIGN") or os.environ.get("CAMPAIGN"),
        "run_dir": str(run_dir),
        "resolved_config_sha256": config_sha,
        "entry_point": entry_point or Path(sys.argv[0]).name,
    }


def write_provenance(destination: str | Path, provenance: dict[str, Any]) -> Path:
    """Write the provenance block beside the run's records.

    Written even when W&B capture is disabled: the disk copy is the one that
    survives a run that never opened a logger, and it is what copy-back keeps.
    """
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


class RunLogger:
    """Offline-first wandb capture for C-TruDi training.

    A supplied run directory retains metric rows even with W&B disabled.
    Instances without a run directory stay inert when disabled. Runs default to ``WANDB_MODE=offline``; upload the captured
    metrics and clips afterwards with ``make -C containers wandb-sync``.
    """

    def __init__(
        self,
        enabled: bool,
        *,
        project: str,
        run_name: str,
        config: dict[str, Any],
        log_root: Path,
        group: str | None = None,
        job_type: str | None = None,
        tags: Sequence[str] | None = None,
        resume_id: str | None = None,
        run_dir: Path | None = None,
    ) -> None:
        self.enabled = enabled
        self._mirror_path = None
        if run_dir is not None:
            from scaldp.runs.logging import stamp_logging

            stamp_logging(run_dir, config["logging"])
            self._mirror_path = Path(run_dir) / "metrics.jsonl"
        self.run = None
        self._axes: dict[str, int] | None = None
        if not enabled:
            return
        # The sim image pins WANDB_MODE=disabled, and a disabled init mints a stub id
        # that no wandb store holds (observed 2026-08-29: a run resumed one id while
        # its own checkpoint carried another). An enabled logger that would silently
        # produce an untraceable run is the traceability hole this scheme exists to
        # close, so refuse it loudly instead.
        mode = os.environ.get("WANDB_MODE", "offline")
        if mode == "disabled":
            raise RuntimeError(
                "logging is enabled but WANDB_MODE=disabled (the container image pins "
                "it), so the run would get a stub id and no store would hold its "
                "metrics. Set WANDB_MODE=offline or online."
            )
        import wandb

        os.environ.setdefault("WANDB_MODE", "offline")
        log_root.mkdir(parents=True, exist_ok=True)
        self._wandb = wandb
        # Group, job type and tags are what stay legible when the wandb run list
        # truncates the name. Resolution order is caller, then environment, then
        # the §4.5 group rule rendered by the kit_naming twin (H-E31). The
        # historical fallback -- the bare task id, which is what every run before
        # 2026-08-20 was grouped by -- survives only for a task id the twin has
        # no robot rule for, so an exotic task degrades to the old behaviour
        # instead of failing a training run.
        #
        # The environment step is not automatic here the way it is on the PPO path:
        # wandb.init's explicit arguments beat WANDB_RUN_GROUP and friends
        # (wandb/sdk/wandb_init.py:1394-1410), and this call passes `group=`. So an
        # explicit None has to be turned back into "consult the environment", which
        # is what the `or os.environ.get(...)` chain does.
        group = group or os.environ.get("WANDB_RUN_GROUP") or _fallback_group(config)
        job_type = job_type or os.environ.get("WANDB_JOB_TYPE") or None
        if tags is None:
            env_tags = os.environ.get("WANDB_TAGS", "")
            tags = [t for t in env_tags.split(",") if t] or None
        # A resumed run has to continue its ORIGINAL wandb run, not start a second one.
        # Training resume already works (`trudi/runner.py` restores the trainer and
        # `global_transitions` continues), but without an id this call opened a fresh run
        # and the metric history split at the break with nothing linking the halves. The
        # thesis quotes the history, so a split history is a broken result even when the
        # training is fine.
        #
        # `resume="must"` rather than "allow" on purpose: if the id does not exist on the
        # server, fail loudly here instead of silently forking a new run that looks correct
        # until someone plots it. The id comes from the checkpoint payload, never from the
        # environment -- an env var survives a job but not a workspace re-allocation, and a
        # stale one would reattach to the wrong run.
        resume_kwargs: dict[str, Any] = {}
        if resume_id:
            resume_kwargs = {"id": resume_id, "resume": "must"}
        self.run = wandb.init(
            project=project,
            name=run_name,
            group=group,
            job_type=job_type,
            tags=list(tags) if tags else None,
            dir=str(log_root),
            config=config,
            **resume_kwargs,
        )
        # A resume that comes back under a different id has split the history the
        # same way a fresh run would; refuse rather than let the halves diverge
        # quietly. Disabled mode cannot reach this line (the guard above raises).
        if resume_id is not None and str(self.run.id) != resume_id:
            raise RuntimeError(
                f"wandb returned run id {self.run.id!r} for resume id {resume_id!r}; "
                "continuing would split the metric history. Refusing."
            )
        wandb.define_metric(
            "*", step_metric=config.get("logging", {}).get("axis", "transitions")
        )

    def set_axes(self, *, iteration: int, transitions: int) -> None:
        """Set live training clocks; sparse event overrides never mutate them."""
        self._axes = {"iteration": int(iteration), "transitions": int(transitions)}

    def _emit(
        self,
        payload: dict[str, Any],
        *,
        step: int,
        iteration: int | None = None,
        transitions: int | None = None,
    ) -> None:
        if self.run is None and getattr(self, "_mirror_path", None) is None:
            return
        # An unbound standalone logger/fixture has no trainer clock. Respect
        # explicit top-level clocks, otherwise iteration is unknown (0), not
        # inferred from transitions. Bound runners always seed both actual clocks.
        axes = getattr(self, "_axes", None)
        if axes is None:
            axes = {
                "iteration": payload.get("iteration", 0),
                "transitions": payload.get("transitions", step),
            }
        event_axes = dict(axes)
        if iteration is not None:
            event_axes["iteration"] = int(iteration)
        if transitions is not None:
            event_axes["transitions"] = int(transitions)
        row = {**payload, **event_axes}
        if getattr(self, "_mirror_path", None) is not None:
            from scaldp.runs.logging import mirror_row

            mirror_row(self._mirror_path, row)
        if self.run is not None:
            self.run.log(row)

    @property
    def run_id(self) -> str | None:
        """The wandb run id, or None when capture is disabled.

        Recorded into the evaluation JSON so evidence can later be checked AT SOURCE
        against the wandb API. Without it, verification has to guess which run a cell
        became -- and a guess is exactly what the run-evidence rule forbids, since a
        sync's own success message is not evidence that the run carries its panel.
        """
        return None if self.run is None else str(self.run.id)

    def log(
        self,
        metrics: dict[str, Any],
        *,
        prefix: str = "",
        step: int,
        iteration: int | None = None,
        transitions: int | None = None,
    ) -> None:
        """Log scalars under ``prefix/``.

        An empty prefix passes the keys through unchanged, which is how the
        authority's already-namespaced ``play/`` and ``training/`` diagnostic
        reports reach W&B without a second prefix welded on.
        """
        if self.run is None and getattr(self, "_mirror_path", None) is None:
            return
        payload = {
            (f"{prefix}/{key}" if prefix else key): value
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        self._emit(payload, step=step, iteration=iteration, transitions=transitions)

    def log_monitor_current(
        self,
        metrics: dict[str, Any],
        *,
        step: int,
        iteration: int | None = None,
        transitions: int | None = None,
    ) -> None:
        """Publish live-curriculum monitoring under the v2 diagnostic namespace."""
        if self.run is None and getattr(self, "_mirror_path", None) is None:
            return
        payload: dict[str, Any] = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                payload[f"trudi/diag/monitor_current/{key}"] = value
        self._emit(payload, step=step, iteration=iteration, transitions=transitions)

    def note(self, name: str, payload: dict[str, Any]) -> None:
        """Record run metadata that is not a scalar series (decision T32).

        Lands in the run's wandb config panel, beside the resolved configuration.
        Inert when capture is disabled, like every other path here.
        """
        if self.run is None:
            return
        self.run.config.update({name: payload}, allow_val_change=True)

    def log_video(
        self,
        path: Path,
        *,
        step: int,
        key: str = "media/clip",
        iteration: int | None = None,
        transitions: int | None = None,
    ) -> None:
        if self.run is None:
            self._emit(
                {key: {"type": "Video", "path": str(path)}},
                step=step,
                iteration=iteration,
                transitions=transitions,
            )
            return
        video = self._wandb.Video(str(path), format="mp4")
        # One clip, one key. Until the retirement (docs/stale/clip-key-retirement.md,
        # ratified 2026-09-14) the same video also went to evaluation/clip. Runs from
        # before carry both keys; the verifier and the workspace client read either.
        self._emit(
            {key: video}, step=step, iteration=iteration, transitions=transitions
        )

    def log_qualitative_video(
        self,
        path: Path,
        *,
        profile: str,
        step: int,
        iteration: int | None = None,
        transitions: int | None = None,
    ) -> None:
        self.log_qualitative_videos(
            [{"path": path, "metadata": {}}],
            profile=profile,
            step=step,
            iteration=iteration,
            transitions=transitions,
        )

    def log_qualitative_videos(
        self,
        records: Sequence[dict[str, Any]],
        *,
        profile: str,
        step: int,
        iteration: int | None = None,
        transitions: int | None = None,
    ) -> None:
        """Log one table per profile so selected levels share one W&B key and step."""
        if self.run is None:
            return
        from scaldp.config import QUALITATIVE_MEDIA_KEYS

        try:
            key = QUALITATIVE_MEDIA_KEYS[profile]
        except KeyError as error:
            raise ValueError(
                f"no qualitative media key for profile {profile!r}"
            ) from error
        table = self._wandb.Table(columns=["row", "column", "clip", "sidecar"])
        for record in records:
            metadata = record.get("metadata") or {}
            table.add_data(
                metadata.get("row"),
                metadata.get("column"),
                self._wandb.Video(str(record["path"]), format="mp4"),
                str(record.get("sidecar", "")),
            )
        self._emit(
            {key: table}, step=step, iteration=iteration, transitions=transitions
        )

    def finish(self) -> None:
        if self.run is None:
            return
        self.run.finish()
        self.run = None


__all__ = [
    "Any",
    "COMPLETENESS_FIELDS",
    "DIAGNOSTIC_KEYS",
    "DIAGNOSTIC_KEY_PREFIXES",
    "GATE_METRIC_FIELDS",
    "OPTIONAL_GATE_FIELDS",
    "Path",
    "RunLogger",
    "Sequence",
    "TASK_CONDITIONAL_FIELDS",
    "TeacherActionStats",
    "_TEACHER_UPDATE_KEYS",
    "_fallback_group",
    "_sha256_file",
    "deque",
    "evaluation_gate_view",
    "finished_episode_metrics",
    "hashlib",
    "json",
    "live_actor_metrics",
    "os",
    "public_update_key",
    "public_update_metrics",
    "run_provenance",
    "set_logger_axes",
    "split_metric_namespaces",
    "sys",
    "write_provenance",
]
