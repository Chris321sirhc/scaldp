"""Scope: evaluation.publish; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

Publish live evaluation metrics under the v2 condition registry names.

Reports remain unchanged for native and frozen JSON records.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scaldp.envs.mjlab import EVALUATION_CONDITION_NAMESPACES, EVALUATION_PROFILES
from scaldp.envs.stratified import STRATIFIED_EVALUATION_PROFILE
from scaldp.runs.telemetry import evaluation_gate_view

# Config constants that rode the bridged `eval/<ns>/` alias series until AZ WP6.
# They describe how a value was produced, not the value, and already reach the
# wandb config through `evaluation_conditions/<ns>`; new runs stop charting them.
EVAL_EMIT_DROPPED_CONFIG_CONSTANTS = (
    "control_frequency_hz",
    "step_dt",
    "max_episode_steps",
)


def publish_evaluation_report(
    logger: Any, report: dict[str, Any], *, step: int
) -> None:
    """Publish each scored condition once; preserve honest unscored counts."""
    if not callable(getattr(logger, "log", None)):
        return
    note = getattr(logger, "note", None)
    conditions = [
        condition
        for condition in EVALUATION_PROFILES
        if any(key.startswith(f"{condition}/") for key in report)
    ]
    if conditions:
        for condition in conditions:
            sub = {
                key[len(condition) + 1 :]: value
                for key, value in report.items()
                if key.startswith(f"{condition}/")
            }
            namespace = EVALUATION_CONDITION_NAMESPACES[condition]
            if condition == STRATIFIED_EVALUATION_PROFILE:
                publish_stratified_condition(logger, note, namespace, sub, step=step)
            else:
                prefix = f"eval/{namespace}" if len(conditions) > 1 else "eval"
                publish_evaluation_condition(logger, sub, prefix=prefix, step=step)
                promote_condition_metadata(note, namespace, sub)
        return
    if any(key.startswith(("play/", "training/")) for key in report):
        # Retained both_configs diagnostic, outside the registry gate views.
        logger.log(report, prefix="", step=step)
        return
    publish_evaluation_condition(logger, report, prefix="eval", step=step)
    identity = report.get("condition_identity")
    condition = (
        identity.get("condition", "headline")
        if isinstance(identity, Mapping)
        else "headline"
    )
    namespace = EVALUATION_CONDITION_NAMESPACES.get(condition, condition)
    promote_condition_metadata(note, namespace, report)


def publish_evaluation_condition(
    logger: Any, report: dict[str, Any], *, prefix: str, step: int
) -> None:
    """Emit measured scalars or completeness counts without changing the report."""
    if report.get("return_mean") is None:
        payload = {
            key: report[key] for key in ("episodes", "transitions") if key in report
        }
        payload.setdefault(
            "transitions", step
        )  # actual checkpoint clock, not a scored gate
    else:
        gate = evaluation_gate_view(
            report, twist_metrics_available=report.get("fall_rate") is not None
        )
        payload = {
            key: value
            for key, value in report.items()
            if key not in EVAL_EMIT_DROPPED_CONFIG_CONSTANTS
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
        payload.update(gate)
    logger.log(payload, prefix=prefix, step=step)


def publish_stratified_condition(
    logger: Any,
    note: Any,
    namespace: str,
    sub_report: dict[str, Any],
    *,
    step: int,
) -> None:
    """Publish one stratified report as one series per curriculum row.

    Each row is its own fixed protocol -- fixed band, fixed terrain, fixed sampler --
    so each row gets its own gate view and its own resolved-terrain config entry. A
    row-blind aggregate is deliberately not emitted: it would be the headline mean
    again, under a new name.
    """
    log = getattr(logger, "log", None)
    for row in sub_report.get("rows", []):
        prefix = f"row_{row}/"
        row_report = {
            key[len(prefix) :]: value
            for key, value in sub_report.items()
            if key.startswith(prefix)
        }
        row_namespace = f"{namespace}/row_{row}"
        if callable(log):
            publish_evaluation_condition(
                logger, row_report, prefix=f"eval/{row_namespace}", step=step
            )
        promote_condition_metadata(note, row_namespace, row_report)


def promote_condition_metadata(
    note: Any, namespace: str, sub_report: dict[str, Any]
) -> None:
    """Move one condition's resolved metadata into the wandb config surface.

    The scalar filter on ``log`` drops every one of these keys from metric
    history, which is why they charted nowhere. ``note`` lands them in the run's
    config panel under ``evaluation_conditions/<condition>`` -- config describes
    how a value was produced and never becomes part of a metric key. AZ WP-Q1:
    the condition fingerprint rides the same note, which is what makes a
    cross-name comparison machine-checkable.
    """
    if not callable(note):
        return
    metadata = sub_report.get("condition_metadata")
    payload = dict(metadata) if isinstance(metadata, Mapping) else {}
    identity = sub_report.get("condition_identity")
    if isinstance(identity, Mapping):
        payload["condition_identity"] = dict(identity)
    for field in EVAL_EMIT_DROPPED_CONFIG_CONSTANTS:
        if field in sub_report:
            payload.setdefault(field, sub_report[field])
    if "episode_sampling" in sub_report:
        payload.setdefault("episode_sampling", sub_report["episode_sampling"])
    fingerprint = sub_report.get("condition_fingerprint")
    if isinstance(fingerprint, str) and fingerprint:
        payload["condition_fingerprint"] = fingerprint
    if payload:
        note(f"evaluation_conditions/{namespace}", payload)


def record_media_status(
    logger: Any,
    status: dict[str, int] | None,
    *,
    written: bool,
    step: int,
    reason: str | None = None,
    variant: str | None = None,
) -> dict[str, int]:
    """Publish media/clip_attempts, media/clip_written and media/clip_failed.

    Cumulative counts at the current step (logging-authority.md, media
    namespace: record media status and failures separately). Returns the updated
    status dict so a stateless caller can carry it across attempts. The failure
    reason, which scalars cannot carry, rides the run's config note
    ``media_clip_last_error`` with the step.
    """
    if status is None:
        status = {"attempts": 0, "written": 0, "failed": 0}
    status["attempts"] += 1
    status["written" if written else "failed"] += 1
    note = getattr(logger, "note", None)
    log = getattr(logger, "log", None)
    if callable(log):
        log(
            {
                "clip_attempts": status["attempts"],
                "clip_written": status["written"],
                "clip_failed": status["failed"],
            },
            prefix="media",
            step=step,
        )
    if variant is not None and callable(note):
        note(
            "media_clip_last_capture",
            {"step": step, "variant": variant, "written": written},
        )
    if reason is not None and callable(note):
        note(
            "media_clip_last_error",
            {
                "step": step,
                "error": reason[:2000],
                **({"variant": variant} if variant is not None else {}),
            },
        )
    return status


def record_failed_evaluation(
    logger: Any,
    status: dict[str, int] | None,
    *,
    run_dir: Path,
    transitions: int,
    condition: str | None,
    error: str,
    wandb_run_id: str | None,
    slice_failed: bool = False,
    step: int | None = None,
) -> dict[str, int]:
    """Leave evidence for one failed training-time evaluation (AZ WP7).

    Writes ``evaluation_failed_<transitions>.json`` (``stairs_slice_failed_…``
    for a failed slice) with the transition count, condition, first 2000 error
    characters and the W&B run id; bumps the cumulative
    ``trudi/diag/evaluation_status/{attempts,completed,failed}`` counters and notes
    ``evaluation_last_error`` in the config. Training continues as before --
    this function never raises for the caller.
    """
    status = status or {"attempts": 0, "completed": 0, "failed": 0}
    status["attempts"] += 1
    status["failed"] += 1
    payload = {
        "transitions": int(transitions),
        "condition": condition,
        "error": str(error)[:2000],
        "wandb_run_id": wandb_run_id,
    }
    name = (
        f"stairs_slice_failed_{transitions}.json"
        if slice_failed
        else f"evaluation_failed_{transitions}.json"
    )
    path = Path(run_dir) / name
    try:
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except OSError as write_error:
        print(
            f"[trudi] failed-evaluation record write failed: {write_error}", flush=True
        )
    log = getattr(logger, "log", None)
    if callable(log):
        log(
            {
                "attempts": status["attempts"],
                "completed": status["completed"],
                "failed": status["failed"],
            },
            prefix="trudi/diag/evaluation_status",
            step=int(step if step is not None else transitions),
        )
    note = getattr(logger, "note", None)
    if callable(note):
        note(
            "evaluation_last_error",
            {
                "step": int(transitions),
                "condition": condition,
                "error": str(error)[:2000],
            },
        )
    return status


def note_evaluation_status(logger: Any, status: dict[str, int], *, step: int) -> None:
    """Emit the cumulative trudi/diag/evaluation_status counters for one outcome."""
    log = getattr(logger, "log", None)
    if callable(log):
        log(
            {
                "attempts": status["attempts"],
                "completed": status["completed"],
                "failed": status["failed"],
            },
            prefix="trudi/diag/evaluation_status",
            step=int(step),
        )


def bump_evaluation_status(
    status: dict[str, int] | None, *, completed: bool
) -> dict[str, int]:
    """Count one evaluation attempt and its outcome.

    For a failed attempt prefer :func:`record_failed_evaluation`, which bumps
    and leaves the evidence in the same call.
    """
    status = status or {"attempts": 0, "completed": 0, "failed": 0}
    status["attempts"] += 1
    status["completed" if completed else "failed"] += 1
    return status


__all__ = [
    "Any",
    "EVALUATION_CONDITION_NAMESPACES",
    "EVALUATION_PROFILES",
    "EVAL_EMIT_DROPPED_CONFIG_CONSTANTS",
    "Mapping",
    "Path",
    "STRATIFIED_EVALUATION_PROFILE",
    "bump_evaluation_status",
    "evaluation_gate_view",
    "json",
    "note_evaluation_status",
    "promote_condition_metadata",
    "publish_evaluation_condition",
    "publish_evaluation_report",
    "publish_stratified_condition",
    "record_failed_evaluation",
    "record_media_status",
]
