"""Reader-only helpers and canonical-key constants shared by the format
readers.

Nothing here reads a specific saved format; the per-format modules do. A
helper that serves two or more formats lives here so the format modules
never import each other.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..errors import AnalysisError, ProfileConflictError
from ..metrics import MetricFrame
from ..selector import RunRecord, SourceRef

# Explicit producer mapping for evaluation scalars (never generic guessing):
# raw key -> (canonical_metric, unit, aggregation, statistic).
EVAL_CANONICAL: dict[str, tuple[str, str, str, str]] = {
    "return_mean": ("return", "episode_return", "mean", "mean"),
    "return_std": ("return", "episode_return", "std", "std"),
    "episode_length_mean": ("episode_length", "steps", "mean", "mean"),
    "episode_length_max": ("episode_length_max", "steps", "max", "max"),
    "fall_rate": ("fall_rate", "fraction", "rate", "value"),
    "terminated_fraction": ("terminated_fraction", "fraction", "share", "value"),
    "velocity_tracking_error_mean": ("tracking_error_xy", "m_per_s", "mean", "mean"),
    "velocity_tracking_error_yaw_mean": ("tracking_error_yaw", "rad/s", "mean", "mean"),
}

# The stratified efficiencies (trudi/stratified.py vocabulary). Both the
# TruDi stratified rows and the PPO reference records carry them under the
# same *_mean raw names, so both adapters map them identically. The
# diagnostic travel scalars (straightness, commanded_path, path_length_*)
# stay series-asset-only; they are not canonical comparability keys.
PPO_EVAL_CANONICAL: dict[str, tuple[str, str, str, str]] = {
    "path_efficiency_mean": ("path_efficiency", "fraction", "mean", "mean"),
    "displacement_efficiency_mean": (
        "displacement_efficiency",
        "fraction",
        "mean",
        "mean",
    ),
    "command_progress_mean": ("command_progress", "m", "mean", "mean"),
    "command_progress_efficiency_mean": (
        "command_progress_efficiency",
        "fraction",
        "mean",
        "mean",
    ),
}

# Every raw key an evaluation adapter may lift into a MetricFrame, and its
# canonical mapping. Order matters for coverage-gap determinism.
EVAL_FRAME_KEYS: dict[str, tuple[str, str, str, str]] = {
    **EVAL_CANONICAL,
    **PPO_EVAL_CANONICAL,
}


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _number_or_none(value: Any) -> int | float | None:
    """Numeric view of a raw cell: finite numbers pass through, numeric
    strings parse, everything else (bools, NaN, prose) becomes None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _read_json(path: Path, *, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise AnalysisError(f"cannot read {what} {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise AnalysisError(f"{what} {path} is not valid UTF-8: {error}") from error
    except json.JSONDecodeError as error:
        raise AnalysisError(f"corrupt JSON in {what} {path}: {error}") from error


def _strip_prefix(payload: dict[str, Any], prefix: str | None) -> dict[str, Any]:
    """View with '<prefix>/' stripped from prefixed keys, other keys kept.
    Iteration order matches the legacy loader: later keys overwrite."""
    if prefix is None:
        return dict(payload)
    lead = f"{prefix}/"
    return {
        key[len(lead) :]
        if isinstance(key, str) and key.startswith(lead)
        else key: value
        for key, value in payload.items()
    }


def _observed_metadata_check(
    payload: dict[str, Any], run: RunRecord, source: SourceRef
) -> None:
    """An eval record may carry profile/task observations; when both the
    record and the selector declare a value, they must agree."""
    observed_profile = payload.get("profile")
    if (
        isinstance(observed_profile, str)
        and observed_profile
        and run.policy_profile
        and not run.policy_profile.startswith("<FILL:")
        and observed_profile != run.policy_profile
    ):
        raise ProfileConflictError(
            f"source {source.source_id!r} of run {run.run_id!r}: observed profile "
            f"{observed_profile!r} contradicts declared policy_profile {run.policy_profile!r}"
        )
    observed_task = payload.get("task_id")
    if (
        isinstance(observed_task, str)
        and observed_task
        and run.task_id
        and not run.task_id.startswith("<FILL:")
        and observed_task != run.task_id
    ):
        raise ProfileConflictError(
            f"source {source.source_id!r} of run {run.run_id!r}: observed task_id "
            f"{observed_task!r} contradicts declared task_id {run.task_id!r}"
        )


def _series_asset(
    declared_path: str,
    axis_values: list[int],
    series: dict[str, list[Any]],
    conditions: dict[str, Any],
    segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    asset: dict[str, Any] = {
        "axis": {"kind": "transitions", "values": axis_values},
        "series": series,
        "row_refs": [{"path": declared_path, "line": None}],
        "conditions": conditions,
    }
    if segments is not None:
        asset["segments"] = segments
    return asset


def _eval_frame(
    run: RunRecord,
    source: SourceRef,
    *,
    raw_key: str,
    key: str,
    value: Any,
    transitions: int,
    condition_id: str | None,
    protocol_id: str | None,
    sample_count: int | None,
    segment_id: str,
    source_row: int | None = None,
    terrain_family: str | None = None,
    terrain_row: int | None = None,
    condition_fingerprint: str | None = None,
) -> MetricFrame:
    canonical, unit, aggregation, statistic = EVAL_FRAME_KEYS[key]
    return MetricFrame(
        run_id=run.run_id,
        source_id=source.source_id,
        source_row=source_row,
        raw_key=raw_key,
        canonical_metric=canonical,
        value=float(value),
        unit=unit,
        aggregation=aggregation,
        axis_kind="transitions",
        axis_value=transitions,
        sample_count=sample_count,
        segment_id=segment_id,
        task_id=run.task_id or None,
        env_profile=run.env_profile or None,
        policy_profile=run.policy_profile or None,
        condition_id=condition_id,
        protocol_id=protocol_id,
        condition_fingerprint=condition_fingerprint,
        terrain_family=terrain_family,
        terrain_row=terrain_row,
        joint=None,
        statistic=statistic,
        evidence_role="evaluation",
    )
