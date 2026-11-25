"""The five required analyses plus retained monitor occupancy.

Each module exposes run(ctx) -> AnalysisOutput. Analyses are pure over their
prepared adapter results: they never read the filesystem themselves (except
through figure rendering into the output root).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from ..errors import RequestError, UnavailableError
from ..metrics import AdapterResult, CoverageGap, MetricFrame
from .. import METRICS_SCHEMA

# Declared schema strings that name the nested monitor producer. The manifest
# helper emits the adapter's detection spelling (trudi_monitor_current);
# hand-written manifests tend to use the schema id (trudi-monitor-current).
MONITOR_SCHEMAS = ("trudi-monitor-current", "trudi_monitor_current")

# Prepared evidence handed to every analysis: run_id -> source_id ->
# AdapterResult. The runner reads each selected source exactly once.
Prepared = dict[str, dict[str, Any]]

# Source kinds whose typed_assets["series"] carry a training history on a
# step axis (eval_json sources carry checkpoint curves instead, and the
# monitor schema carries occupancy payloads). The tfevents axis is the
# recorded trainer step, never relabelled as transitions.
SERIES_SOURCE_KINDS = ("trainer_log", "wandb_export", "tfevents")

# max_episode_length_s of the G1 velocity tasks. mjlab logs Episode_Reward/*
# as the episode sum divided by this constant, so the per-step conversion is
# value * EPISODE_S / episode_length_mean (docs readout load.py: EPISODE_S).
EPISODE_S = 20.0


@dataclass
class TableArtifact:
    artifact_id: str
    payload: dict[str, Any]  # JSON body (includes embedded provenance)
    csv_rows: list[dict[str, Any]] | None  # None -> no CSV export
    # Optional owner identity so the export planner can derive per-run stable
    # names (export.stable_name reads them); None -> bundle-level artifact.
    run_id: str | None = None
    condition: str | None = None
    csv_compression: str | None = None

    def __post_init__(self) -> None:
        if self.csv_compression not in (None, "gzip"):
            raise ValueError(f"unsupported CSV compression {self.csv_compression!r}")


@dataclass
class FigureArtifact:
    artifact_id: str
    ext: str  # "png" | "svg"
    render: Callable[[Path], None]  # writes deterministic bytes
    # Optional owner identity (see TableArtifact).
    run_id: str | None = None
    condition: str | None = None


@dataclass
class AnalysisOutput:
    analysis: str
    status: str = "available"  # available | unavailable | error
    reason: str | None = None
    frames: list[MetricFrame] = field(default_factory=list)
    tables: list[TableArtifact] = field(default_factory=list)
    figures: list[FigureArtifact] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisContext:
    """Everything one analysis may look at. Nothing else exists."""

    spec: Any  # registry.AnalysisSpec
    parameters: dict[str, Any]  # effective parameters
    runs: list[Any]  # selector.RunRecord (validated)
    prepared: Prepared
    output_dir: Path
    options: Any  # request.Options
    req_hash: str
    generator: dict[str, Any]
    helper_hashes: dict[str, Any]


# ---------------------------------------------------------------------------
# Shared helpers (implementation lane additions; the dataclasses above are
# unchanged).
# ---------------------------------------------------------------------------


def _adapter_result(
    ctx: AnalysisContext, run: Any, source_id: str
) -> AdapterResult | None:
    result = ctx.prepared.get(run.run_id, {}).get(source_id)
    return result if isinstance(result, AdapterResult) else None


def _segment_id_at(
    segments: Any, local_index: int, axis_values: list[Any]
) -> str | None:
    """Best-effort resume-segment resolution for one row of a series asset.

    Handles the shapes an adapter may legitimately emit: aligned list of
    segment ids (one per row), a mapping id -> span, or a list of span
    records. Anything else resolves to None rather than being guessed.
    """
    if not segments:
        return None
    transition = axis_values[local_index]
    try:
        transition_f = float(transition)
    except (TypeError, ValueError):
        return None

    def _span(value: Any) -> tuple[float | None, float | None]:
        if isinstance(value, dict):
            lo = value.get("first", value.get("start", value.get("lo")))
            hi = value.get("last", value.get("end", value.get("hi")))
            tr = value.get("transitions")
            if isinstance(tr, (list, tuple)) and len(tr) == 2:
                lo, hi = tr[0], tr[1]
            try:
                return (
                    None if lo is None else float(lo),
                    None if hi is None else float(hi),
                )
            except (TypeError, ValueError):
                return None, None
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                return float(value[0]), float(value[1])
            except (TypeError, ValueError):
                return None, None
        return None, None

    if isinstance(segments, dict):
        for seg_id, span in segments.items():
            lo, hi = _span(span)
            if (lo is None or lo <= transition_f) and (
                hi is None or hi >= transition_f
            ):
                return str(seg_id)
        return None
    if isinstance(segments, list):
        if all(isinstance(s, str) for s in segments):
            if len(segments) == len(axis_values):
                return segments[local_index]
            return None
        # Index-span records (adapter trainer form): first_index/last_index
        # are positions in that source's own axis.
        for entry in segments:
            if not isinstance(entry, dict):
                continue
            if "first_index" in entry or "last_index" in entry:
                seg_id = entry.get("id", entry.get("segment_id", entry.get("name")))
                if seg_id is None:
                    continue
                lo = entry.get("first_index")
                hi = entry.get("last_index")
                lo_i = int(lo) if lo is not None else 0
                hi_i = int(hi) if hi is not None else len(axis_values) - 1
                if lo_i <= local_index <= hi_i:
                    return str(seg_id)
        for entry in segments:
            if not isinstance(entry, dict):
                continue
            seg_id = entry.get("id", entry.get("segment_id", entry.get("name")))
            lo, hi = _span(entry)
            if seg_id is None:
                continue
            if (lo is None or lo <= transition_f) and (
                hi is None or hi >= transition_f
            ):
                return str(seg_id)
    return None


def merge_run_series(
    ctx: AnalysisContext, run: Any, kinds: Iterable[str] = SERIES_SOURCE_KINDS
) -> dict[str, Any] | None:
    """Merge one run's series-kind sources in manifest declaration order.

    Resume semantics replicate the term-size readout loader: rows are keyed
    by cumulative transitions and a later source's row at the same
    transition overwrites the earlier row entirely. The returned dict has:

        axis_kind    "transitions"
        axis_values  sorted ascending (original values, deduplicated)
        series       raw_key -> [value | None] aligned to axis_values
        segments     [segment id | None] aligned to axis_values
        sources      [source id] aligned to axis_values
        row_refs     concatenated raw row references
        inputs       concatenated adapter input identities
        warnings     concatenated adapter warnings
        conditions   merged declared-condition metadata

    None when the run has no series-kind source with a series asset.
    """
    wanted = tuple(kinds)
    rows: dict[float, dict[str, Any]] = {}
    originals: dict[float, Any] = {}
    axis_kind = "transitions"
    segments_meta: dict[float, Any] = {}
    sources_at: dict[float, str] = {}
    row_refs: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    warnings: list[str] = []
    conditions: dict[str, Any] = {}

    for source in run.sources:
        if source.kind not in wanted:
            continue
        result = _adapter_result(ctx, run, source.source_id)
        asset = result.typed_assets.get("series") if result is not None else None
        if not isinstance(asset, dict):
            continue
        axis = asset.get("axis") or {}
        axis_kind = axis.get("kind", axis_kind)
        values = list(axis.get("values") or [])
        series = asset.get("series") or {}
        for local_index, transition in enumerate(values):
            row = {
                key: column[local_index]
                for key, column in series.items()
                if local_index < len(column) and column[local_index] is not None
            }
            key = float(transition)
            rows[key] = row  # later source's row wins
            originals[key] = transition
            sources_at[key] = source.source_id
            segments_meta[key] = _segment_id_at(
                asset.get("segments"), local_index, values
            )
        row_refs.extend(result.raw_row_refs or [])
        refs = asset.get("row_refs") or []
        if isinstance(refs, list):
            row_refs.extend(item for item in refs if isinstance(item, dict))
        inputs.extend(result.inputs or [])
        warnings.extend(result.warnings or [])
        if source.condition is not None:
            conditions[source.source_id] = source.condition

    if not rows:
        return None
    positions = sorted(rows)
    keys: list[str] = []
    for position in positions:
        for key in rows[position]:
            if key not in keys:
                keys.append(key)
    return {
        "axis_kind": axis_kind,
        "axis_values": [originals[position] for position in positions],
        "series": {
            key: [rows[position].get(key) for position in positions] for key in keys
        },
        "segments": [segments_meta[position] for position in positions],
        "sources": [sources_at[position] for position in positions],
        "row_refs": row_refs,
        "inputs": inputs,
        "warnings": warnings,
        "conditions": conditions,
    }


def select_axis_index(
    axis_values: list[Any], milestone: float | None, policy: str
) -> int | None:
    """Milestone -> index of the ACTUAL recorded step; None when unsatisfiable.

    "recorded_step_at_or_after": first axis value >= milestone.
    "nearest_recorded_step": argmin |axis/1e6 - milestone/1e6|, first index on
    ties — the same arithmetic as the readout's at() over its millions axis.
    """
    if not axis_values:
        return None
    if milestone is None:  # terminal recorded step
        return len(axis_values) - 1
    if policy == "recorded_step_at_or_after":
        for index, value in enumerate(axis_values):
            if value >= milestone:
                return index
        return None
    if policy == "nearest_recorded_step":
        target = float(milestone) / 1e6
        best_index: int | None = None
        best_distance: float | None = None
        for index, value in enumerate(axis_values):
            distance = abs(float(value) / 1e6 - target)
            if best_distance is None or distance < best_distance:
                best_index, best_distance = index, distance
        return best_index
    raise RequestError(f"unknown milestone policy {policy!r}")


def milestone_indices(
    axis_values: list[Any], milestones: Any, policy: str
) -> list[tuple[Any, int]]:
    """Effective (requested milestone, axis index) pairs. A null milestones
    parameter means the terminal recorded step only."""
    if not axis_values:
        return []
    if not milestones:
        return [(None, len(axis_values) - 1)]
    pairs: list[tuple[Any, int]] = []
    for milestone in milestones:
        index = select_axis_index(axis_values, milestone, policy)
        if index is not None:
            pairs.append((milestone, index))
    return pairs


def series_column(merged: dict[str, Any], key: str) -> Any:
    """One merged series as a float numpy array with None -> np.nan."""
    import numpy as np

    values = merged["series"].get(key)
    if values is None:
        return np.full(len(merged["axis_values"]), np.nan)
    return np.array([np.nan if v is None else float(v) for v in values], float)


def env_term_names(merged: dict[str, Any]) -> list[str]:
    """Sorted env/Episode_Reward/<term> identities present in the merge."""
    return sorted(
        {
            key[len("env/Episode_Reward/") :]
            for key in merged["series"]
            if key.startswith("env/Episode_Reward/")
        }
    )


def family_names(merged: dict[str, Any]) -> list[str]:
    """Sorted families with a family/<f>/penalty_mean key in the merge."""
    return sorted(
        {
            key.split("/")[1]
            for key in merged["series"]
            if key.startswith("family/") and key.endswith("penalty_mean")
        }
    )


def per_step_term_arrays(merged: dict[str, Any], terms: list[str]) -> dict[str, Any]:
    """Episode_Reward/<term> episode sums -> per-step values.

    Replicates the readout's per_step_term exactly: value * EPISODE_S /
    episode_length_mean, and a row without the term or without a positive
    episode_length_mean contributes NaN, never zero.
    """
    import numpy as np

    lengths = series_column(merged, "episode_length_mean")
    out: dict[str, Any] = {}
    for term in terms:
        raw = series_column(merged, f"env/Episode_Reward/{term}")
        values = np.full(len(merged["axis_values"]), np.nan)
        for index in range(len(merged["axis_values"])):
            value, length = raw[index], lengths[index]
            if np.isnan(value) or length is None or np.isnan(length) or not length:
                continue
            values[index] = value * EPISODE_S / length
        out[term] = values
    return out


def make_frame(
    ctx: AnalysisContext,
    run: Any,
    source_id: str | None,
    *,
    raw_key: str | None,
    canonical_metric: str,
    value: float,
    unit: str,
    aggregation: str,
    axis_kind: str = "transitions",
    axis_value: float,
    statistic: str | None = None,
    segment_id: str | None = None,
    joint: str | None = None,
    terrain_family: str | None = None,
    terrain_row: int | None = None,
    condition_id: str | None = None,
    protocol_id: str | None = None,
    window_count: int | None = None,
    sample_count: int | None = None,
    source_row: int | None = None,
    derived: dict[str, Any] | None = None,
) -> MetricFrame:
    """One MetricFrame carrying the run's declared lineage and the spec's
    evidence role."""
    return MetricFrame(
        run_id=run.run_id,
        source_id=source_id or "",
        source_row=source_row,
        raw_key=raw_key or "",
        canonical_metric=canonical_metric,
        value=value,
        unit=unit,
        aggregation=aggregation,
        axis_kind=axis_kind,
        axis_value=axis_value,
        window_count=window_count,
        sample_count=sample_count,
        segment_id=segment_id,
        task_id=run.task_id,
        env_profile=run.env_profile,
        policy_profile=run.policy_profile,
        condition_id=condition_id,
        protocol_id=protocol_id,
        terrain_family=terrain_family,
        terrain_row=terrain_row,
        joint=joint,
        statistic=statistic,
        evidence_role=ctx.spec.evidence_role,
        derived=dict(derived or {}),
    )


def make_gap(
    run: Any,
    source_id: str | None,
    canonical_metric: str,
    axis_kind: str,
    axis_value: float | None,
    reason: str,
    raw_key: str | None = None,
) -> CoverageGap:
    return CoverageGap(
        run_id=run.run_id,
        source_id=source_id or "",
        canonical_metric=canonical_metric,
        axis_kind=axis_kind,
        axis_value=axis_value,
        reason=reason,
        raw_key=raw_key,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _options_dict(options: Any) -> dict[str, Any]:
    if options is None:
        return {}
    if isinstance(options, dict):
        return _jsonable(options)
    fields = getattr(options, "__dataclass_fields__", None)
    if fields is None:
        return {"repr": str(options)}
    return _jsonable({name: getattr(options, name) for name in fields})


def table_payload(
    *,
    ctx: AnalysisContext,
    analysis: str,
    run_id: str | None,
    frames: list[MetricFrame],
    coverage: list[CoverageGap] | None = None,
    run_ids: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    inputs: list[dict[str, Any]] | None = None,
    row_refs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """analysis-metrics/v1 table body with embedded provenance. The runner
    hashes and writes it; analyses only assemble it."""
    payload: dict[str, Any] = {
        "schema_version": METRICS_SCHEMA,
        "analysis": analysis,
        "run_id": run_id,
        "frames": [frame.to_dict() for frame in frames],
    }
    if run_ids is not None:
        payload["run_ids"] = run_ids
    if coverage:
        payload["coverage"] = [gap.to_dict() for gap in coverage]
    if metadata:
        payload["metadata"] = _jsonable(metadata)
    payload["provenance"] = {
        "request_hash": ctx.req_hash,
        "generator": _jsonable(ctx.generator),
        "helper_hashes": _jsonable(ctx.helper_hashes),
        "inputs": _jsonable(inputs or []),
        "raw_row_refs": _jsonable(row_refs or []),
        "parameters": _jsonable(ctx.parameters),
        "options": _options_dict(ctx.options),
    }
    return payload


def _sanitize_part(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned or "x"


def artifact_filename(
    analysis: str, run_id: str | None, condition: str | None, artifact_id: str, ext: str
) -> str:
    """Deterministic artifact name from analysis, stable selector id,
    condition, and artifact id (contract: names are derived, never invented
    from timestamps or content). The runner may re-derive the same name via
    export.stable_name; this helper exists so analyses stay self-contained."""
    parts = [
        analysis,
        run_id if run_id else "all-runs",
        condition if condition else "default",
        artifact_id,
    ]
    return "--".join(_sanitize_part(part) for part in parts) + "." + ext


def require_series(
    ctx: AnalysisContext, run: Any, kinds: Iterable[str]
) -> dict[str, Any]:
    """merge_run_series or UnavailableError with an actionable reason."""
    merged = merge_run_series(ctx, run, kinds)
    if merged is None:
        kinds_text = ", ".join(kinds)
        raise UnavailableError(
            f"run {run.run_id!r} has no {kinds_text} source with a series asset"
        )
    if not merged["axis_values"]:
        raise UnavailableError(f"run {run.run_id!r} series asset has an empty axis")
    return merged


def eval_checkpoints(
    ctx: AnalysisContext, run: Any, condition: str | None
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Checkpoint rows for one run from its eval_json sources.

    A source contributes when its declared condition matches the requested
    condition or when it is a flat source (declared condition None — the
    adapter kept its keys unprefixed). Prefixed sources of another condition
    contribute nothing and produce a warning, never pooled rows. Rows are
    keyed by recorded transitions; on overlap the later declared source wins
    (same resume semantics as the series merge). Returns rows, warnings,
    merged input identities, and merged raw row references.
    """
    rows: dict[float, dict[str, Any]] = {}
    originals: dict[float, Any] = {}
    warnings: list[str] = []
    inputs: list[dict[str, Any]] = []
    row_refs: list[dict[str, Any]] = []
    for source in run.sources:
        if source.kind != "eval_json":
            continue
        if source.schema in MONITOR_SCHEMAS:
            continue  # monitor payloads are not curves
        if source.condition is not None and source.condition != condition:
            warnings.append(
                f"run {run.run_id}: source {source.source_id!r} declares condition "
                f"{source.condition!r}, requested {condition!r}; contributing nothing"
            )
            continue
        result = _adapter_result(ctx, run, source.source_id)
        asset = result.typed_assets.get("series") if result is not None else None
        if not isinstance(asset, dict):
            warnings.append(
                f"run {run.run_id}: source {source.source_id!r} has no series asset"
            )
            continue
        values = list((asset.get("axis") or {}).get("values") or [])
        series = asset.get("series") or {}
        for index, transition in enumerate(values):
            row = {
                key: column[index]
                for key, column in series.items()
                if index < len(column) and column[index] is not None
            }
            key = float(transition)
            row["transitions"] = transition
            row["_source_id"] = source.source_id
            rows[key] = row  # later declared source wins
            originals[key] = transition
        if result is not None:
            inputs.extend(result.inputs or [])
            row_refs.extend(result.raw_row_refs or [])
    ordered = [rows[position] for position in sorted(rows)]
    return ordered, warnings, inputs, row_refs


def episodes_detail_at(
    result: AdapterResult, transitions: Any
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve the episodes_detail typed asset at one checkpoint. Explicit
    keys only: the exact recorded transition (int or its string form), or a
    single unnamed entry. Returns (detail, unavailable_reason)."""
    asset = (result.typed_assets or {}).get("episodes_detail") if result else None
    if asset is None:
        return None, "episodes_detail asset is missing from the source"
    candidates: list[Any] = [transitions]
    try:
        candidates.append(int(transitions))
        candidates.append(str(int(transitions)))
    except (TypeError, ValueError):
        pass
    if isinstance(asset, dict):
        for candidate in candidates:
            if candidate in asset:
                detail = asset[candidate]
                return (detail if isinstance(detail, dict) else None), (
                    None
                    if isinstance(detail, dict)
                    else "episodes_detail entry is not an object"
                )
        if len(asset) == 1:
            only = next(iter(asset.values()))
            if isinstance(only, dict):
                return only, None
        return None, f"episodes_detail has no entry for transitions {transitions!r}"
    if isinstance(asset, list) and len(asset) == 1 and isinstance(asset[0], dict):
        return asset[0], None
    return None, "episodes_detail asset has an unsupported shape"
