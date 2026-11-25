"""Historical TruDi evaluation JSON formats: flat, prefixed, nested monitor
and stratified_v2 records (evaluation_<transitions>.json).

Schemas are kept distinct, never pooled; see detect_eval_schema.
"""

from __future__ import annotations

from typing import Any

from ..errors import AnalysisError
from ..hashing import file_identity
from ..metrics import AdapterResult, CoverageGap, MetricFrame
from ..selector import RunRecord, SourceRef
from .common import (
    EVAL_FRAME_KEYS,
    _eval_frame,
    _finite,
    _number_or_none,
    _observed_metadata_check,
    _read_json,
    _series_asset,
    _strip_prefix,
)

# Schemas observed by the evaluation adapter (kept distinct, never pooled):
EVAL_SCHEMAS = (
    "native_trudi_runner",  # flat legacy records
    "prefixed_trudi_runner",  # play_headline/return_mean style prefixes
    "trudi_monitor_current",  # nested monitor records
    "stratified_v2",  # stratified rows
)

MONITOR_SCHEMA_VERSION = "trudi-monitor-current/v1"


def _condition_prefix(payload: dict[str, Any]) -> str | None:
    """The consistent '<condition>/' prefix across slash-carrying metric keys,
    or None. Requires '<prefix>/transitions' to be present."""
    prefixes = {
        key.split("/", 1)[0] for key in payload if isinstance(key, str) and "/" in key
    }
    if len(prefixes) != 1:
        return None
    prefix = next(iter(prefixes))
    if f"{prefix}/transitions" in payload:
        return prefix
    return None


def _stratified_rows(payload: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The stratified row list, when the payload carries one: either under an
    explicit 'stratified_v2' key or as a list of dicts with terrain fields."""
    marker = payload.get("stratified_v2")
    if isinstance(marker, dict) and isinstance(marker.get("rows"), list):
        return [row for row in marker["rows"] if isinstance(row, dict)]
    if isinstance(marker, list):
        return [row for row in marker if isinstance(row, dict)]
    for value in payload.values():
        if (
            isinstance(value, list)
            and value
            and isinstance(value[0], dict)
            and ("terrain_family" in value[0] or "terrain_row" in value[0])
        ):
            return [row for row in value if isinstance(row, dict)]
    return None


def detect_eval_schema(payload: dict[str, Any]) -> str:
    """Name the observed evaluation producer shape without treating schemas
    as interchangeable."""
    if not isinstance(payload, dict):
        return "unknown_evaluation"
    if payload.get("schema_version") == MONITOR_SCHEMA_VERSION:
        return "trudi_monitor_current"
    if "stratified_v2" in payload or _stratified_rows(payload) is not None:
        return "stratified_v2"
    prefix = _condition_prefix(payload)
    if prefix is not None:
        return "prefixed_trudi_runner"
    return "native_trudi_runner"


def read_eval_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    """evaluation_<transitions>.json reader.

    Handles flat, prefixed (condition prefix stripped explicitly), nested
    monitor, and stratified_v2 records. Conditions are selected explicitly by
    the source's declared condition; rows of different conditions are never
    pooled. Missing fields become coverage gaps; corrupt JSON raises
    AnalysisError exit 2 at run time (dry-run reports it instead).
    """
    path = source.resolved_path
    if path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    payload = _read_json(path, what="evaluation JSON")
    if not isinstance(payload, dict):
        raise AnalysisError(
            f"source {source.source_id!r}: evaluation JSON root is not an object"
        )
    _observed_metadata_check(payload, run, source)
    schema = detect_eval_schema(payload)
    segment_id = path.stem
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(path, declared_path=source.declared_path)]
    result.producer = {
        "name": "trudi_eval_json",
        "schema": schema,
        "parser": "single_record_v1",
    }
    result.raw_row_refs = [{"path": source.declared_path, "line": None}]

    if schema == "trudi_monitor_current":
        # Diagnostic-only nested monitor record: typed asset plus the flat
        # scalar view; no canonical frames (monitor analysis builds its own).
        result.typed_assets["monitor"] = payload
        view = _strip_prefix(payload, None)
        result.typed_assets["series"] = _series_asset(
            source.declared_path,
            [int(view["transitions"])] if _finite(view.get("transitions")) else [],
            {key: [float(value)] for key, value in view.items() if _finite(value)},
            {str(view["transitions"]): source.condition}
            if _finite(view.get("transitions"))
            else {},
        )
        return result

    prefix = _condition_prefix(payload) if schema == "prefixed_trudi_runner" else None
    declared_condition = source.condition
    if (
        prefix is None
        and declared_condition
        and f"{declared_condition}/transitions" in payload
    ):
        # A multi-condition bridged record carries several '<condition>/...'
        # prefix groups, so no single prefix is detectable. The declared
        # condition selects exactly one group; the other groups contribute
        # nothing and are never pooled into the view.
        prefix = declared_condition
        schema = "prefixed_trudi_runner"
    if schema == "prefixed_trudi_runner":
        if not declared_condition:
            raise AnalysisError(
                f"source {source.source_id!r}: prefixed record requires a declared condition"
            )
        if declared_condition != prefix:
            raise AnalysisError(
                f"source {source.source_id!r}: declared condition {declared_condition!r} "
                f"does not match observed prefix {prefix!r}"
            )
    view = _strip_prefix(payload, prefix)
    original_key = {
        key[len(f"{prefix}/") :]
        if isinstance(key, str) and prefix and key.startswith(f"{prefix}/")
        else key: key
        for key in payload
    }

    if schema == "stratified_v2":
        rows = _stratified_rows(payload) or []
        result.typed_assets["stratified_rows"] = rows
        condition_id = declared_condition or "stratified_v2"
        protocol_id = "headline-v1" if condition_id == "play_headline" else condition_id
        frames: list[MetricFrame] = []
        axis: list[int] = []
        per_row: dict[int, dict[str, Any]] = {}
        for row_index, row in enumerate(rows):
            transitions = row.get("transitions")
            if not _finite(transitions):
                result.coverage.append(
                    CoverageGap(
                        run_id=run.run_id,
                        source_id=source.source_id,
                        canonical_metric="*",
                        axis_kind="transitions",
                        axis_value=None,
                        reason=f"stratified row {row_index} has no finite transitions",
                    )
                )
                continue
            t_int = int(transitions)
            axis.append(t_int)
            per_row[t_int] = row
            terrain_family = (
                row.get("terrain_family")
                if isinstance(row.get("terrain_family"), str)
                else None
            )
            terrain_row = (
                row.get("terrain_row")
                if isinstance(row.get("terrain_row"), int)
                else None
            )
            for key in EVAL_FRAME_KEYS:
                value = row.get(key)
                if not _finite(value):
                    result.coverage.append(
                        CoverageGap(
                            run_id=run.run_id,
                            source_id=source.source_id,
                            canonical_metric=EVAL_FRAME_KEYS[key][0],
                            axis_kind="transitions",
                            axis_value=t_int,
                            reason=f"missing or non-finite {key} in stratified row {row_index}",
                            raw_key=key,
                        )
                    )
                    continue
                frames.append(
                    _eval_frame(
                        run,
                        source,
                        raw_key=key,
                        key=key,
                        value=value,
                        transitions=t_int,
                        condition_id=condition_id,
                        protocol_id=protocol_id,
                        sample_count=None,
                        segment_id=segment_id,
                        source_row=row_index,
                        terrain_family=terrain_family,
                        terrain_row=terrain_row,
                    )
                )
        result.frames = frames
        keys = sorted(
            {key for row in per_row.values() for key in row if key != "transitions"}
        )
        series = {
            key: [_number_or_none(per_row.get(t, {}).get(key)) for t in sorted(per_row)]
            for key in keys
        }
        result.typed_assets["series"] = _series_asset(
            source.declared_path,
            sorted(per_row),
            series,
            {str(t): condition_id for t in sorted(per_row)},
        )
        return result

    transitions = view.get("transitions")
    if not _finite(transitions):
        result.coverage.append(
            CoverageGap(
                run_id=run.run_id,
                source_id=source.source_id,
                canonical_metric="*",
                axis_kind="transitions",
                axis_value=None,
                reason="missing finite transitions",
                raw_key="transitions",
            )
        )
        return result
    t_int = int(transitions)
    condition_id = declared_condition if schema == "prefixed_trudi_runner" else None
    # AZ WP-Q1: a declared condition on a flat record names the protocol
    # without a prefix. Today that is exactly one producer: the stairs slice
    # source, which manifest_helper declares with condition "slice". Historic
    # flat sources declare nothing and stay condition-less.
    if condition_id is None and schema == "native_trudi_runner" and declared_condition:
        condition_id = declared_condition
    # AZ WP-Q1: the record's condition fingerprint, when the producer wrote
    # one (bridged records carry it per condition, flat and slice records at
    # the top level). Historic records carry none and keep the label split.
    fingerprint = payload.get(
        f"{prefix}/condition_fingerprint" if prefix else "condition_fingerprint"
    )
    condition_fingerprint = (
        fingerprint if isinstance(fingerprint, str) and fingerprint else None
    )
    protocol_id = None
    if condition_id:
        protocol_id = "headline-v1" if condition_id == "play_headline" else condition_id
    sample_count = view.get("episodes")
    sample_count = (
        int(sample_count)
        if isinstance(sample_count, int) and not isinstance(sample_count, bool)
        else None
    )
    for key in EVAL_FRAME_KEYS:
        value = view.get(key)
        if not _finite(value):
            result.coverage.append(
                CoverageGap(
                    run_id=run.run_id,
                    source_id=source.source_id,
                    canonical_metric=EVAL_FRAME_KEYS[key][0],
                    axis_kind="transitions",
                    axis_value=t_int,
                    reason=f"missing or non-finite {key}",
                    raw_key=original_key.get(key, key),
                )
            )
            continue
        result.frames.append(
            _eval_frame(
                run,
                source,
                raw_key=original_key.get(key, key),
                key=key,
                value=value,
                transitions=t_int,
                condition_id=condition_id,
                protocol_id=protocol_id,
                sample_count=sample_count,
                segment_id=segment_id,
                condition_fingerprint=condition_fingerprint,
            )
        )
    detail = payload.get("episodes_detail")
    if not isinstance(detail, dict) and prefix is not None:
        # prefixed producers write play_headline/episodes_detail; the legacy
        # plot read the stripped view, so the typed asset must see it too
        detail = payload.get(f"{prefix}/episodes_detail")
    if isinstance(detail, dict):
        result.typed_assets["episodes_detail"] = {str(t_int): detail}
    result.typed_assets["series"] = _series_asset(
        source.declared_path,
        [t_int],
        {key: [float(value)] for key, value in view.items() if _finite(value)},
        {str(t_int): condition_id},
    )
    return result
