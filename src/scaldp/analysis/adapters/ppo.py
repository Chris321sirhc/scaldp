"""PPO reference evaluations: eval_ppo_reference.py output (reference.json
or --output).

Reads the flat headline shape, a prefixed headline condition, the
stratified-only shape and the bridged shape; frames carry the same canonical
names the TruDi eval adapter emits, plus the stratified efficiencies.
"""

from __future__ import annotations

import re
from typing import Any

from ..errors import AnalysisError
from ..hashing import file_identity
from ..metrics import AdapterResult, CoverageGap
from ..selector import RunRecord, SourceRef
from .common import (
    EVAL_FRAME_KEYS,
    _eval_frame,
    _finite,
    _observed_metadata_check,
    _read_json,
    _series_asset,
    _strip_prefix,
)

# ---------------------------------------------------------------------------
# PPO reference evaluations (eval_ppo_reference.py output)
# ---------------------------------------------------------------------------

# The stratified rows of a reference record are flattened top-level keys
# 'stratified_v2/row_<n>/<field>' (verified against the writer); group them
# per row index.
PPO_STRATIFIED_ROW = re.compile(r"^stratified_v2/row_(\d+)/(.+)$")

PPO_SCHEMAS = (
    "flat_ppo_reference",  # headline scalars at top level
    "prefixed_ppo_reference",  # single '<condition>/...' headline group
    "stratified_ppo_reference",  # only stratified_v2/row_<n>/... keys
    "bridged_ppo_reference",  # headline group plus stratified rows
)


def detect_ppo_eval_schema(payload: dict[str, Any]) -> str:
    """Name the observed eval_ppo_reference.py producer shape."""
    if not isinstance(payload, dict):
        return "unknown_ppo_reference"
    has_rows = any(
        isinstance(key, str) and PPO_STRATIFIED_ROW.match(key) for key in payload
    )
    headline = None
    prefixes = {
        key.split("/", 1)[0]
        for key in payload
        if isinstance(key, str) and "/" in key and not PPO_STRATIFIED_ROW.match(key)
    }
    if len(prefixes) == 1:
        candidate = next(iter(prefixes))
        if f"{candidate}/transitions" in payload:
            headline = candidate
    if has_rows and headline is not None:
        return "bridged_ppo_reference"
    if has_rows:
        return "stratified_ppo_reference"
    if headline is not None:
        return "prefixed_ppo_reference"
    return "flat_ppo_reference"


def _ppo_record_identity(payload: dict[str, Any]) -> dict[str, Any]:
    """The record's own identity fields, verbatim. The figure labels come
    from the manifest record; these observed fields are what the file itself
    states about kind, robot, task, seed, checkpoint and protocol."""
    fields = (
        "policy",
        "arm",
        "variant",
        "terrain",
        "task_id",
        "training_seed",
        "protocol_terrain_seed",
        "protocol_command_seed",
        "episodes",
        "transitions",
        "sampler",
        "terrain_curriculum",
        "condition",
        "clip",
    )
    return {name: payload.get(name) for name in fields}


def _ppo_emit_frames(
    result: AdapterResult,
    run: RunRecord,
    source: SourceRef,
    view: dict[str, Any],
    *,
    transitions: int,
    condition_id: str | None,
    protocol_id: str | None,
    segment_id: str,
    source_row: int | None,
    terrain_row: int | None,
    original_key: dict[str, str] | None = None,
) -> None:
    """Canonical frames (plus coverage gaps) for one resolved record view."""
    lookup = original_key or {}
    for key in EVAL_FRAME_KEYS:
        value = view.get(key)
        if not _finite(value):
            result.coverage.append(
                CoverageGap(
                    run_id=run.run_id,
                    source_id=source.source_id,
                    canonical_metric=EVAL_FRAME_KEYS[key][0],
                    axis_kind="transitions",
                    axis_value=transitions,
                    reason=f"missing or non-finite {key}",
                    raw_key=lookup.get(key, key),
                )
            )
            continue
        result.frames.append(
            _eval_frame(
                run,
                source,
                raw_key=lookup.get(key, key),
                key=key,
                value=value,
                transitions=transitions,
                condition_id=condition_id,
                protocol_id=protocol_id,
                sample_count=(
                    int(view["episodes"])
                    if isinstance(view.get("episodes"), int)
                    and not isinstance(view.get("episodes"), bool)
                    else None
                ),
                segment_id=segment_id,
                source_row=source_row,
                terrain_row=terrain_row,
            )
        )


def read_ppo_eval_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    """eval_ppo_reference.py output reader (reference.json or --output).

    Reads the flat headline shape, a prefixed headline condition, the
    stratified-only shape ('stratified_v2/row_<n>/<field>' keys), and the
    bridged shape (headline group plus stratified rows). Frames carry the
    same canonical names the TruDi eval adapter emits, plus the stratified
    efficiencies; stratified rows keep their terrain row and their own
    condition. The record's identity fields are recorded in the producer
    block, and an observed task_id must agree with the declared one.
    """
    path = source.resolved_path
    if path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    payload = _read_json(path, what="PPO evaluation JSON")
    if not isinstance(payload, dict):
        raise AnalysisError(
            f"source {source.source_id!r}: PPO evaluation JSON root is not an object"
        )
    _observed_metadata_check(payload, run, source)
    schema = detect_ppo_eval_schema(payload)
    segment_id = path.stem
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(path, declared_path=source.declared_path)]
    result.producer = {
        "name": "ppo_reference_json",
        "schema": schema,
        "parser": "ppo_reference_v1",
        "record": _ppo_record_identity(payload),
    }
    result.raw_row_refs = [{"path": source.declared_path, "line": None}]

    is_row_key = lambda key: isinstance(key, str) and PPO_STRATIFIED_ROW.match(key)  # noqa: E731

    prefix = None
    declared_group = (
        source.condition is not None and f"{source.condition}/transitions" in payload
    )
    if schema in ("bridged_ppo_reference", "prefixed_ppo_reference") or declared_group:
        prefixes = {
            key.split("/", 1)[0]
            for key in payload
            if is_row_key(key) is False and isinstance(key, str) and "/" in key
        }
        prefix = source.condition
        if prefix is None and len(prefixes) == 1:
            prefix = next(iter(prefixes))
        if (
            prefix is None
            or not isinstance(prefix, str)
            or f"{prefix}/transitions" not in payload
        ):
            raise AnalysisError(
                f"source {source.source_id!r}: bridged/prefixed PPO record requires a "
                "declared (or detectable) headline condition with a transitions key"
            )

    axis: list[int] = []
    series_scalars: dict[str, float] = {}
    if prefix is not None:
        if source.condition is not None and source.condition != prefix:
            raise AnalysisError(
                f"source {source.source_id!r}: declared condition {source.condition!r} "
                f"does not match observed headline prefix {prefix!r}"
            )
        headline = payload.get(f"{prefix}/transitions")
        if not _finite(headline):
            result.coverage.append(
                CoverageGap(
                    run_id=run.run_id,
                    source_id=source.source_id,
                    canonical_metric="*",
                    axis_kind="transitions",
                    axis_value=None,
                    reason=f"missing finite transitions under headline prefix {prefix!r}",
                    raw_key=f"{prefix}/transitions",
                )
            )
        else:
            t_int = int(headline)
            view = _strip_prefix(
                {key: value for key, value in payload.items() if not is_row_key(key)},
                prefix,
            )
            original_key = {key: key for key in payload if not is_row_key(key)}
            condition_id = prefix
            protocol_id = (
                "headline-v1"
                if condition_id in ("play_headline", "headline")
                else condition_id
            )
            _ppo_emit_frames(
                result,
                run,
                source,
                view,
                transitions=t_int,
                condition_id=condition_id,
                protocol_id=protocol_id,
                segment_id=segment_id,
                source_row=None,
                terrain_row=None,
                original_key=original_key,
            )
            axis.append(t_int)
            series_scalars = {
                key: float(value) for key, value in view.items() if _finite(value)
            }
    else:
        flat_transitions = payload.get("transitions")
        view = {key: value for key, value in payload.items() if not is_row_key(key)}
        if not _finite(flat_transitions):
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
        else:
            t_int = int(flat_transitions)
            condition_id = source.condition
            protocol_id = (
                "headline-v1"
                if condition_id in ("play_headline", "headline")
                else condition_id
            )
            _ppo_emit_frames(
                result,
                run,
                source,
                view,
                transitions=t_int,
                condition_id=condition_id,
                protocol_id=protocol_id,
                segment_id=segment_id,
                source_row=None,
                terrain_row=None,
            )
            axis.append(t_int)
            series_scalars = {
                key: float(value) for key, value in view.items() if _finite(value)
            }

    rows_by_index: dict[int, dict[str, Any]] = {}
    for key, value in payload.items():
        match = PPO_STRATIFIED_ROW.match(key) if isinstance(key, str) else None
        if match is None:
            continue
        rows_by_index.setdefault(int(match.group(1)), {})[match.group(2)] = value

    stratified_rows: list[dict[str, Any]] = []
    for row_index in sorted(rows_by_index):
        row = rows_by_index[row_index]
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
        terrain_row = (
            row.get("terrain_row")
            if isinstance(row.get("terrain_row"), int)
            else row_index
        )
        _ppo_emit_frames(
            result,
            run,
            source,
            row,
            transitions=t_int,
            condition_id="stratified_v2",
            protocol_id="stratified_v2",
            segment_id=segment_id,
            source_row=row_index,
            terrain_row=terrain_row,
        )
        stratified_rows.append(
            {
                "row": row_index,
                "terrain_row": terrain_row,
                "transitions": t_int,
                "values": {
                    key: float(value) for key, value in row.items() if _finite(value)
                },
            }
        )
    if rows_by_index:
        result.typed_assets["stratified_rows"] = stratified_rows

    result.typed_assets["series"] = _series_asset(
        source.declared_path,
        axis,
        {key: [value] for key, value in series_scalars.items()},
        {str(t): (prefix or source.condition or "headline") for t in axis},
    )
    return result
