"""Local trainer metric logs (JSONL or CSV) with a transitions axis.

Key mapping is explicit per producer: action-matching .out rows and
W&B-export-shaped rows are named mappings; no generic key guessing.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..errors import AnalysisError
from ..hashing import file_identity
from ..metrics import AdapterResult
from ..selector import RunRecord, SourceRef
from .common import _number_or_none, _series_asset


def _read_trainer_csv(
    path: Path,
) -> tuple[dict[int, dict[str, Any]], dict[int, int], str]:
    rows: dict[int, dict[str, Any]] = {}
    kept_lines: dict[int, int] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or "transitions" not in reader.fieldnames:
            raise AnalysisError(
                f"trainer log {path}: CSV requires a header with a 'transitions' column"
            )
        for row in reader:
            transitions = _number_or_none(row.get("transitions"))
            if transitions is None:
                continue
            t_int = int(transitions)
            # Later rows overwrite earlier ones at the same transitions
            # (resume overlap), matching the readout loader.
            rows[t_int] = {
                key: _number_or_none(value)
                for key, value in row.items()
                if key and key != "transitions"
            }
            kept_lines[t_int] = reader.line_num
    return rows, kept_lines, "csv"


def _read_trainer_jsonl(
    path: Path,
) -> tuple[dict[int, dict[str, Any]], dict[int, int], str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    shape = "action_matching_out_jsonl"
    matching = any(line.strip().startswith('{"actor_loss') for line in lines)
    if not matching:
        shape = "generic_jsonl"
    rows: dict[int, dict[str, Any]] = {}
    kept_lines: dict[int, int] = {}
    for line_index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if matching:
            # Action-matching .out rows: only '{"actor_loss' lines are rows
            # (parity with the term-size readout loader); all other lines
            # (scheduler chatter, markers) are ignored.
            if not stripped.startswith('{"actor_loss'):
                continue
        else:
            if not stripped.startswith("{"):
                continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or "transitions" not in row:
            continue
        transitions = _number_or_none(row.get("transitions"))
        if transitions is None:
            continue
        t_int = int(transitions)
        rows[t_int] = {key: value for key, value in row.items() if key != "transitions"}
        kept_lines[t_int] = line_index
    return rows, kept_lines, shape


def read_trainer_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    """Local trainer metric logs (JSONL or CSV) with a transitions axis.

    Retains producer version, resume segment, cumulative transitions,
    iteration, seconds, cadence. Key mapping is explicit per producer
    (action-matching .out rows and W&B-export-shaped rows are named
    mappings); no generic key guessing. Rows are keyed by cumulative
    transitions; a later resume row at the same transitions overwrites the
    overlap (load-for-load), matching the readout loader. Non-finite or
    nonnumeric scalars become None in the series asset. Iterations are never
    reinterpreted as episodes or transitions without a declared mapping.
    """
    path = source.resolved_path
    if path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    if path.suffix.lower() == ".csv":
        rows, kept_lines, shape = _read_trainer_csv(path)
    else:
        rows, kept_lines, shape = _read_trainer_jsonl(path)
    axis = sorted(rows)
    keys = sorted({key for row in rows.values() for key in row})
    series = {key: [_number_or_none(rows[t].get(key)) for t in axis] for key in keys}
    segments = (
        [{"segment_id": path.stem, "first_index": 0, "last_index": len(axis) - 1}]
        if axis
        else []
    )
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(path, declared_path=source.declared_path)]
    result.producer = {"name": "local_trainer_log", "row_shape": shape}
    result.raw_row_refs = [
        {"path": source.declared_path, "line": kept_lines[t]} for t in axis
    ]
    if not axis:
        result.warnings.append(
            f"trainer log {source.declared_path} has no rows with a transitions key"
        )
    result.typed_assets["series"] = _series_asset(
        source.declared_path,
        axis,
        series,
        {str(t): source.condition for t in axis},
        segments=segments,
    )
    return result
