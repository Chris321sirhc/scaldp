"""Frozen W&B export reader (offline rows-form exports).

The network path lives in scaldp.analysis.fetching and runs only when
explicitly requested; importing this module never imports wandb.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import AnalysisError
from ..fetching import fetch_wandb_export
from ..hashing import file_identity
from ..metrics import AdapterResult
from ..selector import RunRecord, SourceRef
from .common import _number_or_none, _read_json, _series_asset

WANDB_STRIP_PREFIXES = ("train/", "diag/env/")


def _wandb_rows(payload: dict[str, Any]) -> tuple[list[int], dict[str, list[Any]]]:
    """Strip exactly the 'train/' and 'diag/env/' prefixes, keep rows that
    carry a stripped 'transitions' key, and deduplicate by cumulative
    transitions with later rows winning (readout-loader parity)."""
    merged: dict[int, dict[str, Any]] = {}
    for row in payload.get("rows", []):
        if not isinstance(row, dict):
            continue
        stripped = {
            key.split("/", 1)[1]: value
            for key, value in row.items()
            if isinstance(key, str) and key.startswith(WANDB_STRIP_PREFIXES)
        }
        transitions = _number_or_none(stripped.get("transitions"))
        if transitions is None:
            continue
        merged[int(transitions)] = stripped
    axis = sorted(merged)
    keys = sorted({key for row in merged.values() for key in row})
    series = {key: [_number_or_none(merged[t].get(key)) for t in axis] for key in keys}
    return axis, series


def read_wandb_source(
    source: SourceRef,
    run: RunRecord,
    *,
    fetch: bool,
    cache_dir: Path | None,
    dry_run: bool = False,
) -> AdapterResult:
    """Frozen W&B export reader.

    The source names a local cache path (frozen, hashed export in rows form)
    and optionally a fully qualified remote path `entity/project/run_id`.
    Without --fetch-wandb a missing cache raises NeedsFetch (dry-run reports
    `needs_fetch` instead and does not claim validation). With
    --fetch-wandb, the wandb SDK is imported lazily, a complete paginated
    scan is stored content-addressed and immutable in cache_dir, and the
    result records hash, query, keys, SDK version, retrieval time, remote
    path, parser version, and raw row references. Never records credentials
    or credential paths. A sampled export is labeled sampled coverage.
    """
    path, fetch_meta = fetch_wandb_export(
        source, fetch=fetch, cache_dir=cache_dir, dry_run=dry_run
    )
    payload = _read_json(path, what="W&B export")
    if not isinstance(payload, dict):
        raise AnalysisError(
            f"source {source.source_id!r}: W&B export root is not an object"
        )
    axis, series = _wandb_rows(payload)
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(path, declared_path=source.declared_path)]
    sampled = payload.get("sampled") is True
    result.producer = {
        "name": "wandb_export",
        "wandb_run_id": payload.get("id"),
        "wandb_run_name": payload.get("name"),
        "parser": "rows_v1",
        "sampled": sampled,
    }
    if sampled:
        result.warnings.append(
            f"source {source.source_id!r}: export declares sampled coverage; "
            "the history may be incomplete and is never assumed complete"
        )
    if fetch_meta is not None:
        result.producer["fetch"] = fetch_meta
    result.raw_row_refs = [{"path": source.declared_path, "line": None} for _ in axis]
    result.typed_assets["series"] = _series_asset(
        source.declared_path,
        axis,
        series,
        {str(t): source.condition for t in axis},
    )
    return result
