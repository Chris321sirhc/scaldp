"""Adapters: pure readers that record producer, hash, schema, keys, warnings.

No adapter imports simulator, trainer, checkpoint, replay, pickle, or wandb
SDK code at module import time. The frozen W&B adapter is offline by default;
--fetch-wandb is the only network-enabled path.

Reader output convention: every source also exposes its scalars as a
"series" typed asset (axis of transitions, per-key value columns with None
for missing/non-finite, raw row refs, per-point conditions). Eval sources
additionally emit canonical MetricFrame records; action probes expose the
whole cell payload as a typed asset.

Since R5 the readers live one saved format per module (common, legacy_eval,
managed, managed_grid, trainer_logs, wandb_export, tensorboard, action_probe, ppo);
this package keeps the stable import and dispatch surface: every name that
was importable from scaldp.analysis.adapters before the split stays
importable from here as the same object, and read_source/READERS dispatch
unchanged.
"""

from __future__ import annotations

import csv as csv
import json as json
import math as math
import re as re
import struct as struct
from datetime import datetime as datetime, timezone as timezone
from pathlib import Path as Path
from typing import Any as Any

from ..errors import (
    AnalysisError as AnalysisError,
    NeedsFetch as NeedsFetch,
    ProfileConflictError as ProfileConflictError,
    RequestError as RequestError,
)
from ..hashing import file_identity as file_identity, sha256_bytes as sha256_bytes
from ..metrics import (
    AdapterResult as AdapterResult,
    CoverageGap as CoverageGap,
    MetricFrame as MetricFrame,
)
from ..selector import RunRecord as RunRecord, SourceRef as SourceRef
from .action_probe import read_action_source as read_action_source
from .clip_stills import read_clip_stills_source as read_clip_stills_source
from .disagreement import read_disagreement_source as read_disagreement_source
from .common import (
    EVAL_CANONICAL as EVAL_CANONICAL,
    EVAL_FRAME_KEYS as EVAL_FRAME_KEYS,
    PPO_EVAL_CANONICAL as PPO_EVAL_CANONICAL,
    _eval_frame as _eval_frame,
    _finite as _finite,
    _number_or_none as _number_or_none,
    _observed_metadata_check as _observed_metadata_check,
    _read_json as _read_json,
    _series_asset as _series_asset,
    _strip_prefix as _strip_prefix,
)
from .legacy_eval import (
    EVAL_SCHEMAS as EVAL_SCHEMAS,
    MONITOR_SCHEMA_VERSION as MONITOR_SCHEMA_VERSION,
    _condition_prefix as _condition_prefix,
    _stratified_rows as _stratified_rows,
    detect_eval_schema as detect_eval_schema,
    read_eval_source as read_eval_source,
)
from .managed import read_managed_attempt_source as read_managed_attempt_source
from .managed_grid import read_managed_grid_source as read_managed_grid_source
from .ppo import (
    PPO_SCHEMAS as PPO_SCHEMAS,
    PPO_STRATIFIED_ROW as PPO_STRATIFIED_ROW,
    _ppo_emit_frames as _ppo_emit_frames,
    _ppo_record_identity as _ppo_record_identity,
    detect_ppo_eval_schema as detect_ppo_eval_schema,
    read_ppo_eval_source as read_ppo_eval_source,
)
from .tensorboard import (
    _crc32c as _crc32c,
    _crc32c_table as _crc32c_table,
    _masked_crc as _masked_crc,
    _parse_tb_event as _parse_tb_event,
    _pb_fields as _pb_fields,
    _pb_varint as _pb_varint,
    _tb_records as _tb_records,
    _tensor_proto_float as _tensor_proto_float,
    read_tfevents_source as read_tfevents_source,
)
from .trainer_logs import (
    _read_trainer_csv as _read_trainer_csv,
    _read_trainer_jsonl as _read_trainer_jsonl,
    read_trainer_source as read_trainer_source,
)
from .wandb_export import (
    WANDB_STRIP_PREFIXES as WANDB_STRIP_PREFIXES,
    _wandb_rows as _wandb_rows,
    read_wandb_source as read_wandb_source,
)

# Exactly the non-underscore attribute surface of the pre-split module, so
# `from scaldp.analysis.adapters import *` keeps exporting the same names.
__all__ = [
    "AdapterResult",
    "AnalysisError",
    "Any",
    "CoverageGap",
    "EVAL_CANONICAL",
    "EVAL_FRAME_KEYS",
    "EVAL_SCHEMAS",
    "MONITOR_SCHEMA_VERSION",
    "MetricFrame",
    "NeedsFetch",
    "PPO_EVAL_CANONICAL",
    "PPO_SCHEMAS",
    "PPO_STRATIFIED_ROW",
    "Path",
    "ProfileConflictError",
    "READERS",
    "RequestError",
    "RunRecord",
    "SourceRef",
    "WANDB_STRIP_PREFIXES",
    "annotations",
    "csv",
    "datetime",
    "detect_eval_schema",
    "detect_ppo_eval_schema",
    "file_identity",
    "json",
    "math",
    "re",
    "read_action_source",
    "read_disagreement_source",
    "read_eval_source",
    "read_managed_attempt_source",
    "read_ppo_eval_source",
    "read_source",
    "read_tfevents_source",
    "read_trainer_source",
    "read_wandb_source",
    "sha256_bytes",
    "struct",
    "timezone",
]


READERS: dict[str, Any] = {
    "managed_attempt": read_managed_attempt_source,
    "managed_grid": read_managed_grid_source,
    "eval_json": read_eval_source,
    "ppo_eval_json": read_ppo_eval_source,
    "trainer_log": read_trainer_source,
    "action_probe": read_action_source,
    "disagreement_panel": read_disagreement_source,
    "tfevents": read_tfevents_source,
    "clip_stills": read_clip_stills_source,
    # wandb_export is dispatched by the runner (needs fetch/cache arguments)
}


def __getattr__(name: str) -> Any:
    """Forward the mutable TensorBoard cache to its sole owning module."""
    if name == "_CRC32C_TABLE_CACHE":
        from .tensorboard import _CRC32C_TABLE_CACHE

        return _CRC32C_TABLE_CACHE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def read_source(
    source: SourceRef,
    run: RunRecord,
    *,
    fetch: bool = False,
    cache_dir: Path | None = None,
    dry_run: bool = False,
) -> AdapterResult:
    """Dispatch one source to its adapter; wandb_export needs fetch/cache
    arguments, every other kind goes through READERS."""
    if source.kind == "wandb_export":
        return read_wandb_source(
            source, run, fetch=fetch, cache_dir=cache_dir, dry_run=dry_run
        )
    reader = READERS.get(source.kind)
    if reader is None:
        raise RequestError(
            f"unknown source kind {source.kind!r}; known: {', '.join(sorted(READERS))}, wandb_export"
        )
    return reader(source, run)
