"""Compatibility forwarder. Logic lives in scaldp.runs.identity.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.identity import (
    Any,
    IDENTITY_FILE,
    Path,
    _CHECKPOINT,
    _progress,
    _without_budget,
    json,
    latest_checkpoint,
    os,
    persist_run,
    prepare_run,
    re,
    record_leg_history,
    slurm_log_path,
)

__all__ = [
    "Any",
    "IDENTITY_FILE",
    "Path",
    "_CHECKPOINT",
    "_progress",
    "_without_budget",
    "json",
    "latest_checkpoint",
    "os",
    "persist_run",
    "prepare_run",
    "re",
    "record_leg_history",
    "slurm_log_path",
]
