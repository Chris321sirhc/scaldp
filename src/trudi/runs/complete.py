"""Compatibility forwarder. Logic lives in scaldp.runs.complete.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.complete import (
    Any,
    Path,
    RUN_COMPLETE_SCHEMAS,
    RUN_COMPLETE_SCHEMA_V2,
    completion_marker,
    count_failed_evaluations,
    count_written_clips,
    count_written_evaluations,
    enforce_complete_run,
    evaluations_expected,
    expected_training_iterations,
    json,
    os,
    source_commit,
    write_completion_marker,
)

__all__ = [
    "Any",
    "Path",
    "RUN_COMPLETE_SCHEMAS",
    "RUN_COMPLETE_SCHEMA_V2",
    "completion_marker",
    "count_failed_evaluations",
    "count_written_clips",
    "count_written_evaluations",
    "enforce_complete_run",
    "evaluations_expected",
    "expected_training_iterations",
    "json",
    "os",
    "source_commit",
    "write_completion_marker",
]
