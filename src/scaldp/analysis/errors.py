"""Error taxonomy. Exit codes: 2 for everything here except UnavailableError,
which is a per-artifact status, never a crash."""

from __future__ import annotations


class AnalysisError(Exception):
    """Malformed request/input, unsafe path, profile/hash conflict, or
    execution failure. The CLI maps this to exit 2."""

    exit_code = 2


class RequestError(AnalysisError):
    """Invalid request, selector record, parameter, or analysis name."""


class UnsafePathError(AnalysisError):
    """Source escape, symlink, output collision, or output-root violation."""


class ProfileConflictError(AnalysisError):
    """Metadata contradicts observations, or a requested helper is
    unsupported for the profile."""


class ExecutionError(AnalysisError):
    """An analysis or adapter failed on valid input."""


class NeedsFetch(Exception):
    """A W&B source has no local frozen cache. Dry-run reports
    `needs_fetch`; a real run requires --fetch-wandb."""

    def __init__(self, source_id: str, remote: str):
        super().__init__(f"source {source_id!r} needs fetch: {remote}")
        self.source_id = source_id
        self.remote = remote


class UnavailableError(Exception):
    """A required or optional artifact cannot be produced from the selected
    evidence. Never zero-fills; becomes an `unavailable` status with reason."""
