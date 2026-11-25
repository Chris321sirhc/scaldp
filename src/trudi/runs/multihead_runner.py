"""Compatibility forwarder. Logic lives in scaldp.runs.multihead_runner.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.multihead_runner import (
    StudentMjlabRunner,
    oracle_metrics,
)

__all__ = ["StudentMjlabRunner", "oracle_metrics"]
