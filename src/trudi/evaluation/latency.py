"""Compatibility forwarder. Logic lives in scaldp.training_eval.latency.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.training_eval.latency import (
    Any,
    Callable,
    latency_report,
    measure_policy_latency,
    time,
    torch,
)

__all__ = [
    "Any",
    "Callable",
    "latency_report",
    "measure_policy_latency",
    "time",
    "torch",
]
