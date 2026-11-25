"""Compatibility forwarder. Logic lives in scaldp.trainers.diagnostics.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.diagnostics import (
    DiagnosticValueHeads,
    FIT_BATCH,
    FIT_STEPS,
    GENERATOR_OFFSET,
    GRAD_BATCH,
    HEAD_WIDTH,
    _predict,
    _value_mlp,
)

__all__ = [
    "DiagnosticValueHeads",
    "FIT_BATCH",
    "FIT_STEPS",
    "GENERATOR_OFFSET",
    "GRAD_BATCH",
    "HEAD_WIDTH",
    "_predict",
    "_value_mlp",
]
