"""Compatibility forwarder. Logic lives in trudi.trainers.diagnostics.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.trainers.diagnostics import (
    FIT_STEPS,
    FIT_BATCH,
    GRAD_BATCH,
    HEAD_WIDTH,
    GENERATOR_OFFSET,
    DiagnosticValueHeads,
    _predict,
    _value_mlp,
)

__all__ = [
    "DiagnosticValueHeads",
    "_predict",
    "_value_mlp",
    "FIT_STEPS",
    "FIT_BATCH",
    "GRAD_BATCH",
    "HEAD_WIDTH",
    "GENERATOR_OFFSET",
]
