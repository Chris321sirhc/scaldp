"""Compatibility forwarder. Logic lives in scaldp.policies.objective_diagnostics.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.objective_diagnostics import (
    TERM_GRAD_METRICS,
    TERM_VALUE_METRICS,
    masked_term_grad_diagnostics,
    masked_term_metrics,
)

__all__ = [
    "TERM_GRAD_METRICS",
    "TERM_VALUE_METRICS",
    "masked_term_grad_diagnostics",
    "masked_term_metrics",
]
