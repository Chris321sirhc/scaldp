"""Compatibility forwarder. Logic lives in scaldp.observations.temporal.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.temporal import (
    CNN_WIDTH,
    GRU_HIDDEN,
    PROPRIO_WIDTH,
    ROW_WIDTH,
    SUMMARY_WIDTH,
    WindowLayout,
    head_output_width,
)

__all__ = [
    "CNN_WIDTH",
    "GRU_HIDDEN",
    "PROPRIO_WIDTH",
    "ROW_WIDTH",
    "SUMMARY_WIDTH",
    "WindowLayout",
    "head_output_width",
]
