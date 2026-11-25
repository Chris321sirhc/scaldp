"""Compatibility forwarder. Logic lives in scaldp.media.crossing.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.media.crossing import (
    Any,
    Sequence,
    capture_clock,
    crossing_evidence,
    crossing_route,
    math,
    slope_spawn,
)

__all__ = [
    "Any",
    "Sequence",
    "capture_clock",
    "crossing_evidence",
    "crossing_route",
    "math",
    "slope_spawn",
]
