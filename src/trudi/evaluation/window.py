"""Compatibility forwarder. Logic lives in scaldp.inference.window.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.inference.window import (
    HISTORY_STAMP_KEYS,
    WindowEvalPredictor,
    window_layout_from_stamp,
)

__all__ = ["HISTORY_STAMP_KEYS", "WindowEvalPredictor", "window_layout_from_stamp"]
