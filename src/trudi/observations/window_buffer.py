"""Compatibility forwarder. Logic lives in scaldp.observations.window_buffer.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.window_buffer import (
    ACTIVATION_FLOATS_BY_ENCODER,
    ACTIVATION_FLOATS_PER_FRAME,
    EMBED_DIM,
    FRAME_BYTES,
    WindowCarry,
    WindowLayout,
    estimate_window_memory,
    resolve_window_layout,
    window_offsets,
    window_span,
)

__all__ = [
    "ACTIVATION_FLOATS_BY_ENCODER",
    "ACTIVATION_FLOATS_PER_FRAME",
    "EMBED_DIM",
    "FRAME_BYTES",
    "WindowCarry",
    "WindowLayout",
    "estimate_window_memory",
    "resolve_window_layout",
    "window_offsets",
    "window_span",
]
