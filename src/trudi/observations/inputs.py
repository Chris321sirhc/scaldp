"""Compatibility forwarder. Logic lives in scaldp.observations.inputs.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.inputs import (
    episode_start,
    select_inputs,
    window_gather_indices,
    window_indices,
)

__all__ = ["episode_start", "select_inputs", "window_gather_indices", "window_indices"]
