"""Compatibility forwarder. Logic lives in scaldp.observations.specs.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.specs import (
    CONSUMERS,
    GROUPS,
    HISTORY_STORAGE_MODES,
    HistorySpec,
    ORDER,
    ObservationSpec,
    RESET,
    SIDE,
    StreamSpec,
    TEMPORAL_HEADS,
    _INTEGRAL_TOLERANCE,
    _OBSERVATION_KEYS,
    parse_observation_block,
    resolve_history,
)

__all__ = [
    "CONSUMERS",
    "GROUPS",
    "HISTORY_STORAGE_MODES",
    "HistorySpec",
    "ORDER",
    "ObservationSpec",
    "RESET",
    "SIDE",
    "StreamSpec",
    "TEMPORAL_HEADS",
    "_INTEGRAL_TOLERANCE",
    "_OBSERVATION_KEYS",
    "parse_observation_block",
    "resolve_history",
]
