"""Compatibility forwarder. Logic lives in scaldp.supervision.config.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.config import (
    Any,
    BLOCK,
    DEFAULT_KD_SEED_OFFSET,
    ExpertSpec,
    GuidedKdSettings,
    Mapping,
    ROUTED_TERRAIN_FAMILY,
    RoutingSpec,
    SMOOTHING_RULES,
    TIMESTEP_DISTRIBUTIONS,
    TeacherSpec,
    _finite,
    _int,
    _parse_routing,
    dataclass,
    parse_guided_settings,
)

__all__ = [
    "Any",
    "BLOCK",
    "DEFAULT_KD_SEED_OFFSET",
    "ExpertSpec",
    "GuidedKdSettings",
    "Mapping",
    "ROUTED_TERRAIN_FAMILY",
    "RoutingSpec",
    "SMOOTHING_RULES",
    "TIMESTEP_DISTRIBUTIONS",
    "TeacherSpec",
    "_finite",
    "_int",
    "_parse_routing",
    "dataclass",
    "parse_guided_settings",
]
