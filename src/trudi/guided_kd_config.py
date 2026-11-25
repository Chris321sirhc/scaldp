"""Compatibility forwarder. Logic lives in trudi.supervision.config.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.supervision.config import (
    Mapping,
    dataclass,
    Any,
    BLOCK,
    TIMESTEP_DISTRIBUTIONS,
    SMOOTHING_RULES,
    DEFAULT_KD_SEED_OFFSET,
    _finite,
    _int,
    TeacherSpec,
    ExpertSpec,
    RoutingSpec,
    GuidedKdSettings,
    parse_guided_settings,
    ROUTED_TERRAIN_FAMILY,
    _parse_routing,
)

__all__ = [
    "Mapping",
    "dataclass",
    "Any",
    "BLOCK",
    "TIMESTEP_DISTRIBUTIONS",
    "SMOOTHING_RULES",
    "DEFAULT_KD_SEED_OFFSET",
    "_finite",
    "_int",
    "TeacherSpec",
    "ExpertSpec",
    "RoutingSpec",
    "GuidedKdSettings",
    "parse_guided_settings",
    "ROUTED_TERRAIN_FAMILY",
    "_parse_routing",
]
