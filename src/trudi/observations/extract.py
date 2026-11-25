"""Compatibility forwarder. Logic lives in scaldp.observations.extract.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.extract import (
    _groups,
    extract_depth_observation_groups,
    extract_observation_groups,
)

__all__ = ["_groups", "extract_depth_observation_groups", "extract_observation_groups"]
