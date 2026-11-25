"""Compatibility forwarder. Logic lives in scaldp.observations.perception.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.perception import (
    MissingStereoReconstructor,
    PerceptionAdapter,
    PerceptualObservation,
    StereoReconstructor,
    TemporalObservationBuffer,
)

__all__ = [
    "MissingStereoReconstructor",
    "PerceptionAdapter",
    "PerceptualObservation",
    "StereoReconstructor",
    "TemporalObservationBuffer",
]
