"""Compatibility forwarder. Logic lives in trudi.observations.depth_transport, trudi.observations.normalizer, trudi.policies.depth.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.observations.depth_transport import (
    PROPRIO_DIM,
    CAMERA_SHAPE,
    TRANSPORT_DIM,
    DEPTH_FEATURE_DIM,
)
from scaldp.observations.normalizer import DepthNormalizer
from scaldp.policies.depth import DepthEncoder

__all__ = [
    "PROPRIO_DIM",
    "CAMERA_SHAPE",
    "TRANSPORT_DIM",
    "DEPTH_FEATURE_DIM",
    "DepthNormalizer",
    "DepthEncoder",
]
