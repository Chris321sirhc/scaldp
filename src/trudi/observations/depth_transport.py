"""Compatibility forwarder. Logic lives in scaldp.observations.depth_transport.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.depth_transport import (
    CAMERA_SHAPE,
    DEPTH_FEATURE_DIM,
    PROPRIO_DIM,
    TRANSPORT_DIM,
    encoder_feature_dim,
    pack_depth,
    unpack_depth,
)

__all__ = [
    "CAMERA_SHAPE",
    "DEPTH_FEATURE_DIM",
    "PROPRIO_DIM",
    "TRANSPORT_DIM",
    "encoder_feature_dim",
    "pack_depth",
    "unpack_depth",
]
