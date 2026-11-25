"""Compatibility forwarder. Logic lives in scaldp.observations.depth_encoder_ids.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.depth_encoder_ids import (
    ENCODER_LATENT_DIMS,
    ENCODER_PHP,
    ENCODER_V1,
    check_encoder_kind,
    encoder_latent_dim,
)

__all__ = [
    "ENCODER_LATENT_DIMS",
    "ENCODER_PHP",
    "ENCODER_V1",
    "check_encoder_kind",
    "encoder_latent_dim",
]
