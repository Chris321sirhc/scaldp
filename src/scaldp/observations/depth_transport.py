"""Scope: Fixed Go2 depth transport dimensions and pack/unpack.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: (B,47) + (B,1,58,87) <-> (B,5093).
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: No draws or module construction.
Gradients: Views/cat retain gradients.
State identity: No state; schema dimensions remain fixed.
Configuration: No temporal history or shape overrides.
"""

from __future__ import annotations

from scaldp.observations.depth_encoder_ids import (
    ENCODER_LATENT_DIMS,
    ENCODER_PHP,
    ENCODER_V1,
    check_encoder_kind,
    encoder_latent_dim,
)

PROPRIO_DIM = 47
CAMERA_SHAPE = (1, 58, 87)
TRANSPORT_DIM = PROPRIO_DIM + CAMERA_SHAPE[0] * CAMERA_SHAPE[1] * CAMERA_SHAPE[2]
DEPTH_FEATURE_DIM = (
    PROPRIO_DIM + 64
)  # the v1 encoder's fused row; see encoder_feature_dim


def unpack_depth(transport):
    """Return views of the proprio prefix and camera; caller validates dtype/shape."""
    return transport[:, :PROPRIO_DIM], transport[:, PROPRIO_DIM:].reshape(
        -1, *CAMERA_SHAPE
    )


def pack_depth(proprio, camera):
    """Pack camera in row-major order without changing gradients or device."""
    import torch

    return torch.cat((proprio, camera.flatten(1)), dim=1)


__all__ = [
    "PROPRIO_DIM",
    "CAMERA_SHAPE",
    "TRANSPORT_DIM",
    "DEPTH_FEATURE_DIM",
    "unpack_depth",
    "pack_depth",
    "encoder_feature_dim",
]


def encoder_feature_dim(kind: str) -> int:
    """Width of one fused row: proprio plus the image latent (111 for v1, 79 for PHP)."""
    return PROPRIO_DIM + encoder_latent_dim(kind)
