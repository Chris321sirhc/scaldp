"""Scope: Torch-free depth encoder ids and latent widths.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

Depth encoder schema ids (torch-free, so the checkpoint registry can import them).

``conv_elu_gap_v1`` is the original encoder: three unpadded convs, global
average pool, 64-D latent, fused row 111. Every checkpoint written before PF6
carries it. ``php_small_v1`` is the shared encoder every new depth model uses:
PHP's small backbone exactly, 32-D latent, fused row 79.
"""

from __future__ import annotations

ENCODER_V1 = "conv_elu_gap_v1"
ENCODER_PHP = "php_small_v1"
ENCODER_LATENT_DIMS = {ENCODER_V1: 64, ENCODER_PHP: 32}


def check_encoder_kind(kind: str) -> str:
    if kind not in ENCODER_LATENT_DIMS:
        raise ValueError(
            f"unknown depth encoder {kind!r}; expected one of {sorted(ENCODER_LATENT_DIMS)}"
        )
    return kind


def encoder_latent_dim(kind: str) -> int:
    return ENCODER_LATENT_DIMS[check_encoder_kind(kind)]


__all__ = [
    "check_encoder_kind",
    "encoder_latent_dim",
    "ENCODER_V1",
    "ENCODER_PHP",
    "ENCODER_LATENT_DIMS",
]
