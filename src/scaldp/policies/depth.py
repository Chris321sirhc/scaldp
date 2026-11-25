"""Scope: Current-frame depth CNN execution; composes observations.depth_transport
and torch layers, and inherits torch.nn.Module registration.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Packed fp32 (B,5093) to (B,111); frame (B,1,58,87) to (B,64).
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: Conv2d constructors consume global torch RNG in historical order.
Gradients: CNN and proprio paths remain attached; no caches or implicit detach.
State identity: cnn sequential indices unchanged; actor retains forward_score.depth_encoder nesting.
Configuration: Fixed camera, channels and 64 feature outputs.
"""

from __future__ import annotations

from scaldp.observations.depth_encoder_ids import (
    ENCODER_LATENT_DIMS,
    ENCODER_PHP,
    ENCODER_V1,
    check_encoder_kind,
    encoder_latent_dim,
)

import math
import torch
from torch import nn
from torch.nn import functional as F
from scaldp.observations.depth_transport import (
    CAMERA_SHAPE,
    PROPRIO_DIM,
    TRANSPORT_DIM,
    unpack_depth,
)


class DepthEncoder(nn.Module):
    """Encode packed proprioception and normalized depth for the actor score."""

    def __init__(self, kind: str = ENCODER_V1) -> None:
        super().__init__()
        self.kind = check_encoder_kind(kind)
        self.latent_dim = encoder_latent_dim(kind)
        self.feature_dim = PROPRIO_DIM + self.latent_dim
        self.cnn = build_depth_cnn(kind)

    def forward(self, transport: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_tensor(transport)
            or transport.ndim != 2
            or transport.shape[1] != TRANSPORT_DIM
            or transport.dtype != torch.float32
        ):
            raise ValueError(
                f"depth transport must be fp32 (B,{TRANSPORT_DIM}); got "
                f"{getattr(transport, 'shape', None)} / "
                f"{getattr(transport, 'dtype', None)}"
            )
        proprio, image = unpack_depth(transport)
        return torch.cat((proprio, self.encode_frame(image)), dim=-1)

    def encode_frame(self, image: torch.Tensor) -> torch.Tensor:
        """Run the registered CNN on (B,1,58,87); preserve attached gradients."""
        return self.cnn(image)

    def encode_condition(self, transport: torch.Tensor) -> torch.Tensor:
        """Encode packed current observations inline; no memo or history."""
        return self(transport)

    def encode_window(
        self, flat: torch.Tensor, n_frames: int, *, chunk: int = 8192
    ) -> torch.Tensor:
        """Encode a flat (B, n*5093) frame window into per-frame rows (B, n, feature_dim).

        ``frames``-mode path: every window frame runs through the CNN with
        gradient. The batch is chunked so transient peaks stay bounded; each
        chunk's activations are retained for backward -- micro-batching bounds
        the transient, not the retained total (PF0 §1). Row order is sample
        major, frames oldest first, matching the flat window layout.
        """
        if (
            not torch.is_tensor(flat)
            or flat.ndim != 2
            or flat.dtype != torch.float32
            or flat.shape[1] != n_frames * TRANSPORT_DIM
        ):
            raise ValueError(
                f"frame window must be fp32 (B,{n_frames * TRANSPORT_DIM}); got "
                f"{getattr(flat, 'shape', None)} / {getattr(flat, 'dtype', None)}"
            )
        rows = flat.reshape(-1, TRANSPORT_DIM)
        encoded = [
            self.forward(rows[start : start + chunk])
            for start in range(0, rows.shape[0], chunk)
        ]
        return torch.cat(encoded, dim=0).reshape(
            flat.shape[0], n_frames, self.feature_dim
        )


__all__ = ["DepthEncoder", "DepthCnn", "build_depth_cnn"]


class DepthCnn(nn.Sequential):
    """Image (B,1,58,87) -> latent, the image half of a depth encoder.

    ``output_channels`` / ``output_dim`` follow the ``rsl_rl.modules.CNN``
    interface so ``rsl_rl.models.CNNModel(cnns=...)`` accepts it as a prebuilt
    encoder; the layer indices are the Sequential positions, so a state dict
    keys as ``0.weight``, ``2.weight``, ... for every schema.
    """

    def __init__(self, *layers, kind: str = ENCODER_V1, latent_dim: int = 64) -> None:
        # Keyword-only extras keep nn.Sequential slicing (which re-calls the class
        # with one OrderedDict) working.
        super().__init__(*layers)
        self.kind = kind
        self._latent_dim = latent_dim

    @property
    def output_channels(self) -> None:
        return None  # flattened

    @property
    def output_dim(self) -> int:
        return self._latent_dim


def build_depth_cnn(kind: str) -> DepthCnn:
    """The image-to-latent graph of schema ``kind`` (module docstring of depth_encoder_ids)."""
    check_encoder_kind(kind)
    if kind == ENCODER_V1:
        # Frozen: every pre-PF6 checkpoint is this graph, and the seeded init
        # hashes depend on its construction order.
        return DepthCnn(
            nn.Conv2d(1, 16, kernel_size=5, stride=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            kind=kind,
            latent_dim=64,
        )
    # PHP's DepthOnlyFCBackbone58x87Small (holosoma depth_backbone.py:50-77) with
    # num_frames=1: PyTorch default init, ELU output activation (its default when
    # output_activation is not "tanh"). 58x87 -> 29x44 -> 15x22 -> 8x11.
    return DepthCnn(
        nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
        nn.ELU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ELU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.ELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(start_dim=1),
        nn.Linear(64, 32),
        nn.ELU(),
        kind=kind,
        latent_dim=32,
    )
