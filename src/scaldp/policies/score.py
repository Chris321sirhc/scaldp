"""Scope: Time-conditioned denoising score; composes mlp.py, time.py and depth.py,
and inherits torch.nn.Module registration.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Latent (B,A), observation (B,O) or packed depth, step scalar/(B,) to (B,A).
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: nn.Linear constructors consume the global torch stream in historical order; forward draws nothing.
Gradients: Forward retains gradients; hl_gauss targets use caller detach policy.
State identity: Historical attribute names, constructor order and buffer names remain unchanged.
Configuration: Existing widths, layers, activation, time and support options.
"""

from __future__ import annotations

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM
from scaldp.observations.depth_encoder_ids import ENCODER_V1
from scaldp.policies.temporal import TemporalHead
from scaldp.observations.temporal import WindowLayout

import math
import torch
from torch import nn
from torch.nn import functional as F
from scaldp.policies.mlp import _mlp
from scaldp.policies.time import FourierTimeCoder, timestep_embedding
from scaldp.policies.depth import DepthEncoder
from scaldp.observations.depth_transport import (
    CAMERA_SHAPE,
    DEPTH_FEATURE_DIM,
    PROPRIO_DIM,
)


class TimeConditionedScore(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        width: int = 512,
        layers: int = 3,
        *,
        source_aligned: bool = True,
        activation: type[nn.Module] = nn.SiLU,
        time_embedding: str = "sinusoidal",
        output_clip: float | None = None,
        camera_shape: tuple[int, int, int] | None = None,
        window: WindowLayout | None = None,
        encoder_kind: str = ENCODER_V1,
    ) -> None:
        super().__init__()
        self.output_clip = output_clip
        self.depth_encoder: DepthEncoder | None = None
        self.window: WindowLayout | None = None
        self.temporal_head: TemporalHead | None = None
        score_observation_dim = observation_dim
        if camera_shape is not None:
            if tuple(camera_shape) != CAMERA_SHAPE or observation_dim != PROPRIO_DIM:
                raise ValueError(
                    f"depth score requires observation_dim=47 and camera_shape={CAMERA_SHAPE}"
                )
            self.depth_encoder = DepthEncoder(encoder_kind)
            score_observation_dim = self.depth_encoder.feature_dim
        if window is not None:
            if camera_shape is None:
                raise ValueError("a window score requires the camera path")
            if window.is_inert:
                raise ValueError(
                    "an inert window layout must not be constructed; keep the legacy path"
                )
            if window.encoder != encoder_kind:
                raise ValueError(
                    f"window layout encoder {window.encoder!r} disagrees with depth encoder {encoder_kind!r}"
                )
            self.window = window
            self.temporal_head = TemporalHead(window.temporal, window.encoder)
            score_observation_dim = self.temporal_head.output_width
        if time_embedding == "fourier_mlp":
            self.time_coder: FourierTimeCoder | None = FourierTimeCoder()
            self.time_dim = 16
        elif time_embedding == "sinusoidal":
            self.time_coder = None
            self.time_dim = 32
        else:
            raise ValueError(f"unknown time_embedding {time_embedding!r}")
        # The archive's three-layer control trunk has exactly one LayerNorm: after
        # its second hidden linear. The legacy path deliberately keeps the old
        # unnormalised graph for evaluation-only checkpoint loading.
        self.net = _mlp(
            score_observation_dim + action_dim + self.time_dim,
            action_dim,
            width,
            layers,
            norm=nn.LayerNorm if source_aligned else None,
            norm_positions={1} if source_aligned else set(),
            output_init=1e-8 if source_aligned else None,
            activation=activation,
        )

    def forward(
        self,
        latent: torch.Tensor,
        observation: torch.Tensor,
        step: torch.Tensor | int,
        depth_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not torch.is_tensor(step):
            step = torch.full((latent.shape[0],), float(step), device=latent.device)
        elif step.ndim == 0:
            step = step.expand(latent.shape[0])
        if self.time_coder is None:
            # Keep this call form for legacy actor samples, whose historical actions
            # are asserted bit-for-bit by the v1/v2 evaluation contract.
            time = timestep_embedding(step.to(latent.device), self.time_dim)
        else:
            time = self.time_coder(step.to(latent.device))
        if self.window is not None:
            score_input = self._window_score_input(observation, depth_features)
        else:
            if depth_features is not None:
                raise ValueError("depth_features apply to window scores only")
            if self.depth_encoder is not None:
                # Legacy path, unchanged: the encoder runs inside every call so
                # the no-history numerics stay bit-identical.
                observation = self.depth_encoder(observation)
            score_input = observation
        output = self.net(torch.cat((latent, score_input, time), dim=-1))
        if self.output_clip is not None:
            output = torch.clamp(output, -self.output_clip, self.output_clip)
        return output

    def _window_score_input(
        self, observation: torch.Tensor, depth_features: torch.Tensor | None
    ) -> torch.Tensor:
        assert self.window is not None and self.temporal_head is not None
        n = self.window.n_frames
        batch = observation.shape[0]
        if self.window.history_storage == "frames":
            if depth_features is None:
                depth_features = self.encode_observation(observation)
            rows = depth_features
            proprio_now, cnn_now = rows[:, -1, :PROPRIO_DIM], rows[:, -1, PROPRIO_DIM:]
            return self.temporal_head(rows, proprio_now, cnn_now)
        # Embeddings mode: (n-1) detached fused past rows (behaviour-policy
        # embeddings from collection time) followed by the raw newest row,
        # which is encoded here WITH gradient -- history_grad=current_only.
        row_width = self.window.row_width
        split = (n - 1) * row_width
        past = observation[:, :split].reshape(batch, n - 1, row_width)
        now_row = (
            depth_features
            if depth_features is not None
            else self.encode_observation(observation)
        )
        rows = torch.cat((past, now_row.unsqueeze(1)), dim=1)
        return self.temporal_head(
            rows, now_row[:, :PROPRIO_DIM], now_row[:, PROPRIO_DIM:]
        )

    def encode_observation(self, observation: torch.Tensor) -> torch.Tensor:
        """Encode the window once for reuse across the denoise steps (PF3 hoist).

        Returns the per-frame rows (B, n, row_width) in ``frames`` mode or the newest
        row (B, row_width) in ``embeddings`` mode -- exactly what
        :meth:`_window_score_input` consumes as ``depth_features``. The legacy
        path has no window and never calls this.
        """
        if self.window is None or self.depth_encoder is None:
            raise ValueError("encode_observation applies to window scores only")
        if self.window.history_storage == "frames":
            return self.depth_encoder.encode_window(observation, self.window.n_frames)
        return self.depth_encoder(
            observation[:, (self.window.n_frames - 1) * self.window.row_width :]
        )


__all__ = ["TimeConditionedScore"]
