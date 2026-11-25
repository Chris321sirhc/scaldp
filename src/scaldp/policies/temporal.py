"""Scope: Trainable temporal summaries of per-frame depth features.
Non-goals: No collection carry, environment or checkpoint admission.
Shapes: (B,N,row_width) -> (B,head_output_width).
Dtype/device: Follow input tensors and module placement.
RNG: Conv/GRU constructors draw in the privfb order.
Gradients: Retain attached current-frame and temporal paths.
State identity: Existing conv/gru parameter keys.
Configuration: none, mean, tconv or gru; explicit encoder schema.
"""

from __future__ import annotations
import torch
from torch import nn
from scaldp.observations.temporal import (
    PROPRIO_WIDTH,
    CNN_WIDTH,
    GRU_HIDDEN,
    head_output_width,
)
from scaldp.observations.depth_encoder_ids import (
    ENCODER_V1,
    check_encoder_kind,
    encoder_latent_dim,
)


class TemporalHead(nn.Module):
    """Summarise window rows (B, n, row_width) into the score-MLP input vector."""

    def __init__(self, kind: str, encoder: str = ENCODER_V1) -> None:
        super().__init__()
        if kind not in ("none", "mean", "tconv", "gru"):
            raise ValueError(f"unknown temporal head {kind!r}")
        self.kind = kind
        self.encoder = check_encoder_kind(encoder)
        self.row_width = PROPRIO_WIDTH + encoder_latent_dim(encoder)
        self.output_width = head_output_width(kind, encoder)
        if kind == "tconv":
            self.conv = nn.Sequential(
                nn.Conv1d(self.row_width, CNN_WIDTH, kernel_size=3, stride=2),
                nn.ELU(),
                nn.Conv1d(CNN_WIDTH, CNN_WIDTH, kernel_size=3, stride=2),
                nn.ELU(),
            )
        elif kind == "gru":
            self.gru = nn.GRU(self.row_width, GRU_HIDDEN, batch_first=True)

    def forward(
        self, rows: torch.Tensor, proprio_now: torch.Tensor, cnn_now: torch.Tensor
    ) -> torch.Tensor:
        if rows.ndim != 3 or rows.shape[-1] != self.row_width:
            raise ValueError(
                f"temporal head expects (B, n, {self.row_width}) rows, got {tuple(rows.shape)}"
            )
        if self.kind == "none":
            # Today's path: the newest row only. ``cnn_now`` must already be the
            # newest row's CNN feature, so this is the legacy single-row vector.
            return torch.cat((proprio_now, cnn_now), dim=-1)
        if self.kind == "mean":
            return rows.mean(dim=1)
        if self.kind == "tconv":
            summary = self.conv(rows.transpose(1, 2)).mean(dim=2)
            return torch.cat((proprio_now, cnn_now, summary), dim=-1)
        _, hidden = self.gru(rows)
        return torch.cat((proprio_now, cnn_now, hidden[-1]), dim=-1)


__all__ = ["TemporalHead"]
