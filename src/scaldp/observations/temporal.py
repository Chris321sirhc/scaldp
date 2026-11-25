"""Scope: Frozen window layouts and temporal output widths.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

Student temporal heads over a window of per-frame rows (privfb PF0 §2.3).

Each window row ``x_i`` is ``[proprio_i (47) | cnn_i]``, oldest first. The
image latent is 64 for the ``conv_elu_gap_v1`` encoder (row 111) and 32 for the
shared ``php_small_v1`` encoder (row 79). A head summarises the rows into the
vector the score MLP consumes (widths below are v1 / php_small_v1):

- ``none``: today's path -- the newest row, width 111 / 79.
- ``mean``: the mean over the window rows, width 111 / 79.
- ``tconv``: Conv1d(row->64, k3, s2) + ELU, Conv1d(64->64, k3, s2) + ELU, mean
  over time -> 64; output ``[proprio_now, cnn_now, summary]`` = 175 / 143.
  Head params: 21,376 + 12,352 = 33,728 / 15,232 + 12,352 = 27,584.
- ``gru``: GRU(row->128) over the rows, last hidden; output
  ``[proprio_now, cnn_now, hidden]`` = 239 / 207.
  Head params: 3*(111*128 + 128*128 + 2*128) = 92,544 / 80,256.
"""

from __future__ import annotations

from dataclasses import dataclass


from scaldp.observations.depth_transport import TRANSPORT_DIM
from scaldp.observations.depth_encoder_ids import (
    ENCODER_V1,
    check_encoder_kind,
    encoder_latent_dim,
)

ROW_WIDTH = (
    111  # v1 row: proprio 47 + cnn embedding 64; WindowLayout.row_width is per encoder
)
PROPRIO_WIDTH = 47
CNN_WIDTH = 64  # v1 latent; the tconv conv width stays 64 for every encoder
SUMMARY_WIDTH = 64
GRU_HIDDEN = 128


@dataclass(frozen=True)
class WindowLayout:
    """The runtime window contract an actor is built for.

    ``n_frames`` is the compiled window length (PF1 ``resolve_history``);
    ``history_storage`` selects the embeddings or frames pipeline; ``temporal``
    selects the head. A layout is *inert* -- today's code path, byte for byte --
    when the window is one frame (no look-back) or the head is ``none`` (the
    head would ignore the window anyway). Inert layouts are never constructed;
    :func:`~trudi.observations.window_buffer.resolve_window_layout` returns
    ``None`` for them (pf3.md: "n=1 / no observations block / temporal none:
    bit-identical behaviour to today").
    """

    n_frames: int
    stride: int
    history_storage: str
    temporal: str
    encoder: str = ENCODER_V1

    def __post_init__(self) -> None:
        check_encoder_kind(self.encoder)
        if self.n_frames < 1:
            raise ValueError(f"n_frames must be >= 1, got {self.n_frames}")
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.history_storage not in ("embeddings", "frames"):
            raise ValueError(f"unknown history_storage {self.history_storage!r}")
        if self.temporal not in ("none", "tconv", "gru", "mean"):
            raise ValueError(f"unknown temporal head {self.temporal!r}")
        # Two Conv1d(k=3, s=2) stages over the time axis: the second stage needs
        # >= 3 inputs, so the window needs >= 7 rows before a tconv head can emit
        # its mean-over-time summary.
        if self.temporal == "tconv" and self.n_frames < 7:
            raise ValueError(
                f"temporal head tconv needs n_frames >= 7, got {self.n_frames}"
            )

    @property
    def is_inert(self) -> bool:
        return self.n_frames == 1 or self.temporal == "none"

    @property
    def cnn_width(self) -> int:
        """Image-latent width of the layout's encoder."""
        return encoder_latent_dim(self.encoder)

    @property
    def row_width(self) -> int:
        """Fused row width: proprio plus the image latent (111 or 79)."""
        return PROPRIO_WIDTH + self.cnn_width

    @property
    def past_width(self) -> int:
        """Width of one stored past row: a fused row (embeddings) or the raw packed frame."""
        return TRANSPORT_DIM if self.history_storage == "frames" else self.row_width

    @property
    def score_width(self) -> int:
        return head_output_width(self.temporal, self.encoder)

    @property
    def actor_input_width(self) -> int:
        """Width of the flat observation tensor the actor consumes."""
        if self.is_inert:
            return TRANSPORT_DIM
        return (self.n_frames - 1) * self.past_width + TRANSPORT_DIM


def head_output_width(kind: str, encoder: str = ENCODER_V1) -> int:
    latent = encoder_latent_dim(encoder)
    if kind in ("none", "mean"):
        return PROPRIO_WIDTH + latent
    if kind == "tconv":
        return PROPRIO_WIDTH + latent + SUMMARY_WIDTH
    return PROPRIO_WIDTH + latent + GRU_HIDDEN


__all__ = [
    "WindowLayout",
    "head_output_width",
    "ROW_WIDTH",
    "PROPRIO_WIDTH",
    "CNN_WIDTH",
    "SUMMARY_WIDTH",
    "GRU_HIDDEN",
]
