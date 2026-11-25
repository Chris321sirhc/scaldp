"""Scope: Per-environment history carry, window layout compilation and storage estimates.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

Window carry (ring) and memory accounting for the depth student (privfb PF3).

Design (PF0 §2, binding memory condition): the rollout stores each raw depth
frame once, plus a per-step CNN embedding (64-d, or 32-d for the PHP encoder) when ``history_storage`` is
``embeddings``. The carry holds the last ``span-1`` rows and passes them across
rollout boundaries. Window indices reuse PF1's clamp rule with the
``repeat_first`` episode semantics: a done at step t means step t+1 starts a
new episode, and rows reaching before the episode start repeat its first row.

Extended-axis coordinates: one imaginary array ``[carry | rollout]`` of length
``(span-1) + T``. Carry row i has global index ``base_global + i``; rollout row
t has global index ``base_global + (span-1) + t``. Every index the window
gather produces stays inside the extended axis because the clamp target
``ep_start`` is itself a row in it (or older, in which case the gathered index
is non-negative on its own).
"""

from __future__ import annotations

import warnings

import torch

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM
from scaldp.observations.depth_encoder_ids import ENCODER_V1, ENCODER_PHP
from scaldp.observations.temporal import WindowLayout

FRAME_BYTES = CAMERA_SHAPE[0] * CAMERA_SHAPE[1] * CAMERA_SHAPE[2] * 4  # 20,184
# PF0 §1: CNN activations kept for backward, per frame:
# v1: (16*27*42 + 32*13*20 + 64*6*9) = 29,920 floats.
# php_small_v1 (padded convs): (16*29*44 + 32*15*22 + 64*8*11) + the 64-wide pooled
# vector and the 32-wide projection = 36,608 + 96 = 36,704 floats.
ACTIVATION_FLOATS_PER_FRAME = 29_920
EMBED_DIM = 64
ACTIVATION_FLOATS_BY_ENCODER = {ENCODER_V1: 29_920, ENCODER_PHP: 36_704}


def window_span(n_frames: int, stride: int) -> int:
    """Oldest-to-newest reach of the window in steps: ``(n-1)*stride + 1``."""
    if n_frames < 1 or stride < 1:
        raise ValueError("n_frames and stride must be >= 1")
    return (n_frames - 1) * stride + 1


def window_offsets(
    n_frames: int,
    stride: int,
    *,
    include_now: bool = False,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Window offsets oldest first: ``(n-1-j)*stride`` for j in 0..n-1.

    With ``include_now=False`` the newest (offset 0) entry is dropped: in the
    embeddings pipeline the newest row is handled separately -- it is
    re-encoded with gradient from its raw stored frame. ``device`` places the
    result next to the tensors it is subtracted from (PF4 KIT K1: a CPU
    default broke the CUDA gather).
    """
    count = n_frames if include_now else n_frames - 1
    return torch.tensor(
        [(n_frames - 1 - j) * stride for j in range(count)],
        dtype=torch.long,
        device=device,
    )


class WindowCarry:
    """Episode-aware ring of the last ``span-1`` rows, carried across rollouts.

    ``embeddings`` mode stores proprio (47) and the collection-time CNN
    embedding (64, or 32 for the PHP encoder) per row; ``frames`` mode stores the raw
    packed row (5093).
    ``ep_start`` tracks each env's current episode start in global step
    coordinates and moves to ``t+1`` exactly when step t reports a done.
    The ring is transient training state, like the rollout rows themselves.
    """

    def __init__(
        self, layout: WindowLayout, num_envs: int, device: torch.device | str
    ) -> None:
        if layout.is_inert:
            raise ValueError("an inert window layout needs no carry")
        if layout.history_storage not in ("embeddings", "frames"):
            raise ValueError(f"unknown history_storage {layout.history_storage!r}")
        self.layout = layout
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.capacity = window_span(layout.n_frames, layout.stride) - 1
        shape = (self.capacity, num_envs)
        self.proprio: torch.Tensor | None = None
        if layout.history_storage == "embeddings":
            self.proprio = torch.zeros(shape + (PROPRIO_DIM,), device=self.device)
            self.rows = torch.zeros(shape + (layout.cnn_width,), device=self.device)
        else:
            self.rows = torch.zeros(shape + (TRANSPORT_DIM,), device=self.device)
        self.ep_start = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.newest_global = 0
        self.initialized = False

    @torch.no_grad()
    def initialize(
        self, proprio: torch.Tensor, second: torch.Tensor, global_index: int
    ) -> None:
        """First-push backfill (mjlab semantics): the whole ring repeats row 0."""
        if self.initialized:
            raise RuntimeError("carry is already initialized")
        if self.proprio is not None:
            self.proprio.copy_(proprio.unsqueeze(0).expand(self.capacity, -1, -1))
        self.rows.copy_(second.unsqueeze(0).expand(self.capacity, -1, -1))
        self.ep_start.zero_()
        self.newest_global = int(global_index)
        self.initialized = True

    @torch.no_grad()
    def push(
        self,
        proprio: torch.Tensor,
        second: torch.Tensor,
        dones: torch.Tensor,
        global_index: int,
    ) -> None:
        """Roll the ring by one step and record the episode boundaries.

        ``proprio`` is (N, 47); ``second`` is the embedding (N, 64) in
        embeddings mode or the raw packed row (N, 5093) in frames mode (where
        ``proprio`` is ignored -- it already sits in the packed row's prefix).
        """
        if not self.initialized:
            raise RuntimeError("carry must be initialized before the first push")
        if self.proprio is not None:
            self.proprio[:-1].copy_(self.proprio[1:].clone())
        self.rows[:-1].copy_(self.rows[1:].clone())
        self._write_newest(proprio, second)
        # A done at step t means step t+1 starts a new episode.
        self.ep_start = torch.where(
            dones.to(self.device),
            torch.full_like(self.ep_start, int(global_index) + 1),
            self.ep_start,
        )
        self.newest_global = int(global_index)

    def _write_newest(self, proprio: torch.Tensor, second: torch.Tensor) -> None:
        if self.proprio is not None:
            self.proprio[-1].copy_(proprio)
        self.rows[-1].copy_(second)

    @property
    def oldest_global(self) -> int:
        """Global index of the oldest carry row (extended-axis zero)."""
        return self.newest_global - (self.capacity - 1)

    def env_index(self) -> torch.Tensor:
        return torch.arange(self.num_envs, device=self.device).unsqueeze(1)

    def past_rows(
        self,
        time_ext: torch.Tensor,
        ep_start_ext: torch.Tensor,
        offsets: torch.Tensor,
        current: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather past rows from the carry segment, oldest first.

        ``time_ext`` (N,) long: extended-axis index of the window's newest row.
        ``offsets`` (n-1,) long from :func:`window_offsets`. Each row index is
        clamped to ``ep_start_ext`` (``repeat_first``) and to the ring. The
        clamp can land ON the newest row (``idx == capacity``) when the episode
        starts at the current step: there is no ring content for it, so
        ``current`` -- the row at ``time_ext``, one (111 or 5093) row per env --
        fills those slots. Without it the clamp would silently read the last
        row of the PREVIOUS episode.
        """
        idx = torch.maximum(time_ext.unsqueeze(1) - offsets, ep_start_ext.unsqueeze(1))
        idx = idx.clamp(min=0, max=self.capacity)
        envs = self.env_index()
        ring_idx = idx.clamp(max=self.capacity - 1)
        if self.proprio is not None:
            proprio = self.proprio[ring_idx, envs]
            second = self.rows[ring_idx, envs]
            out = torch.cat((proprio, second), dim=-1)
        else:
            out = self.rows[ring_idx, envs]
        if current is not None:
            at_now = (idx >= self.capacity).unsqueeze(-1)
            out = torch.where(at_now, current.unsqueeze(1), out)
        return out


def resolve_window_layout(spec, encoder: str = ENCODER_V1):
    """Derive ``(WindowLayout | None, n_frames, stride)`` from a parsed PF1 spec.

    ``None`` means today's path, byte for byte: no ``observations`` block, every
    history disabled or compiled to one frame, or a ``none`` temporal head (the
    head would ignore the window, so the window is not built at all -- pf3.md's
    bit-identity clause). A non-inert layout requires every stream in
    ``observations.inputs.actor`` to share one enabled compiled window, and no
    other stream to carry an enabled history: the teacher always reads the
    current-step row (report PF0 §3) and the per-frame rows the temporal heads
    are pinned on are the fused rows (PF0 §2.3; 111-d, or 79-d for the PHP encoder), so mixed per-stream
    toggles (PF0 §2.4) are refused, not silently fused.
    """
    from scaldp.observations.specs import resolve_history

    if spec is None:
        return None, 0, 0
    temporal = spec.student_encoder.get("temporal", "none")
    storage_mode = spec.student_encoder.get("history_storage", "embeddings")
    enabled = {
        name: resolve_history(stream.history, spec.control_hz)
        for name, stream in spec.streams.items()
        if stream.history is not None and stream.history.enabled
    }
    if not enabled or temporal == "none":
        if not enabled:
            _warn_tconv_fallback(temporal, "no history stream is enabled")
        return None, 0, 0
    sizes = {(steps // n, n) for steps, n, _ in enabled.values()}
    if len(sizes) > 1:
        raise ValueError(
            f"enabled streams disagree on the compiled window: {sorted(sizes)}"
        )
    actor_streams = tuple(spec.inputs.get("actor", ()))
    if set(enabled) != set(actor_streams):
        raise ValueError(
            "a window run needs one shared history on exactly the actor input streams "
            f"{list(actor_streams)}; enabled={sorted(enabled)} (PF0 §2.4 per-stream toggles "
            "are not implemented -- the temporal heads are pinned on fused rows)"
        )
    ((stride_value, n_frames),) = sizes
    if n_frames == 1:
        # One frame is no look-back: bit-identical to today whatever the head.
        _warn_tconv_fallback(temporal, "the window compiles to 1 frame")
        return None, 0, 0
    layout = WindowLayout(
        n_frames=n_frames,
        stride=stride_value,
        history_storage=storage_mode,
        temporal=temporal,
        encoder=encoder,
    )
    return layout, n_frames, stride_value


def _warn_tconv_fallback(temporal: str, reason: str) -> None:
    """Open issue 2 (PF3-fix ruling): n=1 + tconv falls back to today's path.

    The fallback stays (bit-identity clause), but it is no longer silent: a
    config that asks for a tconv head and gets the plain encoder hears about it.
    """
    if temporal == "tconv":
        warnings.warn(
            "observations.student_encoder.temporal=tconv is not built: "
            f"{reason} and tconv needs >= 7 frames; the run is byte-identical "
            "to today's encoder path",
            stacklevel=3,
        )


def estimate_window_memory(
    spec,
    envs: int,
    rollout_steps: int,
    *,
    minibatch: int = 1024,
    encoder: str = ENCODER_V1,
) -> dict[str, int]:
    """Analytic device-memory components for one history configuration, in bytes.

    ``spec`` is a parsed PF1 ``ObservationSpec``. The compile follows PF0 §1/§2:
    each depth frame is 20,184 B fp32; the rollout stores current frames once
    (T+1 rows including the post-rollout row); the ring holds ``span-1`` rows;
    the embeddings column adds 64 floats per step; the window crossing a
    minibatch is ``minibatch`` flat windows; activation bytes count the CNN
    backward the mode actually keeps (every window frame in ``frames`` mode,
    only the newest frame in ``embeddings`` mode).

    PF3-fix (review N3) adds the transients the first accounting missed: the
    carry snapshot clone (``begin_rollout`` holds the ring twice), the per-step
    push clone (``WindowCarry.push`` clones a ring row each step), the NEXT
    minibatch window (``batches()`` materialises current and next together) and
    the gather transients (``_past_rows_at`` builds the snapshot gather and the
    rollout gather, then their ``torch.where`` merge). All analytic: the
    measured device peak is PF4's job (``torch.cuda.max_memory_allocated``).
    The PF0-table numbers are reproduced exactly by
    ``tests/trudi/test_depth_window_storage.py``.
    """
    if envs < 1 or rollout_steps < 1 or minibatch < 1:
        raise ValueError("envs, rollout_steps and minibatch must be positive")
    layout, _, _ = resolve_window_layout(spec, encoder=encoder)
    if layout is None or layout.is_inert:
        return {
            "frame_bytes": FRAME_BYTES,
            "window_span_bytes": 0,
            "ring_bytes": 0,
            "ring_proprio_bytes": 0,
            "snapshot_clone_bytes": 0,
            "push_transient_bytes": 0,
            "rollout_frames_bytes": 2 * rollout_steps * envs * FRAME_BYTES,
            "embeddings_bytes": 0,
            "minibatch_window_bytes": 2 * minibatch * TRANSPORT_DIM * 4,
            "minibatch_next_window_bytes": 0,
            "gather_transient_bytes": 0,
            "activation_bytes": 0,
        }
    n, stride = layout.n_frames, layout.stride
    span = window_span(n, stride)
    ring_rows = span - 1
    total_frames = envs * FRAME_BYTES
    if layout.history_storage == "frames":
        row_width = TRANSPORT_DIM
        gather_rows = n  # frames mode gathers the newest row too
        ring_bytes = ring_rows * total_frames
        ring_proprio_bytes = 0
        minibatch_window_bytes = minibatch * n * TRANSPORT_DIM * 4
        activation_bytes = (
            minibatch * n * ACTIVATION_FLOATS_BY_ENCODER[layout.encoder] * 4
        )
    else:
        row_width = layout.row_width
        gather_rows = n - 1  # the newest row is raw and gathered separately
        ring_bytes = ring_rows * envs * row_width * 4
        ring_proprio_bytes = ring_rows * envs * PROPRIO_DIM * 4
        minibatch_window_bytes = minibatch * ((n - 1) * row_width + TRANSPORT_DIM) * 4
        activation_bytes = minibatch * ACTIVATION_FLOATS_BY_ENCODER[layout.encoder] * 4
    # begin_rollout keeps the ring and its clone alive together; push clones one
    # ring row per step (the rows clone dominates the proprio clone).
    snapshot_clone_bytes = ring_bytes + ring_proprio_bytes
    push_transient_bytes = ring_rows * envs * row_width * 4
    # batches() holds the current and the next window at the same time.
    minibatch_next_window_bytes = minibatch_window_bytes
    # _past_rows_at: snapshot gather + rollout gather + their where-merge.
    gather_transient_bytes = 3 * minibatch * gather_rows * row_width * 4
    return {
        "frame_bytes": FRAME_BYTES,
        "window_span_bytes": span * total_frames,
        "ring_bytes": ring_bytes,
        "ring_proprio_bytes": ring_proprio_bytes,
        "snapshot_clone_bytes": snapshot_clone_bytes,
        "push_transient_bytes": push_transient_bytes,
        "rollout_frames_bytes": (rollout_steps + 1) * total_frames,
        "embeddings_bytes": rollout_steps * envs * layout.cnn_width * 4
        if layout.history_storage == "embeddings"
        else 0,
        "minibatch_window_bytes": minibatch_window_bytes,
        "minibatch_next_window_bytes": minibatch_next_window_bytes,
        "gather_transient_bytes": gather_transient_bytes,
        "activation_bytes": activation_bytes,
    }


__all__ = [
    "window_span",
    "window_offsets",
    "WindowCarry",
    "resolve_window_layout",
    "estimate_window_memory",
    "FRAME_BYTES",
    "ACTIVATION_FLOATS_PER_FRAME",
    "EMBED_DIM",
    "ACTIVATION_FLOATS_BY_ENCODER",
]
