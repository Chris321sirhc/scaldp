"""Scope: History-stamped policy input windows and episode resets during evaluation.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

Eval-side window assembly for history-stamped depth actors (privfb PF4a 3).

A schema-3 checkpoint stamps its window (``observation.history``); scoring it
needs the same window the trainer collected: the flat actor input is
``(n-1)`` past rows followed by the raw newest packed row (PF0 §2). This module
rebuilds that window per env through a :class:`WindowCarry`, mirroring the
collection side (``trudi/base/engine.py:BaseTrainer._collection_window``):
rows are normalised packed rows, the past rows carry the frozen CNN embeddings
in ``embeddings`` mode and the raw rows in ``frames`` mode, and episode resets
use ``repeat_first`` -- ``reset(env_ids)`` starts a fresh episode at the next
row, which the PF1 clamp turns into a window that repeats its first frame.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM
from scaldp.observations.temporal import WindowLayout
from scaldp.observations.window_buffer import WindowCarry, window_offsets

HISTORY_STAMP_KEYS = ("history_steps", "history_stride", "history_storage", "temporal")


def window_layout_from_stamp(
    history: Any, encoder: str = "conv_elu_gap_v1"
) -> WindowLayout:
    """Rebuild the runtime window layout from a schema-3 history stamp.

    The stamp is the authority (``depth_policy_schema`` writes it from the
    resolved config), so a loader needs nothing else to reconstruct the actor's
    input contract. ``encoder`` is the depth-encoder schema id from the checkpoint's
    architecture record; it sets the fused row width.
    """
    if not isinstance(history, Mapping) or set(history) != set(HISTORY_STAMP_KEYS):
        raise ValueError(
            f"history stamp must have exactly {list(HISTORY_STAMP_KEYS)}, got {history!r}"
        )
    return WindowLayout(
        n_frames=int(history["history_steps"]),
        stride=int(history["history_stride"]),
        history_storage=str(history["history_storage"]),
        temporal=str(history["temporal"]),
        encoder=encoder,
    )


class WindowEvalPredictor:
    """Per-env window carry in front of a window ``DiffusionActor``.

    ``__call__(groups)`` sees one observation batch per env-step and returns
    actions; the carry survives across calls. ``reset(env_ids=None)`` marks the
    next row of those envs as a fresh episode start, so its window repeats the
    post-reset frame (``repeat_first``, the rule the trainer implements through
    the carry's done handling). Eval callers reset at episode/batch boundaries:
    the eval adapter does it on the actor-seed change, the post-hoc depth runner
    through ``act.reset``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        normalizer: torch.nn.Module,
        layout: WindowLayout,
        *,
        sampler: str = "ode",
        generator: torch.Generator | None = None,
    ) -> None:
        if layout.is_inert:
            raise ValueError("an inert window layout needs no window carry")
        self.model = model
        self.normalizer = normalizer
        self.layout = layout
        self.sampler = sampler
        self.generator = generator
        self.carry: WindowCarry | None = None

    def reset(self, env_ids: Any = None) -> None:
        """Start a fresh episode at the next row of ``env_ids`` (all by default)."""
        if self.carry is None:
            return  # the first push backfills every slot (repeat_first)
        if env_ids is None:
            ids = torch.arange(self.carry.num_envs, device=self.carry.device)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.carry.device)
        self.carry.ep_start[ids] = self.carry.newest_global + 1

    def _second(self, packed: torch.Tensor) -> torch.Tensor:
        if self.layout.history_storage != "embeddings":
            return packed
        return self.model.encode_history_frame(packed)

    def _window(self, packed: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """The collection-side window (engine._collection_window), verbatim."""
        carry = self.carry
        assert carry is not None
        proprio = packed[:, :PROPRIO_DIM]
        if not carry.initialized:
            carry.initialize(proprio, second, global_index=-1)
        global_step = carry.newest_global + 1
        capacity = carry.capacity
        ep_ring = (carry.ep_start - (global_step - capacity)).clamp(min=0, max=capacity)
        time_ext = torch.full(
            (packed.shape[0],), capacity, dtype=torch.long, device=packed.device
        )
        offsets = window_offsets(
            carry.layout.n_frames, carry.layout.stride, device=carry.device
        )
        current_row = (
            torch.cat((proprio, second), dim=-1)
            if carry.proprio is not None
            else packed
        )
        past = carry.past_rows(time_ext, ep_ring, offsets, current=current_row)
        return torch.cat((past.reshape(packed.shape[0], -1), packed), dim=-1)

    def __call__(
        self,
        groups: Mapping[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        actor, camera = groups["actor"], groups["camera"]
        if (
            not torch.is_tensor(actor)
            or actor.ndim != 2
            or actor.shape[1] != PROPRIO_DIM
            or not torch.is_tensor(camera)
            or camera.ndim != 4
            or tuple(camera.shape[1:]) != CAMERA_SHAPE
            or actor.shape[0] != camera.shape[0]
            or actor.device != camera.device
        ):
            raise ValueError("window eval requires actor (N,47) and camera (N,1,58,87)")
        packed = self.normalizer(torch.cat((actor, camera.flatten(1)), dim=1))
        if self.carry is not None and self.carry.num_envs != packed.shape[0]:
            # PF4-fix A B1: eval batches are not all the same size -- the last
            # plan_batches batch is shorter (eval/interfaces.py:218). A new env
            # count means a new batch of fresh trials, so the carry is dropped
            # and rebuilt; its first push backfills every slot (repeat_first).
            self.carry = None
        if self.carry is None:
            self.carry = WindowCarry(self.layout, packed.shape[0], packed.device)
        second = self._second(packed)
        window = self._window(packed, second)
        actions = self.model.sample(
            window, sampler=self.sampler, generator=generator or self.generator
        )
        self.carry.push(
            packed[:, :PROPRIO_DIM],
            second,
            torch.zeros(packed.shape[0], dtype=torch.bool, device=packed.device),
            global_index=self.carry.newest_global + 1,
        )
        return actions


__all__ = ["window_layout_from_stamp", "WindowEvalPredictor", "HISTORY_STAMP_KEYS"]
