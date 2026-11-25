"""Scope: Depth transport composes RolloutStorage; camera/KD variants add columns without method overrides.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Collection columns detach; diagnostic metrics detach; update terms stay attached.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""

from __future__ import annotations

from scaldp.observations.temporal import WindowLayout
from scaldp.observations.window_buffer import WindowCarry, window_offsets

from dataclasses import dataclass, field

import torch

from scaldp.observations.depth_transport import (
    CAMERA_SHAPE,
    PROPRIO_DIM,
    TRANSPORT_DIM,
    pack_depth,
    unpack_depth,
)
from scaldp.trainers.storage.rollout import (
    RolloutBatch,
    RolloutStorage,
    allocate_guided_columns,
)


@dataclass
class DepthRolloutBatch(RolloutBatch):
    camera_observations: torch.Tensor = field(kw_only=True)
    next_camera_observations: torch.Tensor = field(kw_only=True)


@dataclass
class DepthGuidedRolloutBatch(RolloutBatch):
    camera_observations: torch.Tensor = field(kw_only=True)
    next_camera_observations: torch.Tensor = field(kw_only=True)
    teacher_actions: torch.Tensor
    teacher_valid: torch.Tensor


@dataclass
class DepthRoutedGuidedRolloutBatch(RolloutBatch):
    camera_observations: torch.Tensor = field(kw_only=True)
    next_camera_observations: torch.Tensor = field(kw_only=True)
    teacher_actions: torch.Tensor
    teacher_valid: torch.Tensor
    teacher_labels: torch.Tensor


class DepthTransport:
    """Packed camera validation and batch assembly, composed by rollout storage."""

    CAMERA_FIELDS = {"camera_observations", "next_camera_observations"}

    @staticmethod
    def validate_actor_dim(actor_dim):
        if actor_dim != PROPRIO_DIM:
            raise ValueError(f"depth storage requires actor_dim={PROPRIO_DIM}")

    @staticmethod
    def allocate(store):
        shape = (store.rollout_steps, store.num_envs, *CAMERA_SHAPE)
        store.camera_observations = torch.empty(
            shape, dtype=torch.float32, device=store.device
        )
        store.next_camera_observations = torch.empty_like(store.camera_observations)

    def expected_fields(self, expected):
        return expected - self.CAMERA_FIELDS

    def add(self, store, transition) -> None:
        if store.full:
            raise RuntimeError("rollout storage is full")
        expected = store.expected_transition_fields()
        if set(transition) != expected:
            raise ValueError(
                f"transition keys differ: expected {sorted(expected)}, got {sorted(transition)}"
            )
        columns = {}
        for key, camera_key in (
            ("actor_observations", "camera_observations"),
            ("next_actor_observations", "next_camera_observations"),
        ):
            packed = transition[key]
            if (
                not torch.is_tensor(packed)
                or packed.shape != (store.num_envs, TRANSPORT_DIM)
                or packed.dtype != torch.float32
            ):
                raise ValueError(
                    f"{key} must be fp32 ({store.num_envs},{TRANSPORT_DIM})"
                )
            packed = packed.detach()
            columns[key], columns[camera_key] = unpack_depth(packed)
        columns.update(
            {
                key: value
                for key, value in transition.items()
                if key not in {"actor_observations", "next_actor_observations"}
            }
        )
        for key, value in columns.items():
            target = getattr(store, key)[store.cursor]
            if (
                not torch.is_tensor(value)
                or value.shape != target.shape
                or value.dtype != target.dtype
            ):
                raise ValueError(
                    f"{key} must have shape {tuple(target.shape)} and dtype {target.dtype}"
                )
        for key, value in columns.items():
            getattr(store, key)[store.cursor].copy_(value.detach())
        store.cursor += 1

    @staticmethod
    def pack_batch(batch):
        batch.actor_observations = pack_depth(
            batch.actor_observations, batch.camera_observations
        )
        batch.next_actor_observations = pack_depth(
            batch.next_actor_observations, batch.next_camera_observations
        )
        return batch


_DEPTH_TRANSPORT = DepthTransport()


class DepthRolloutStorage(RolloutStorage):
    """Depth columns compose DepthTransport; returns and batches come from RolloutStorage."""

    batch_class = DepthRolloutBatch
    transport = _DEPTH_TRANSPORT
    _pack = staticmethod(pack_depth)  # Historical callable alias.


class DepthGuidedRolloutStorage(RolloutStorage):
    batch_class = DepthGuidedRolloutBatch
    transport = _DEPTH_TRANSPORT
    _pack = staticmethod(pack_depth)

    def __init__(
        self,
        rollout_steps,
        num_envs,
        actor_dim,
        critic_dim,
        action_dim,
        device,
        feature_dim=None,
    ):
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        allocate_guided_columns(self, action_dim, self.device, routed=False)


class DepthRoutedGuidedRolloutStorage(RolloutStorage):
    batch_class = DepthRoutedGuidedRolloutBatch
    transport = _DEPTH_TRANSPORT
    _pack = staticmethod(pack_depth)

    def __init__(
        self,
        rollout_steps,
        num_envs,
        actor_dim,
        critic_dim,
        action_dim,
        device,
        feature_dim=None,
    ):
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        allocate_guided_columns(self, action_dim, self.device, routed=True)


__all__ = [
    "DepthRolloutBatch",
    "DepthGuidedRolloutBatch",
    "DepthRoutedGuidedRolloutBatch",
    "DepthTransport",
    "DepthRolloutStorage",
    "DepthGuidedRolloutStorage",
    "DepthRoutedGuidedRolloutStorage",
]


@dataclass
class WindowDepthRolloutBatch(RolloutBatch):
    """The depth transition whose actor rows are flat WINDOWS (privfb PF3).

    ``actor_observations`` rows are ``(n-1)`` past rows followed by the raw
    newest packed row; ``next_actor_observations`` rows have the same shape
    around the window's next step (the terminal row at done steps, PF3 rule).
    There are no camera columns here: each raw frame is stored exactly once in
    the storage, and the past rows are collection-time embeddings plus proprio
    in ``embeddings`` mode.
    """


@dataclass
class WindowDepthGuidedRolloutBatch(RolloutBatch):
    teacher_actions: torch.Tensor
    teacher_valid: torch.Tensor


@dataclass
class WindowDepthRoutedGuidedRolloutBatch(RolloutBatch):
    teacher_actions: torch.Tensor
    teacher_valid: torch.Tensor
    teacher_labels: torch.Tensor


class WindowDepthTransport:
    """Window-specific collection, minibatches and extra checkpoint columns."""

    def __init__(self, layout):
        self.layout = layout

    def expected_fields(self, expected):
        return expected | (
            {"camera_embeddings"}
            if self.layout.history_storage == "embeddings"
            else set()
        )

    @staticmethod
    def state_fields(store):
        result = {"camera_observations": store.camera_observations.clone()}
        if store.embeddings is not None:
            result["embeddings"] = store.embeddings.clone()
        return result

    @staticmethod
    def restore_fields(store, state):
        store.camera_observations.copy_(state["camera_observations"])
        if store.embeddings is not None and "embeddings" in state:
            store.embeddings.copy_(state["embeddings"])

    @staticmethod
    def add(store, **transition: torch.Tensor) -> None:
        if store.full:
            raise RuntimeError("rollout storage is full")
        if store.cursor == 0:
            if store.carry is None:
                raise RuntimeError(
                    "window storage requires an attached carry before the first add"
                )
            store.begin_rollout(store.carry)
        expected = store.expected_transition_fields()
        if set(transition) != expected:
            raise ValueError(
                f"transition keys differ: expected {sorted(expected)}, got {sorted(transition)}"
            )
        packed = transition["actor_observations"]
        next_packed = transition["next_actor_observations"]
        for name, value in (
            ("actor_observations", packed),
            ("next_actor_observations", next_packed),
        ):
            if (
                not torch.is_tensor(value)
                or value.shape != (store.num_envs, TRANSPORT_DIM)
                or value.dtype != torch.float32
            ):
                raise ValueError(
                    f"{name} must be fp32 ({store.num_envs},{TRANSPORT_DIM})"
                )
        columns = {
            "actor_observations": packed[:, :PROPRIO_DIM],
            "camera_observations": packed[:, PROPRIO_DIM:].reshape(
                store.num_envs, *CAMERA_SHAPE
            ),
            # The post-reset next frame is deliberately not stored per step: at
            # every done step the next window is the post-reset window assembled
            # from row t+1 (PF3-fix ruling). Only the rollout-boundary next frame
            # (row T) is kept.
            "next_actor_observations": next_packed[:, :PROPRIO_DIM],
        }
        if store.embeddings is not None:
            columns["embeddings"] = transition["camera_embeddings"]
        columns.update(
            {
                key: value
                for key, value in transition.items()
                if key
                not in {
                    "actor_observations",
                    "next_actor_observations",
                    "camera_embeddings",
                }
            }
        )
        for key, value in columns.items():
            if value is None:
                # PF4a item 2: the window path leaves bootstrap_values to the
                # engine, which fills it once the carry has advanced. No
                # placeholder value is ever written.
                if key != "bootstrap_values":
                    raise ValueError(f"{key} must be a tensor, got None")
                continue
            target = getattr(store, key)[store.cursor]
            if (
                not torch.is_tensor(value)
                or value.shape != target.shape
                or value.dtype != target.dtype
            ):
                raise ValueError(
                    f"{key} must have shape {tuple(target.shape)} and dtype {target.dtype}"
                )
        for key, value in columns.items():
            if value is not None:
                getattr(store, key)[store.cursor].copy_(value.detach())
        if store.cursor == store.rollout_steps - 1:
            store.camera_observations[store.rollout_steps].copy_(
                next_packed[:, PROPRIO_DIM:].reshape(store.num_envs, *CAMERA_SHAPE)
            )
        store.cursor += 1

    @staticmethod
    def batches(store, minibatches, epochs, generator=None, loss_mask=None):
        if not store.full:
            raise RuntimeError("rollout is incomplete")
        total = store.rollout_steps * store.num_envs
        if minibatches > total or total % minibatches:
            raise ValueError(
                f"{total} samples cannot be split into {minibatches} equal minibatches"
            )
        passthrough = [
            name
            for name in (
                "critic_observations",
                "next_critic_observations",
                "actions",
                "rewards",
                "terminated",
                "truncated",
                "values",
                "bootstrap_values",
                "returns",
                "advantages",
                "episode_lengths",
                "next_features",
                "teacher_actions",
                "teacher_valid",
                "teacher_labels",
            )
            if getattr(store, name, None) is not None
        ]
        size = total // minibatches
        for _ in range(epochs):
            indices = torch.randperm(total, device=store.device, generator=generator)
            for start in range(0, total, size):
                chosen = indices[start : start + size]
                batch = store.batch_class(
                    actor_observations=store.windows(chosen),
                    next_actor_observations=store.windows(chosen, next_step=True),
                    **{
                        name: getattr(store, name).flatten(0, 1)[chosen]
                        for name in passthrough
                    },
                )
                if loss_mask is not None:
                    batch.loss_mask = loss_mask.flatten(0, 1)[chosen]
                yield batch


class WindowDepthRolloutStorage(RolloutStorage):
    batch_class = WindowDepthRolloutBatch

    def __init__(
        self,
        rollout_steps,
        num_envs,
        actor_dim,
        critic_dim,
        action_dim,
        device,
        feature_dim=None,
        *,
        layout: WindowLayout,
    ):
        if actor_dim != PROPRIO_DIM:
            raise ValueError(f"depth storage requires actor_dim={PROPRIO_DIM}")
        if layout.is_inert:
            raise ValueError("an inert window layout must use the legacy storage")
        self.window_transport = WindowDepthTransport(layout)
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        self.layout = layout
        # T+1 frame rows: obs_0..obs_T, where obs_T is the post-rollout frame the
        # last transition's next window needs (10.7 GB at 4096x128, PF0 §1).
        self.camera_observations = torch.empty(
            (rollout_steps + 1, num_envs, *CAMERA_SHAPE),
            dtype=torch.float32,
            device=self.device,
        )
        self.embeddings = (
            torch.empty(
                (rollout_steps + 1, num_envs, layout.cnn_width),
                dtype=torch.float32,
                device=self.device,
            )
            if layout.history_storage == "embeddings"
            else None
        )
        # T+1 embedding rows: rows 0..T-1 come from collection, row T is the
        # collection-time embedding of obs_T (written via
        # set_final_next_embedding). A done at t = T-1 makes the next window
        # repeat obs_T, and every repeated past row needs that embedding.
        self._final_next_embedding = False
        self.carry: WindowCarry | None = None  # attached by the engine
        self.snapshot_rows: torch.Tensor | None = None
        self.snapshot_proprio: torch.Tensor | None = None
        self.snapshot_ep_start: torch.Tensor | None = None
        self.snapshot_oldest_global = 0
        self._ep_table: torch.Tensor | None = None

    @torch.no_grad()
    def begin_rollout(self, carry: WindowCarry) -> None:
        """Attach the carry and snapshot it before the rollout's first push."""
        self.carry = carry
        self.snapshot_rows = carry.rows.clone()
        self.snapshot_proprio = (
            carry.proprio.clone() if carry.proprio is not None else None
        )
        self.snapshot_ep_start = carry.ep_start.clone()
        self.snapshot_oldest_global = carry.oldest_global
        self._ep_table = None
        self._final_next_embedding = False

    @torch.no_grad()
    def set_final_next_embedding(self, embedding: torch.Tensor) -> None:
        """Store the collection-time embedding of ``obs_T`` (PF4a F1).

        A done at the last rollout step repeats ``obs_T`` through every past
        row of the next window, and each past row carries the collection-time
        embedding beside the proprio row. The engine computes it once per
        rollout (memoised) and calls this before ``windows()`` runs.
        """
        if self.embeddings is None:
            raise RuntimeError("frames mode stores no embeddings")
        if (
            not torch.is_tensor(embedding)
            or embedding.shape != (self.num_envs, self.layout.cnn_width)
            or embedding.dtype != torch.float32
        ):
            raise ValueError(
                f"final next embedding must be fp32 ({self.num_envs},{self.layout.cnn_width})"
            )
        self.embeddings[self.rollout_steps].copy_(embedding.detach())
        self._final_next_embedding = True

    def _roll_rows(self, step_idx: torch.Tensor, envs: torch.Tensor) -> torch.Tensor:
        """Raw packed rows (..., 5093) for rollout-axis step indices.

        ``step_idx`` may reach ``rollout_steps``: that row is the post-rollout
        frame ``obs_T``, whose proprio is the last transition's next proprio and
        whose frame is the extra ``camera_observations`` row.
        """
        assert self.snapshot_rows is not None
        step = step_idx.clamp(min=0, max=self.rollout_steps)
        last = step == self.rollout_steps
        safe = step.clamp(max=self.rollout_steps - 1)
        proprio = self.actor_observations[safe, envs]
        if bool(last.any()):
            proprio = torch.where(
                last.unsqueeze(-1),
                self.next_actor_observations[self.rollout_steps - 1, envs],
                proprio,
            )
        frame = self.camera_observations[step, envs].flatten(start_dim=-3)
        return torch.cat((proprio, frame), dim=-1)

    def _past_rows_at(self, idx: torch.Tensor, envs: torch.Tensor) -> torch.Tensor:
        """Gather (m, k) extended-axis row indices into rows (m, k, row_width).

        Extended index ``i < capacity`` reads pre-rollout snapshot row ``i``;
        ``i >= capacity`` reads rollout step ``i - capacity`` of the row's own
        env. The env column comes from the caller for BOTH segments -- the
        extended axis is per-sample time, not flattened (t, env) space.
        """
        assert self.snapshot_rows is not None
        capacity = self.snapshot_rows.shape[0]
        snap_pos = idx.clamp(max=capacity - 1)
        if self.embeddings is not None:
            assert self.snapshot_proprio is not None
            # PF4a F1: a done at t = T-1 repeats the post-reset row obs_T, so
            # the gather must read row T (proprio from the last transition's
            # next row, embedding of obs_T) instead of clamping onto the
            # terminal row T-1.
            roll_pos = idx - capacity
            at_end = roll_pos == self.rollout_steps
            safe = roll_pos.clamp(min=0, max=self.rollout_steps - 1)
            snap = torch.cat(
                (
                    self.snapshot_proprio[snap_pos, envs],
                    self.snapshot_rows[snap_pos, envs],
                ),
                dim=-1,
            )
            roll = torch.cat(
                (self.actor_observations[safe, envs], self.embeddings[safe, envs]),
                dim=-1,
            )
            if bool(at_end.any()):
                if not self._final_next_embedding:
                    raise RuntimeError(
                        "the post-reset row obs_T needs its collection-time embedding; "
                        "call set_final_next_embedding before windows()"
                    )
                final = torch.cat(
                    (
                        self.next_actor_observations[self.rollout_steps - 1, envs],
                        self.embeddings[self.rollout_steps, envs],
                    ),
                    dim=-1,
                )
                roll = torch.where(at_end.unsqueeze(-1), final, roll)
        else:
            snap = self.snapshot_rows[snap_pos, envs]
            roll = self._roll_rows(idx - capacity, envs)
        from_snapshot = (idx < capacity).unsqueeze(-1)
        return torch.where(from_snapshot, snap, roll)

    def windows(self, chosen: torch.Tensor, *, next_step: bool = False) -> torch.Tensor:
        """Flat windows for flattened transition indices (m,) (privfb PF3).

        Window rows are oldest first, offsets ``0, k, ..., (n-1)k`` around the
        window's time, clamped to the episode start (``repeat_first``).
        ``next_step=True`` builds the soft-target windows: centred at ``t+1``
        with the episode start of step ``t+1`` -- exactly the window the acting
        call at t+1 sees. At every done step (termination or truncation) that
        episode start is ``t+1``, so the window is a fresh episode of
        ``repeat_first`` on the post-reset frame (PF3-fix ruling: the next
        window pairs with the post-reset critic row like legacy). The rollout
        boundary keeps ``obs_T`` as row T.
        """
        if self.cursor != self.rollout_steps:
            raise RuntimeError("windows need a complete rollout")
        assert self.snapshot_rows is not None and self.snapshot_ep_start is not None
        device = self.device
        m = chosen.shape[0]
        t = (chosen // self.num_envs).to(device)
        e = (chosen % self.num_envs).to(device)
        dones = self.terminated | self.truncated
        self._rebuild_tables()
        assert self._ep_table is not None
        if next_step:
            times = t + 1
        else:
            times = t
        n, stride = self.layout.n_frames, self.layout.stride
        capacity = self.snapshot_rows.shape[0]
        base = self.snapshot_oldest_global
        time_ext = capacity + times
        if next_step:
            # PF4a: the done branch clamps to the post-reset row's EXTENDED
            # index. The local step index t+1 used to be compared against the
            # global _ep_table, which silently under-clamped every done rebuild
            # after the first rollout (g0 != 0).
            ep_start_ext = torch.where(
                dones[t, e], time_ext, self._ep_table[t, e] - base
            )
        else:
            ep_start_ext = self._ep_table[t, e] - base
        offsets = window_offsets(
            n,
            stride,
            include_now=self.layout.history_storage == "frames",
            device=time_ext.device,
        )
        idx = torch.maximum(
            time_ext.unsqueeze(1) - offsets.unsqueeze(0), ep_start_ext.unsqueeze(1)
        )
        envs2 = e.unsqueeze(1).expand(m, idx.shape[1])
        rows = self._past_rows_at(idx, envs2)
        if self.layout.history_storage == "frames":
            return rows.reshape(m, -1)
        # Embeddings mode: past rows only from the gather; the newest row is the
        # raw packed row at ``times``, re-encoded with gradient downstream.
        newest = self._roll_rows(times, e)
        return torch.cat((rows.reshape(m, -1), newest), dim=-1)

    def _rebuild_tables(self) -> None:
        """Episode-start table (global steps), cached per rollout."""
        from scaldp.observations.inputs import episode_start

        if self._ep_table is not None:
            return
        assert self.snapshot_rows is not None and self.snapshot_ep_start is not None
        dones = self.terminated | self.truncated
        capacity = self.snapshot_rows.shape[0]
        g0 = self.snapshot_oldest_global + capacity  # global index of rollout row 0
        self._ep_table = episode_start(dones, carry=self.snapshot_ep_start - g0) + g0


class WindowDepthGuidedRolloutStorage(RolloutStorage):
    batch_class = WindowDepthGuidedRolloutBatch

    def __init__(
        self,
        rollout_steps,
        num_envs,
        actor_dim,
        critic_dim,
        action_dim,
        device,
        feature_dim=None,
        *,
        layout: WindowLayout,
    ):
        if actor_dim != PROPRIO_DIM:
            raise ValueError(f"depth storage requires actor_dim={PROPRIO_DIM}")
        if layout.is_inert:
            raise ValueError("an inert window layout must use the legacy storage")
        self.window_transport = WindowDepthTransport(layout)
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        self.layout = layout
        # T+1 frame rows: obs_0..obs_T, where obs_T is the post-rollout frame the
        # last transition's next window needs (10.7 GB at 4096x128, PF0 §1).
        self.camera_observations = torch.empty(
            (rollout_steps + 1, num_envs, *CAMERA_SHAPE),
            dtype=torch.float32,
            device=self.device,
        )
        self.embeddings = (
            torch.empty(
                (rollout_steps + 1, num_envs, layout.cnn_width),
                dtype=torch.float32,
                device=self.device,
            )
            if layout.history_storage == "embeddings"
            else None
        )
        # T+1 embedding rows: rows 0..T-1 come from collection, row T is the
        # collection-time embedding of obs_T (written via
        # set_final_next_embedding). A done at t = T-1 makes the next window
        # repeat obs_T, and every repeated past row needs that embedding.
        self._final_next_embedding = False
        self.carry: WindowCarry | None = None  # attached by the engine
        self.snapshot_rows: torch.Tensor | None = None
        self.snapshot_proprio: torch.Tensor | None = None
        self.snapshot_ep_start: torch.Tensor | None = None
        self.snapshot_oldest_global = 0
        self._ep_table: torch.Tensor | None = None
        allocate_guided_columns(self, action_dim, self.device, routed=False)

    begin_rollout = WindowDepthRolloutStorage.begin_rollout
    set_final_next_embedding = WindowDepthRolloutStorage.set_final_next_embedding
    _roll_rows = WindowDepthRolloutStorage._roll_rows
    _past_rows_at = WindowDepthRolloutStorage._past_rows_at
    windows = WindowDepthRolloutStorage.windows
    _rebuild_tables = WindowDepthRolloutStorage._rebuild_tables


class WindowDepthRoutedGuidedRolloutStorage(RolloutStorage):
    batch_class = WindowDepthRoutedGuidedRolloutBatch

    def __init__(
        self,
        rollout_steps,
        num_envs,
        actor_dim,
        critic_dim,
        action_dim,
        device,
        feature_dim=None,
        *,
        layout: WindowLayout,
    ):
        if actor_dim != PROPRIO_DIM:
            raise ValueError(f"depth storage requires actor_dim={PROPRIO_DIM}")
        if layout.is_inert:
            raise ValueError("an inert window layout must use the legacy storage")
        self.window_transport = WindowDepthTransport(layout)
        super().__init__(
            rollout_steps,
            num_envs,
            actor_dim,
            critic_dim,
            action_dim,
            device,
            feature_dim=feature_dim,
        )
        self.layout = layout
        # T+1 frame rows: obs_0..obs_T, where obs_T is the post-rollout frame the
        # last transition's next window needs (10.7 GB at 4096x128, PF0 §1).
        self.camera_observations = torch.empty(
            (rollout_steps + 1, num_envs, *CAMERA_SHAPE),
            dtype=torch.float32,
            device=self.device,
        )
        self.embeddings = (
            torch.empty(
                (rollout_steps + 1, num_envs, layout.cnn_width),
                dtype=torch.float32,
                device=self.device,
            )
            if layout.history_storage == "embeddings"
            else None
        )
        # T+1 embedding rows: rows 0..T-1 come from collection, row T is the
        # collection-time embedding of obs_T (written via
        # set_final_next_embedding). A done at t = T-1 makes the next window
        # repeat obs_T, and every repeated past row needs that embedding.
        self._final_next_embedding = False
        self.carry: WindowCarry | None = None  # attached by the engine
        self.snapshot_rows: torch.Tensor | None = None
        self.snapshot_proprio: torch.Tensor | None = None
        self.snapshot_ep_start: torch.Tensor | None = None
        self.snapshot_oldest_global = 0
        self._ep_table: torch.Tensor | None = None
        allocate_guided_columns(self, action_dim, self.device, routed=True)

    begin_rollout = WindowDepthRolloutStorage.begin_rollout
    set_final_next_embedding = WindowDepthRolloutStorage.set_final_next_embedding
    _roll_rows = WindowDepthRolloutStorage._roll_rows
    _past_rows_at = WindowDepthRolloutStorage._past_rows_at
    windows = WindowDepthRolloutStorage.windows
    _rebuild_tables = WindowDepthRolloutStorage._rebuild_tables


__all__ += [
    "WindowDepthTransport",
    "WindowDepthRolloutBatch",
    "WindowDepthGuidedRolloutBatch",
    "WindowDepthRoutedGuidedRolloutBatch",
    "WindowDepthRolloutStorage",
    "WindowDepthGuidedRolloutStorage",
    "WindowDepthRoutedGuidedRolloutStorage",
]
