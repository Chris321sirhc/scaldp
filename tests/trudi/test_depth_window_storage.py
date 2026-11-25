"""Window rebuild, carry and memory accounting (privfb PF3 + PF3-fix).

The reference in every rebuild test is brute force over a global per-env row
stream using PF1's ``window_indices`` rule: rows are oldest first at offsets
``0, k, ..., (n-1)k`` clamped to the episode start (``repeat_first``). The
stream's step T row is ``obs_T`` (the last transition's next row). The next
window at step t is the window the acting call at t+1 sees: centred at t+1, and
at every done step a fresh ``repeat_first`` on the post-reset frame (PF3-fix
ruling; the stream is self-consistent, next row of t == current row of t+1).
"""

from __future__ import annotations

import unittest

import torch

from scaldp.observations.depth_transport import PROPRIO_DIM, TRANSPORT_DIM
from scaldp.trainers.storage.depth import (
    WindowDepthGuidedRolloutStorage,
    WindowDepthRolloutStorage,
)
from scaldp.observations.inputs import window_indices
from scaldp.observations.temporal import WindowLayout
from scaldp.observations.window_buffer import (
    EMBED_DIM,
    FRAME_BYTES,
    WindowCarry,
    estimate_window_memory,
    resolve_window_layout,
    window_offsets,
    window_span,
)
from scaldp.observations.specs import parse_observation_block

T_STEPS = 5
N_ENVS = 3
# (step, env) pairs that end an episode (done = term | trunc). (T-1, 1) is the
# PF4a F1 case: a done at the LAST rollout step, where the next window must
# repeat the post-reset row obs_T in both storage modes.
DONES = {(1, 1), (3, 0), (T_STEPS - 1, 1)}
TERMINATED = {(1, 1)}  # the dones at (3, 0) and (T-1, 1) are truncations


def packed_row(step: int, env: int) -> torch.Tensor:
    """A packed 5093 row whose values identify (step, env) exactly."""
    row = torch.full((TRANSPORT_DIM,), float(step)) + float(env) * 100
    if step >= T_STEPS:  # obs_T = the last transition's next row
        row = torch.full((TRANSPORT_DIM,), float(T_STEPS - 1)) + float(env) * 100 + 0.5
    return row


def emb_row(step: int, env: int) -> torch.Tensor:
    return packed_row(step, env)[PROPRIO_DIM : PROPRIO_DIM + EMBED_DIM]


def packed_of(step: int, env: int, next_row: bool = False) -> torch.Tensor:
    """The stored row at ``step``; ``next_row=True`` is the NEXT row of ``step``,
    which is the stored row of ``step + 1`` (the stream is self-consistent)."""
    return packed_row(step + 1 if next_row else step, env)


def episode_start_of(step: int, env: int) -> int:
    start = 0
    for t in range(step):
        if (t, env) in DONES:
            start = t + 1
    return start


def brute_window(
    center: int, env: int, mode: str, n: int, stride: int, ep_start: int
) -> torch.Tensor:
    steps = window_indices(center, ep_start, stride, n)
    if mode == "frames":
        return torch.cat([packed_row(g, env) for g in steps])
    return torch.cat(
        [
            torch.cat((packed_row(g, env)[:PROPRIO_DIM], emb_row(g, env)))
            for g in steps[:-1]
        ]
        + [packed_row(steps[-1], env)]
    )


def brute_next_window(
    step: int, env: int, mode: str, n: int, stride: int
) -> torch.Tensor:
    """The window the acting call at step+1 sees (PF3-fix ruling)."""
    if (step, env) in DONES:
        ep_start = step + 1  # fresh episode: repeat_first on the post-reset frame
    else:
        ep_start = episode_start_of(step, env)
    return brute_window(step + 1, env, mode, n, stride, ep_start)


def fill_storage(
    mode: str, n: int, stride: int, rollout_steps: int = T_STEPS, num_envs: int = N_ENVS
):
    layout = WindowLayout(
        n_frames=n, stride=stride, history_storage=mode, temporal="mean"
    )
    storage = WindowDepthRolloutStorage(
        rollout_steps, num_envs, PROPRIO_DIM, 5, 2, "cpu", layout=layout
    )
    carry = WindowCarry(layout, num_envs, "cpu")
    storage.carry = carry
    for step in range(rollout_steps):
        packed = torch.stack([packed_row(step, e) for e in range(num_envs)])
        nxt = torch.stack([packed_of(step, e, next_row=True) for e in range(num_envs)])
        terminated = torch.tensor(
            [(step, e) in TERMINATED for e in range(num_envs)], dtype=torch.bool
        )
        truncated = torch.tensor(
            [(step, e) in DONES - TERMINATED for e in range(num_envs)], dtype=torch.bool
        )
        second = (
            packed
            if mode == "frames"
            else torch.stack([emb_row(step, e) for e in range(num_envs)])
        )
        if not carry.initialized:
            carry.initialize(packed[:, :PROPRIO_DIM], second, global_index=-1)
        extra = {} if mode == "frames" else {"camera_embeddings": second}
        storage.add(
            actor_observations=packed,
            critic_observations=torch.zeros(num_envs, 5),
            next_actor_observations=nxt,
            next_critic_observations=torch.zeros(num_envs, 5),
            actions=torch.zeros(num_envs, 2),
            rewards=torch.zeros(num_envs),
            terminated=terminated,
            truncated=truncated,
            values=torch.zeros(num_envs),
            bootstrap_values=torch.zeros(num_envs),
            episode_lengths=torch.zeros(num_envs, dtype=torch.long),
            **extra,
        )
        carry.push(
            packed[:, :PROPRIO_DIM],
            second,
            terminated | truncated,
            global_index=carry.newest_global + 1,
        )
    if mode == "embeddings":
        # PF4a F1: the engine stores the collection-time embedding of obs_T so
        # a done at t = T-1 can repeat the post-reset row through past rows.
        storage.set_final_next_embedding(
            torch.stack([emb_row(rollout_steps, e) for e in range(num_envs)])
        )
    return storage


class WindowRebuildTests(unittest.TestCase):
    def test_window_rebuild_matches_brute_force_both_modes(self) -> None:
        """Current and next windows equal the PF1 index rule incl. reset,
        stride, the post-reset rule at dones and the obs_T boundary row."""
        for mode in ("frames", "embeddings"):
            for n, stride in ((3, 2), (5, 1)):
                with self.subTest(mode=mode, n=n, stride=stride):
                    storage = fill_storage(mode, n, stride)
                    for t in range(T_STEPS):
                        for e in range(N_ENVS):
                            ep = episode_start_of(t, e)
                            want = brute_window(t, e, mode, n, stride, ep)
                            got = storage.windows(torch.tensor([t * N_ENVS + e]))[0]
                            self.assertTrue(
                                torch.equal(got, want),
                                f"current mode={mode} t={t} e={e}",
                            )
                            want_next = brute_next_window(t, e, mode, n, stride)
                            got_next = storage.windows(
                                torch.tensor([t * N_ENVS + e]), next_step=True
                            )[0]
                            self.assertTrue(
                                torch.equal(got_next, want_next),
                                f"next mode={mode} t={t} e={e}",
                            )

    def test_window_widths_and_gather_order(self) -> None:
        for mode, width in (
            ("frames", 5 * TRANSPORT_DIM),
            ("embeddings", 4 * (PROPRIO_DIM + EMBED_DIM) + TRANSPORT_DIM),
        ):
            storage = fill_storage(mode, 5, 1)
            # (t=4, e=2): indices j = 0..4, oldest first, so row 0 is step 0.
            window = storage.windows(torch.tensor([4 * N_ENVS + 2]))[0]
            self.assertEqual(window.shape[0], width)
            self.assertEqual(float(window[0]), packed_row(0, 2)[0])
            # (t=1, e=1): repeat_first clamps rows to the episode's first step 0.
            window = storage.windows(torch.tensor([1 * N_ENVS + 1]))[0]
            self.assertEqual(float(window[0]), packed_row(0, 1)[0])
            if mode == "frames":
                self.assertEqual(float(window[TRANSPORT_DIM]), packed_row(0, 1)[0])

    def test_carry_across_rollout_boundary(self) -> None:
        """The second rollout's windows reach into the first one's rows via the
        carried ring, with episode starts in global coordinates."""
        n, stride, second_steps = 3, 1, 4
        storage = fill_storage("embeddings", n, stride)
        carry = storage.carry
        # Continue the SAME carry into a second rollout of 4 steps (global 5..8).
        storage2 = WindowDepthRolloutStorage(
            second_steps, N_ENVS, PROPRIO_DIM, 5, 2, "cpu", layout=storage.layout
        )
        storage2.carry = carry
        for i in range(second_steps):
            g = T_STEPS + i
            packed = (
                torch.full((N_ENVS, TRANSPORT_DIM), float(g))
                + torch.arange(N_ENVS).float().unsqueeze(1) * 100
            )
            nxt = packed + 0.5
            # A done at (1, 1) of the SECOND rollout: the done-branch clamp must
            # use extended-index units (PF4a), not the local step index.
            dones = torch.tensor(
                [i == 1 and e == 1 for e in range(N_ENVS)], dtype=torch.bool
            )
            second = packed[:, PROPRIO_DIM : PROPRIO_DIM + EMBED_DIM]
            storage2.add(
                actor_observations=packed,
                critic_observations=torch.zeros(N_ENVS, 5),
                next_actor_observations=nxt,
                next_critic_observations=torch.zeros(N_ENVS, 5),
                actions=torch.zeros(N_ENVS, 2),
                rewards=torch.zeros(N_ENVS),
                terminated=dones,
                truncated=torch.zeros(N_ENVS, dtype=torch.bool),
                values=torch.zeros(N_ENVS),
                bootstrap_values=torch.zeros(N_ENVS),
                episode_lengths=torch.zeros(N_ENVS, dtype=torch.long),
                camera_embeddings=second,
            )
            carry.push(
                packed[:, :PROPRIO_DIM],
                second,
                dones,
                global_index=carry.newest_global + 1,
            )

        # Window at global step 5 (second rollout row 0), env 2: steps 3,4,5 --
        # rows 3,4 live in the FIRST rollout's rows / the carry. Inline rows:
        # packed_row() aliases global step 5 to rollout 1's obs_T on purpose.
        def row(g, e):
            return torch.full((TRANSPORT_DIM,), float(g)) + float(e) * 100

        window = storage2.windows(torch.tensor([0 * N_ENVS + 2]))[0]
        want = torch.cat(
            [
                torch.cat(
                    (
                        row(g, 2)[:PROPRIO_DIM],
                        row(g, 2)[PROPRIO_DIM : PROPRIO_DIM + EMBED_DIM],
                    )
                )
                for g in (3, 4)
            ]
            + [row(5, 2)]
        )
        self.assertTrue(torch.equal(window, want))
        # Next window at the second-rollout done (1, 1): fresh repeat_first on
        # the post-reset row (global T_STEPS + 2). The old local-vs-global clamp
        # under-clamped here and reached back into the ended episode.
        next_window = storage2.windows(torch.tensor([1 * N_ENVS + 1]), next_step=True)[
            0
        ]
        post_reset = row(T_STEPS + 2, 1)
        want_next = torch.cat(
            [
                torch.cat(
                    (
                        post_reset[:PROPRIO_DIM],
                        post_reset[PROPRIO_DIM : PROPRIO_DIM + EMBED_DIM],
                    )
                )
            ]
            * 2
            + [post_reset]
        )
        self.assertTrue(torch.equal(next_window, want_next))

    def test_collection_window_matches_rebuilt_window(self) -> None:
        """The engine's collection-time ring window equals the update-time
        rebuild for every stored step, including a fresh-episode step whose
        rows must repeat the FIRST frame of the episode."""
        from tests.trudi.test_go2_depth_checkpoint import depth_config
        from scaldp.trainers.base import create_base_trainer

        config = depth_config(0.0)
        config["observations"] = {
            "streams": {
                "proprio": {
                    "group": "actor",
                    "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
                },
                "depth": {
                    "group": "camera",
                    "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
                },
                "privileged": {"group": "critic"},
            },
            "history_semantics": {
                "order": "oldest_first",
                "reset": "repeat_first",
                "side": "trainer",
            },
            "inputs": {"actor": ["proprio", "depth"], "teacher_actor": ["privileged"]},
            "student_encoder": {"temporal": "mean", "history_storage": "embeddings"},
        }
        torch.manual_seed(0)
        config["training"]["rollout_steps"] = T_STEPS
        trainer = create_base_trainer(config, N_ENVS, "cpu")
        collected = []
        for step in range(T_STEPS):
            raw = torch.stack([packed_row(step, e) for e in range(N_ENVS)])
            critic_raw = torch.full((N_ENVS, 1222), step / 10)
            actor, critic = trainer.normalize_collection(raw, critic_raw)
            with torch.no_grad():
                collected.append(trainer._collection_window(actor).clone())
            nxt_a, nxt_c = trainer.normalize_collection(raw + 0.5, critic_raw.clone())
            dones = torch.tensor(
                [(step, e) in DONES for e in range(N_ENVS)], dtype=torch.bool
            )
            trainer.add_transition(
                actor,
                critic,
                nxt_a,
                nxt_c,
                torch.zeros(N_ENVS, 12),
                torch.ones(N_ENVS),
                dones,
                torch.zeros(N_ENVS, dtype=torch.bool),
                torch.zeros(N_ENVS),
                None,
                torch.zeros(N_ENVS, dtype=torch.long),
            )
        for step in range(T_STEPS):
            for e in range(N_ENVS):
                got = trainer.storage.windows(torch.tensor([step * N_ENVS + e]))[0]
                self.assertTrue(
                    torch.equal(collected[step][e], got),
                    f"collection window != rebuilt window at t={step} e={e}",
                )


class PostResetNextWindowTests(unittest.TestCase):
    def test_next_window_at_done_is_repeat_first_on_post_reset_frame(self) -> None:
        """PF3-fix ruling: at every done step (termination or truncation) the
        next window is a fresh episode of repeat_first on the post-reset frame,
        matching the legacy post-reset pair."""
        for step, env in sorted(DONES):
            with self.subTest(step=step, env=env):
                storage = fill_storage("frames", 3, 1)
                next_window = storage.windows(
                    torch.tensor([step * N_ENVS + env]), next_step=True
                )[0]
                rows = next_window.reshape(3, TRANSPORT_DIM)
                post_reset = packed_row(step + 1, env)
                for row in rows:
                    self.assertTrue(torch.equal(row, post_reset))

    def test_next_window_keeps_history_at_ordinary_steps_and_obs_t_at_boundary(
        self,
    ) -> None:
        storage = fill_storage("frames", 3, 1)
        # t=0, e=2 (no done): the next window is the acting window at t=1.
        next_window = storage.windows(torch.tensor([0 * N_ENVS + 2]), next_step=True)[0]
        acting_one = storage.windows(torch.tensor([1 * N_ENVS + 2]))[0]
        self.assertTrue(torch.equal(next_window, acting_one))
        # Boundary: t = T-1 not done centres at T, whose newest row is obs_T.
        boundary = storage.windows(
            torch.tensor([(T_STEPS - 1) * N_ENVS + 2]), next_step=True
        )[0]
        newest = boundary[-TRANSPORT_DIM:]
        self.assertTrue(torch.equal(newest, packed_of(T_STEPS - 1, 2, next_row=True)))

    def test_no_terminal_pool_remains(self) -> None:
        storage = fill_storage("embeddings", 3, 2)
        self.assertFalse(hasattr(storage, "terminal_rows"))
        self.assertFalse(hasattr(storage, "terminal_pool"))
        self.assertNotIn("terminal_rows", storage.state_dict())


class WindowStorageHygieneTests(unittest.TestCase):
    def test_add_rejects_wrong_shapes_and_missing_embedding(self) -> None:
        layout = WindowLayout(
            n_frames=3, stride=1, history_storage="embeddings", temporal="mean"
        )
        storage = WindowDepthRolloutStorage(
            1, 2, PROPRIO_DIM, 5, 2, "cpu", layout=layout
        )
        storage.carry = WindowCarry(layout, 2, "cpu")
        row = {
            "actor_observations": torch.zeros(2, TRANSPORT_DIM),
            "critic_observations": torch.zeros(2, 5),
            "next_actor_observations": torch.zeros(2, TRANSPORT_DIM),
            "next_critic_observations": torch.zeros(2, 5),
            "actions": torch.zeros(2, 2),
            "rewards": torch.zeros(2),
            "terminated": torch.zeros(2, dtype=torch.bool),
            "truncated": torch.zeros(2, dtype=torch.bool),
            "values": torch.zeros(2),
            "bootstrap_values": torch.zeros(2),
            "episode_lengths": torch.zeros(2, dtype=torch.long),
        }
        with self.assertRaisesRegex(ValueError, "camera_embeddings"):
            storage.add(**row)
        bad = dict(row, camera_embeddings=torch.zeros(2, EMBED_DIM - 1))
        with self.assertRaisesRegex(ValueError, "shape"):
            storage.add(**bad)

    def test_state_dict_roundtrip_keeps_frames_and_embeddings(self) -> None:
        storage = fill_storage("embeddings", 3, 2)
        state = storage.state_dict()
        self.assertIn("camera_observations", state)
        self.assertIn("embeddings", state)
        clone = WindowDepthRolloutStorage(
            5, N_ENVS, PROPRIO_DIM, 5, 2, "cpu", layout=storage.layout
        )
        clone.load_state_dict(state)
        self.assertTrue(
            torch.equal(clone.camera_observations, storage.camera_observations)
        )
        self.assertTrue(torch.equal(clone.embeddings, storage.embeddings))
        clone.clear()
        self.assertEqual(clone.cursor, 0)

    def test_inert_layouts_never_build_window_storage(self) -> None:
        with self.assertRaisesRegex(ValueError, "inert"):
            WindowDepthRolloutStorage(
                2,
                2,
                PROPRIO_DIM,
                5,
                2,
                "cpu",
                layout=WindowLayout(
                    n_frames=1, stride=1, history_storage="frames", temporal="none"
                ),
            )
        self.assertEqual(
            WindowLayout(
                n_frames=1, stride=1, history_storage="embeddings", temporal="mean"
            ).is_inert,
            True,
        )
        self.assertEqual(
            WindowLayout(
                n_frames=10, stride=1, history_storage="embeddings", temporal="none"
            ).is_inert,
            True,
        )
        self.assertEqual(
            WindowLayout(
                n_frames=10, stride=1, history_storage="frames", temporal="tconv"
            ).is_inert,
            False,
        )
        with self.assertRaisesRegex(ValueError, "n_frames >= 7"):
            WindowLayout(
                n_frames=6, stride=1, history_storage="frames", temporal="tconv"
            )

    def test_guided_window_storage_still_gathers_windows(self) -> None:
        layout = WindowLayout(
            n_frames=3, stride=2, history_storage="frames", temporal="mean"
        )
        storage = WindowDepthGuidedRolloutStorage(
            T_STEPS, N_ENVS, PROPRIO_DIM, 5, 2, "cpu", layout=layout
        )
        storage.carry = WindowCarry(layout, N_ENVS, "cpu")
        for step in range(T_STEPS):
            packed = torch.stack([packed_row(step, e) for e in range(N_ENVS)])
            dones = torch.tensor(
                [(step, e) in DONES for e in range(N_ENVS)], dtype=torch.bool
            )
            if not storage.carry.initialized:
                storage.carry.initialize(
                    packed[:, :PROPRIO_DIM], packed, global_index=-1
                )
            storage.add(
                actor_observations=packed,
                critic_observations=torch.zeros(N_ENVS, 5),
                next_actor_observations=torch.stack(
                    [packed_of(step, e, True) for e in range(N_ENVS)]
                ),
                next_critic_observations=torch.zeros(N_ENVS, 5),
                actions=torch.zeros(N_ENVS, 2),
                rewards=torch.zeros(N_ENVS),
                terminated=dones,
                truncated=torch.zeros(N_ENVS, dtype=torch.bool),
                values=torch.zeros(N_ENVS),
                bootstrap_values=torch.zeros(N_ENVS),
                episode_lengths=torch.zeros(N_ENVS, dtype=torch.long),
                teacher_actions=torch.zeros(N_ENVS, 2),
                teacher_valid=torch.ones(N_ENVS, dtype=torch.bool),
            )
            storage.carry.push(
                packed[:, :PROPRIO_DIM],
                packed,
                dones,
                global_index=storage.carry.newest_global + 1,
            )
        batch = next(storage.batches(5, 1, torch.Generator().manual_seed(0)))
        self.assertEqual(
            tuple(batch.actor_observations.shape), (N_ENVS, 3 * TRANSPORT_DIM)
        )
        self.assertEqual(tuple(batch.teacher_actions.shape), (N_ENVS, 2))


def history_spec(
    window_seconds: float,
    stride: int,
    temporal: str,
    storage: str,
    enabled: bool = True,
):
    block = {
        "observations": {
            "streams": {
                "proprio": {
                    "group": "actor",
                    "history": {
                        "window_seconds": window_seconds,
                        "stride": stride,
                        "enabled": enabled,
                    },
                },
                "depth": {
                    "group": "camera",
                    "history": {
                        "window_seconds": window_seconds,
                        "stride": stride,
                        "enabled": enabled,
                    },
                },
                "privileged": {"group": "critic"},
            },
            "history_semantics": {
                "order": "oldest_first",
                "reset": "repeat_first",
                "side": "trainer",
            },
            "inputs": {"actor": ["proprio", "depth"], "teacher_actor": ["privileged"]},
            "student_encoder": {"temporal": temporal, "history_storage": storage},
        }
    }
    return parse_observation_block(block, control_hz=50)


class EstimateWindowMemoryTests(unittest.TestCase):
    """The PF0 §1 table (report.md), decimal GB, 4096 envs x 128 steps."""

    ENVS = 4096
    ROLLOUT = 128

    def test_frame_bytes(self) -> None:
        self.assertEqual(FRAME_BYTES, 20_184)

    def test_env_side_history_827_gb(self) -> None:
        # 100 frames x 4096 envs = 8.27e9 B (PF0 §1 row 1).
        spec = history_spec(2.0, 1, "mean", "embeddings")  # 2.0 s @ 50 Hz = 100 frames
        memory = estimate_window_memory(spec, self.ENVS, self.ROLLOUT)
        self.assertEqual(memory["window_span_bytes"], 100 * 4096 * FRAME_BYTES)
        self.assertEqual(round(memory["window_span_bytes"] / 1e9, 2), 8.27)

    def test_rollout_today_212_gb_and_frame_once_107_gb(self) -> None:
        inert = estimate_window_memory(None, self.ENVS, self.ROLLOUT)
        self.assertEqual(
            inert["rollout_frames_bytes"], 2 * self.ROLLOUT * self.ENVS * FRAME_BYTES
        )
        self.assertEqual(
            round(inert["rollout_frames_bytes"] / 1e9, 1), 21.2
        )  # today's rollout
        spec = history_spec(2.0, 1, "mean", "embeddings")
        memory = estimate_window_memory(spec, self.ENVS, self.ROLLOUT)
        self.assertEqual(
            memory["rollout_frames_bytes"], (self.ROLLOUT + 1) * self.ENVS * FRAME_BYTES
        )
        self.assertEqual(
            round(memory["rollout_frames_bytes"] / 1e9, 1), 10.7
        )  # T+1 frames

    def test_rejected_full_window_rollout_is_106_tb(self) -> None:
        # The option PF0 §2.1 rejects: every window stored (4096 x 128 x 100 frames).
        rejected = 128 * 4096 * 100 * FRAME_BYTES
        self.assertEqual(round(rejected / 1e12, 2), 1.06)

    def test_ring_numbers(self) -> None:
        frames = history_spec(2.0, 1, "mean", "frames")  # n=100 stride 1: ring 99 rows
        memory = estimate_window_memory(frames, self.ENVS, self.ROLLOUT)
        self.assertEqual(memory["ring_bytes"], 99 * self.ENVS * FRAME_BYTES)
        self.assertEqual(round(memory["ring_bytes"] / 1e9, 2), 8.18)
        stride5 = history_spec(2.0, 5, "mean", "frames")  # n=20 stride 5: ring 95 rows
        memory = estimate_window_memory(stride5, self.ENVS, self.ROLLOUT)
        self.assertEqual(memory["ring_bytes"], 95 * self.ENVS * FRAME_BYTES)
        self.assertEqual(round(memory["ring_bytes"] / 1e9, 2), 7.85)
        embeddings = estimate_window_memory(
            history_spec(2.0, 1, "mean", "embeddings"), self.ENVS, self.ROLLOUT
        )
        self.assertEqual(embeddings["ring_proprio_bytes"], 99 * self.ENVS * 47 * 4)
        self.assertEqual(
            round(embeddings["ring_proprio_bytes"] / 1e6), 76
        )  # PF0: 76 MB

    def test_minibatch_and_activation_numbers(self) -> None:
        for n_frames, stride in ((100, 1), (20, 5)):
            spec = history_spec(2.0, stride, "mean", "frames")
            memory = estimate_window_memory(
                spec, self.ENVS, self.ROLLOUT, minibatch=1024
            )
            self.assertEqual(
                memory["minibatch_window_bytes"], 1024 * n_frames * TRANSPORT_DIM * 4
            )
            self.assertEqual(memory["activation_bytes"], 1024 * n_frames * 29_920 * 4)
        spec = history_spec(2.0, 1, "mean", "frames")
        self.assertEqual(
            round(
                estimate_window_memory(spec, self.ENVS, self.ROLLOUT, minibatch=1024)[
                    "minibatch_window_bytes"
                ]
                / 1e9,
                1,
            ),
            2.1,
        )  # PF0: 2.1 GB
        spec = history_spec(2.0, 5, "mean", "frames")
        self.assertEqual(
            round(
                estimate_window_memory(spec, self.ENVS, self.ROLLOUT, minibatch=1024)[
                    "minibatch_window_bytes"
                ]
                / 1e9,
                2,
            ),
            0.42,
        )  # PF0: 0.42 GB
        spec = history_spec(2.0, 1, "mean", "frames")
        self.assertEqual(
            round(
                estimate_window_memory(spec, self.ENVS, self.ROLLOUT, minibatch=1024)[
                    "activation_bytes"
                ]
                / 1e9
            ),
            12,
        )  # PF0: 12 GB
        spec = history_spec(2.0, 5, "mean", "frames")
        self.assertEqual(
            round(
                estimate_window_memory(spec, self.ENVS, self.ROLLOUT, minibatch=1024)[
                    "activation_bytes"
                ]
                / 1e9,
                1,
            ),
            2.5,
        )  # PF0: 2.5 GB

    def test_embedded_mode_components_and_inert_baseline(self) -> None:
        spec = history_spec(2.0, 1, "mean", "embeddings")
        memory = estimate_window_memory(spec, self.ENVS, self.ROLLOUT)
        self.assertEqual(
            memory["embeddings_bytes"], self.ROLLOUT * self.ENVS * EMBED_DIM * 4
        )
        self.assertEqual(memory["frame_bytes"], FRAME_BYTES)
        self.assertNotIn("terminal_pool_bytes", memory)  # pool removed (PF3-fix ruling)
        inert = estimate_window_memory(None, self.ENVS, self.ROLLOUT)
        self.assertEqual(inert["ring_bytes"], 0)
        self.assertEqual(inert["embeddings_bytes"], 0)
        self.assertEqual(inert["activation_bytes"], 0)
        self.assertEqual(inert["minibatch_window_bytes"], 2 * 1024 * TRANSPORT_DIM * 4)

    def test_n3_transient_terms(self) -> None:
        """PF3-fix (review N3): snapshot clone, push clone, next minibatch
        window and gather transients are counted, not just the steady state."""
        spec = history_spec(2.0, 1, "mean", "embeddings")
        memory = estimate_window_memory(spec, self.ENVS, self.ROLLOUT, minibatch=4096)
        ring_rows = 99
        # begin_rollout holds the ring and its clone together.
        self.assertEqual(
            memory["snapshot_clone_bytes"],
            memory["ring_bytes"] + memory["ring_proprio_bytes"],
        )
        self.assertEqual(
            memory["snapshot_clone_bytes"], ring_rows * self.ENVS * (111 + 47) * 4
        )
        # push clones one ring row per step (rows dominate the proprio clone).
        self.assertEqual(
            memory["push_transient_bytes"], ring_rows * self.ENVS * (47 + 64) * 4
        )
        # batches() materialises current AND next windows together.
        self.assertEqual(
            memory["minibatch_next_window_bytes"], memory["minibatch_window_bytes"]
        )
        self.assertEqual(
            memory["minibatch_next_window_bytes"],
            4096 * (99 * (47 + 64) + TRANSPORT_DIM) * 4,
        )
        # _past_rows_at: snapshot gather + rollout gather + where merge.
        self.assertEqual(memory["gather_transient_bytes"], 3 * 4096 * 99 * 111 * 4)
        frames = estimate_window_memory(
            history_spec(2.0, 1, "mean", "frames"),
            self.ENVS,
            self.ROLLOUT,
            minibatch=4096,
        )
        self.assertEqual(
            frames["push_transient_bytes"], ring_rows * self.ENVS * TRANSPORT_DIM * 4
        )
        self.assertEqual(
            frames["gather_transient_bytes"], 3 * 4096 * 100 * TRANSPORT_DIM * 4
        )
        self.assertEqual(frames["snapshot_clone_bytes"], frames["ring_bytes"])
        inert = estimate_window_memory(None, self.ENVS, self.ROLLOUT, minibatch=4096)
        for key in (
            "snapshot_clone_bytes",
            "push_transient_bytes",
            "minibatch_next_window_bytes",
            "gather_transient_bytes",
        ):
            self.assertEqual(inert[key], 0, key)

    def test_resolve_window_layout_shapes(self) -> None:
        layout, n, stride = resolve_window_layout(
            history_spec(2.0, 5, "tconv", "embeddings")
        )
        self.assertEqual((n, stride), (20, 5))
        self.assertEqual(layout.score_width, 175)
        self.assertEqual(
            layout.actor_input_width, 19 * (PROPRIO_DIM + EMBED_DIM) + TRANSPORT_DIM
        )
        self.assertEqual(window_span(20, 5), 96)
        self.assertEqual(window_offsets(3, 2).tolist(), [4, 2])
        self.assertEqual(window_offsets(3, 2, include_now=True).tolist(), [4, 2, 0])
        # n=1 / temporal none / no block: today's path.
        self.assertEqual(
            resolve_window_layout(history_spec(0.02, 1, "none", "embeddings"))[0], None
        )
        self.assertEqual(
            resolve_window_layout(history_spec(2.0, 1, "none", "embeddings"))[0], None
        )
        self.assertEqual(resolve_window_layout(None)[0], None)
        # Mixed per-stream toggles are refused, not silently fused (PF0 §2.4).
        block = {
            "observations": {
                "streams": {
                    "proprio": {
                        "group": "actor",
                        "history": {
                            "window_seconds": 2.0,
                            "stride": 1,
                            "enabled": True,
                        },
                    },
                    "depth": {
                        "group": "camera",
                        "history": {
                            "window_seconds": 2.0,
                            "stride": 1,
                            "enabled": False,
                        },
                    },
                    "privileged": {"group": "critic"},
                },
                "history_semantics": {
                    "order": "oldest_first",
                    "reset": "repeat_first",
                    "side": "trainer",
                },
                "inputs": {
                    "actor": ["proprio", "depth"],
                    "teacher_actor": ["privileged"],
                },
                "student_encoder": {
                    "temporal": "mean",
                    "history_storage": "embeddings",
                },
            }
        }
        with self.assertRaisesRegex(ValueError, "shared history"):
            resolve_window_layout(parse_observation_block(block, control_hz=50))


class RunnerOrderBootstrapTests(unittest.TestCase):
    """PF4a item 2 runner call order (act, step, add_transition -- no stale
    bootstrap sample): the bootstrap window at t equals the acting window at
    t+1 -- ring advanced by row t, and at a done env a fresh repeat_first on
    the post-reset frame."""

    N = 7  # window_seconds 0.14 at 50 Hz

    def _config(self):
        from tests.trudi.test_go2_depth_checkpoint import depth_config

        config = depth_config(0.0)
        config["observations"] = {
            "streams": {
                "proprio": {
                    "group": "actor",
                    "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
                },
                "depth": {
                    "group": "camera",
                    "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
                },
                "privileged": {"group": "critic"},
            },
            "history_semantics": {
                "order": "oldest_first",
                "reset": "repeat_first",
                "side": "trainer",
            },
            "inputs": {"actor": ["proprio", "depth"], "teacher_actor": ["privileged"]},
            "student_encoder": {"temporal": "mean", "history_storage": "embeddings"},
        }
        config["training"]["rollout_steps"] = T_STEPS
        return config

    def test_bootstrap_window_equals_next_acting_window(self) -> None:
        """PF4a item 2 call order: act, step, add_transition -- no stale
        bootstrap sample. The engine computes the soft bootstrap once, inside
        add_transition, after the carry advances."""
        from scaldp.trainers.base import create_base_trainer

        torch.manual_seed(0)
        trainer = create_base_trainer(self._config(), N_ENVS, "cpu")
        captured: list[torch.Tensor] = []
        original = trainer._collection_window

        def spy(packed):
            window = original(packed)
            captured.append(window.clone())
            return window

        trainer._collection_window = spy
        raw_rows: list[
            torch.Tensor
        ] = []  # normalized packed rows, index = step; index T = obs_T
        actor, critic = trainer.normalize_collection(
            torch.stack([packed_row(0, e) for e in range(N_ENVS)]),
            torch.zeros(N_ENVS, 1222),
        )
        for step in range(T_STEPS):
            raw_rows.append(actor.detach().clone())
            with torch.no_grad():
                action, value = trainer.action_and_value(
                    actor, critic, sampler="sde"
                )  # act
            nxt_raw = torch.stack([packed_row(step + 1, e) for e in range(N_ENVS)])
            nxt_a, nxt_c = trainer.normalize_collection(
                nxt_raw, torch.full((N_ENVS, 1222), step / 10)
            )
            if step == T_STEPS - 1:
                raw_rows.append(nxt_a.detach().clone())  # obs_T
            terminated = torch.tensor(
                [(step, e) in TERMINATED for e in range(N_ENVS)], dtype=torch.bool
            )
            truncated = torch.tensor(
                [(step, e) in DONES - TERMINATED for e in range(N_ENVS)],
                dtype=torch.bool,
            )
            rng_state = torch.get_rng_state()
            trainer.add_transition(  # add_transition with NO runner-side bootstrap
                actor,
                critic,
                nxt_a,
                nxt_c,
                action,
                torch.ones(N_ENVS),
                terminated,
                truncated,
                value,
                None,
                torch.zeros(N_ENVS, dtype=torch.long),
            )
            actor, critic = nxt_a, nxt_c  # runner.py: rows flow forward
            # The stored bootstrap is the one computed inside add_transition
            # from the advanced ring: replay the same RNG state to pin it.
            rebuild = captured[-1]
            torch.set_rng_state(rng_state)
            with torch.no_grad():
                expected = trainer.critic(
                    nxt_c, trainer.actor.sample(rebuild, sampler="sde")
                )
            self.assertTrue(
                torch.allclose(trainer.storage.bootstrap_values[step], expected),
                f"stored bootstrap is not the advanced-ring one at t={step}",
            )
        # Two _collection_window calls per step: act, then the engine's
        # post-advance bootstrap window (PF4a item 2: the stale sample is gone).
        self.assertEqual(len(captured), 2 * T_STEPS)
        encoder = trainer.actor.forward_score.depth_encoder
        with torch.no_grad():
            rows111 = [
                torch.cat(
                    (
                        row[:, :PROPRIO_DIM],
                        encoder.cnn(row[:, PROPRIO_DIM:].reshape(N_ENVS, 1, 58, 87)),
                    ),
                    dim=-1,
                )
                for row in raw_rows
            ]
        for step in range(T_STEPS):
            rebuild = captured[2 * step + 1]
            if step + 1 < T_STEPS:
                next_acting = captured[2 * (step + 1)]
                self.assertTrue(
                    torch.equal(rebuild, next_acting),
                    f"bootstrap window at t={step} != acting window at t={step + 1}",
                )
            for e in range(N_ENVS):
                ep = episode_start_of(step + 1, e)
                steps = window_indices(step + 1, ep, 1, self.N)
                want = torch.cat(
                    [rows111[g][e] for g in steps[:-1]] + [raw_rows[step + 1][e]]
                )
                self.assertTrue(
                    torch.allclose(rebuild[e], want, rtol=1e-6, atol=1e-6),
                    f"bootstrap window at t={step} e={e} != brute-force reference",
                )

    def test_runner_collect_and_update_call_order(self) -> None:
        """Pin the runner branch itself (PF4a item 2): window mode passes
        bootstrap_value=None and samples once per step; legacy passes its
        computed value and samples twice per step, in the old order."""
        from types import SimpleNamespace

        from scaldp.runs.runner import CTrudiMjlabRunner

        for window_mode in (True, False):
            with self.subTest(window_mode=window_mode):
                calls = {"act": 0, "bootstrap": []}

                class Env:
                    episode_length_buf = torch.zeros(N_ENVS)

                    def step(self, action):
                        return (
                            torch.zeros(N_ENVS, 5093),
                            torch.zeros(N_ENVS, 1222),
                            torch.ones(N_ENVS),
                            torch.zeros(N_ENVS, dtype=torch.bool),
                            torch.zeros(N_ENVS, dtype=torch.bool),
                            {},
                        )

                class Trainer:
                    window_layout = object() if window_mode else None
                    actor = SimpleNamespace(
                        action_b=torch.zeros(12), action_c=torch.ones(12)
                    )

                    def normalize_collection(self, actor_raw, critic_raw):
                        return actor_raw, critic_raw

                    def action_and_value(self, actor_obs, critic_obs, sampler="sde"):
                        calls["act"] += 1
                        return torch.zeros(N_ENVS, 12), torch.zeros(N_ENVS)

                    def add_transition(self, *args, **kwargs):
                        calls["bootstrap"].append(args[9])

                    def update(self):
                        return {}

                runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
                runner.env, runner.trainer = Env(), Trainer()
                runner.config = {"training": {"rollout_steps": 3}}
                runner.actor_raw, runner.critic_raw = (
                    torch.zeros(N_ENVS, 5093),
                    torch.zeros(N_ENVS, 1222),
                )
                runner.actor_obs, runner.critic_obs = (
                    runner.actor_raw,
                    runner.critic_raw,
                )
                runner.episode_return, runner.episode_length = (
                    torch.zeros(N_ENVS),
                    torch.zeros(N_ENVS),
                )
                runner.curriculum_audit, runner._double_normalizer_update = None, False
                runner._guided_gate, runner._guided_collection_stats = None, None
                runner.collect_and_update()
                self.assertEqual(calls["act"], 3 if window_mode else 6)
                self.assertEqual(len(calls["bootstrap"]), 3)
                if window_mode:
                    self.assertEqual(calls["bootstrap"], [None, None, None])
                else:
                    self.assertTrue(
                        all(
                            isinstance(value, torch.Tensor)
                            for value in calls["bootstrap"]
                        )
                    )


class CollectionMemoTests(unittest.TestCase):
    """PF3-fix N1: the embedding memo dies at update() and at rollout start."""

    def _trainer(self):
        from tests.trudi.test_go2_depth_checkpoint import depth_config
        from scaldp.trainers.base import create_base_trainer

        config = depth_config(0.0)
        config["observations"] = {
            "streams": {
                "proprio": {
                    "group": "actor",
                    "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
                },
                "depth": {
                    "group": "camera",
                    "history": {"window_seconds": 0.14, "stride": 1, "enabled": True},
                },
                "privileged": {"group": "critic"},
            },
            "history_semantics": {
                "order": "oldest_first",
                "reset": "repeat_first",
                "side": "trainer",
            },
            "inputs": {"actor": ["proprio", "depth"], "teacher_actor": ["privileged"]},
            "student_encoder": {"temporal": "mean", "history_storage": "embeddings"},
        }
        config["training"]["rollout_steps"] = T_STEPS
        torch.manual_seed(1)
        return create_base_trainer(config, N_ENVS, "cpu")

    def _count_invalidations(self, trainer) -> list:
        seen = []
        original = trainer._invalidate_collection_memo
        trainer._invalidate_collection_memo = lambda: (seen.append(1), original())[1]
        return seen

    def _fill(self, trainer) -> None:
        for step in range(T_STEPS):
            raw = torch.stack([packed_row(step, e) for e in range(N_ENVS)])
            critic_raw = torch.full((N_ENVS, 1222), step / 10)
            actor, critic = trainer.normalize_collection(raw, critic_raw)
            nxt_a, nxt_c = trainer.normalize_collection(raw + 0.5, critic_raw.clone())
            terminated = torch.tensor(
                [(step, e) in TERMINATED for e in range(N_ENVS)], dtype=torch.bool
            )
            truncated = torch.tensor(
                [(step, e) in DONES - TERMINATED for e in range(N_ENVS)],
                dtype=torch.bool,
            )
            with torch.no_grad():
                action, value = trainer.action_and_value(actor, critic, sampler="sde")
            trainer.add_transition(
                actor,
                critic,
                nxt_a,
                nxt_c,
                action,
                torch.ones(N_ENVS),
                terminated,
                truncated,
                value,
                None,
                torch.zeros(N_ENVS, dtype=torch.long),
            )

    def test_memo_hits_within_step_and_dies_at_update(self) -> None:
        trainer = self._trainer()
        calls = []
        trainer.actor.forward_score.depth_encoder.cnn.register_forward_hook(
            lambda module, args, output: calls.append(1)
        )
        invalidations = self._count_invalidations(trainer)
        row = torch.randn(N_ENVS, TRANSPORT_DIM)
        first = trainer._collection_second(row)
        base = len(calls)
        second = trainer._collection_second(row.detach())  # shares storage -> hit
        self.assertEqual(len(calls), base)  # no second CNN pass
        self.assertIs(first, second)
        entry_row, entry_value = next(iter(trainer._collection_second_cache.values()))
        self.assertIs(entry_value, first)
        self.assertTrue(torch.equal(entry_row, row))  # strong ref pins the row
        self._fill(trainer)  # rollout start invalidates once (first add)
        self.assertEqual(len(invalidations), 1)
        trainer._collection_second(row)  # re-plant AFTER the fill
        base = len(calls)
        trainer._collection_second(row.detach())
        self.assertEqual(len(calls), base)  # hit again
        trainer.update()
        self.assertEqual(len(invalidations), 2)  # update invalidates too
        base = len(calls)
        trainer._collection_second(row)  # pre-update embeddings must not hit
        self.assertEqual(len(calls), base + 1)

    def test_memo_dies_at_rollout_start(self) -> None:
        trainer = self._trainer()
        invalidations = self._count_invalidations(trainer)
        raw = torch.stack([packed_row(0, e) for e in range(N_ENVS)])
        critic_raw = torch.zeros(N_ENVS, 1222)
        actor, critic = trainer.normalize_collection(raw, critic_raw)
        trainer._collection_second(actor)  # plants the memo entry
        nxt_a, nxt_c = trainer.normalize_collection(raw + 0.5, critic_raw.clone())
        with torch.no_grad():
            action, value = trainer.action_and_value(actor, critic, sampler="sde")
        trainer.add_transition(
            actor,
            critic,
            nxt_a,
            nxt_c,
            action,
            torch.ones(N_ENVS),
            torch.zeros(N_ENVS, dtype=torch.bool),
            torch.zeros(N_ENVS, dtype=torch.bool),
            value,
            None,
            torch.zeros(N_ENVS, dtype=torch.long),
        )
        self.assertEqual(len(invalidations), 1)  # the rollout start killed the memo


class TconvFallbackWarningTests(unittest.TestCase):
    def test_n1_tconv_fallback_warns(self) -> None:
        import warnings

        with self.assertWarns(UserWarning):
            self.assertIsNone(
                resolve_window_layout(history_spec(0.02, 1, "tconv", "embeddings"))[0]
            )
        with self.assertWarns(UserWarning):
            self.assertIsNone(
                resolve_window_layout(
                    history_spec(2.0, 1, "tconv", "embeddings", enabled=False)
                )[0]
            )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(
                resolve_window_layout(
                    history_spec(2.0, 1, "mean", "embeddings", enabled=False)
                )[0]
            )
            self.assertIsNone(
                resolve_window_layout(history_spec(0.02, 1, "none", "embeddings"))[0]
            )
        self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()
