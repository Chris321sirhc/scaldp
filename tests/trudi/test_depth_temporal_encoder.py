"""Temporal heads, hoisted encoding, embeddings-vs-frames equality and the
history checkpoint stamp (privfb PF3).

The staleness-zero claim (pf3.md): when the CNN weights are unchanged between
collection and update, the ``embeddings`` pipeline's detached collection-time
embeddings equal the ``frames`` pipeline's re-encoded rows bit for bit, so the
two forwards agree exactly. Changing the weights in between is exactly the
documented approximation (past embeddings come from the behaviour policy that
collected the rollout), and the test pins that the two then differ.
"""

from __future__ import annotations

import copy
import unittest

import torch

from scaldp.observations.depth_transport import (
    CAMERA_SHAPE,
    DEPTH_FEATURE_DIM,
    PROPRIO_DIM,
    TRANSPORT_DIM,
)
from scaldp.policies.depth import DepthEncoder
from scaldp.policies.diffusion import DiffusionActor
from scaldp.policies.score import TimeConditionedScore
from scaldp.observations.temporal import ROW_WIDTH, WindowLayout
from scaldp.policies.temporal import TemporalHead
from scaldp.observations.window_buffer import resolve_window_layout

HEAD_KINDS = ("tconv", "gru", "mean")


class TemporalHeadTests(unittest.TestCase):
    def test_param_counts_and_output_widths_match_pf0_table(self) -> None:
        tconv = TemporalHead("tconv")
        self.assertEqual(sum(p.numel() for p in tconv.parameters()), 33_728)
        self.assertEqual(tconv.output_width, 175)
        gru = TemporalHead("gru")
        self.assertEqual(sum(p.numel() for p in gru.parameters()), 92_544)
        self.assertEqual(gru.output_width, 239)
        for kind in ("none", "mean"):
            head = TemporalHead(kind)
            self.assertEqual(sum(p.numel() for p in head.parameters()), 0)
            self.assertEqual(head.output_width, ROW_WIDTH)
        for kind in HEAD_KINDS + ("none",):
            self.assertEqual(
                TemporalHead(kind).output_width,
                WindowLayout(10, 1, "embeddings", kind).score_width,
            )

    def test_head_output_shapes(self) -> None:
        batch, n = 4, 8
        rows = torch.randn(batch, n, ROW_WIDTH)
        proprio_now, cnn_now = rows[:, -1, :PROPRIO_DIM], rows[:, -1, PROPRIO_DIM:]
        for kind in HEAD_KINDS + ("none",):
            out = TemporalHead(kind)(rows, proprio_now, cnn_now)
            self.assertEqual(tuple(out.shape), (batch, TemporalHead(kind).output_width))
            self.assertTrue(torch.isfinite(out).all())

    def test_tconv_window_guard_and_inert_layouts(self) -> None:
        with self.assertRaisesRegex(ValueError, "n_frames >= 7"):
            WindowLayout(6, 1, "frames", "tconv")
        with self.assertRaisesRegex(ValueError, "n_frames >= 7"):
            WindowLayout(1, 1, "embeddings", "tconv")
        self.assertTrue(WindowLayout(1, 1, "embeddings", "mean").is_inert)
        self.assertTrue(WindowLayout(100, 1, "embeddings", "none").is_inert)
        self.assertFalse(WindowLayout(7, 1, "frames", "tconv").is_inert)
        # The n=1 case compiles to today's path before any head is built.
        from tests.trudi.test_depth_window_storage import history_spec

        self.assertIsNone(
            resolve_window_layout(history_spec(0.02, 1, "tconv", "embeddings"))[0]
        )


class NonePathIdentityTests(unittest.TestCase):
    def test_none_head_is_bit_identical_to_depth_encoder_on_seeded_input(self) -> None:
        torch.manual_seed(11)
        encoder = DepthEncoder()
        packed = torch.randn(6, TRANSPORT_DIM)
        encoded = encoder(packed)
        rows = encoded.unsqueeze(1)
        out = TemporalHead("none")(
            rows, packed[:, :PROPRIO_DIM], encoded[:, PROPRIO_DIM:]
        )
        self.assertTrue(torch.equal(out, encoded))
        self.assertEqual(tuple(encoded.shape), (6, DEPTH_FEATURE_DIM))

    def test_legacy_score_forward_is_unchanged_and_rejects_features(self) -> None:
        torch.manual_seed(3)
        score = TimeConditionedScore(PROPRIO_DIM, 12, 16, 2, camera_shape=CAMERA_SHAPE)
        latent, packed = torch.randn(5, 12), torch.randn(5, TRANSPORT_DIM)
        out = score(latent, packed, 2)
        self.assertEqual(tuple(out.shape), (5, 12))
        # The hoist only exists for window scores; the legacy call form refuses
        # pre-encoded features so its numerics cannot drift.
        with self.assertRaisesRegex(ValueError, "window scores only"):
            score(latent, packed, 2, depth_features=torch.randn(5, ROW_WIDTH))

    def test_legacy_diffusion_actor_has_no_window_and_encodes_none(self) -> None:
        torch.manual_seed(5)
        actor = DiffusionActor(
            PROPRIO_DIM, 12, steps=2, width=8, layers=2, camera_shape=CAMERA_SHAPE
        )
        self.assertIsNone(actor.window)
        packed = torch.randn(3, TRANSPORT_DIM)
        self.assertIsNone(actor._encode_observation(packed))
        action = actor.sample(packed, sampler="ode")
        self.assertEqual(tuple(action.shape), (3, 12))


def score_pair(temporal: str, n: int, stride: int = 1):
    """Two window scores (embeddings / frames) sharing identical weights."""

    def build(storage: str) -> TimeConditionedScore:
        return TimeConditionedScore(
            observation_dim=PROPRIO_DIM,
            action_dim=12,
            width=16,
            layers=2,
            camera_shape=CAMERA_SHAPE,
            time_embedding="fourier_mlp",
            window=WindowLayout(n, stride, storage, temporal),
        )

    embeddings = build("embeddings")
    frames = build("frames")
    frames.load_state_dict(embeddings.state_dict())
    # source_aligned zero-initialises the output layer, which would make every
    # forward ~0 and the comparisons vacuous: un-zero both identically.
    torch.manual_seed(1234)
    final = embeddings_score_final(embeddings)
    with torch.no_grad():
        final.weight.normal_(0.0, 0.2)
        final.bias.normal_(0.0, 0.2)
    embeddings_score_final(frames).load_state_dict(final.state_dict())
    return embeddings, frames


def embeddings_score_final(score: TimeConditionedScore) -> torch.nn.Linear:
    last = score.net[-1]
    assert isinstance(last, torch.nn.Linear)
    return last


def window_rows(n: int, batch: int = 4, seed: int = 17):
    """``n`` packed rows per sample, plus their collection-time CNN embeddings."""
    torch.manual_seed(seed)
    encoder = DepthEncoder()
    packed = torch.randn(batch, n, TRANSPORT_DIM)
    with torch.no_grad():
        emb = encoder.cnn(packed[:, :, PROPRIO_DIM:].reshape(batch * n, *CAMERA_SHAPE))
    return encoder, packed, emb.reshape(batch, n, 64)


def flat_frames(packed: torch.Tensor) -> torch.Tensor:
    batch, n, _ = packed.shape
    return packed.reshape(batch, n * TRANSPORT_DIM)


def flat_embeddings(packed: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    batch, n, _ = packed.shape
    past = torch.cat((packed[:, : n - 1, :PROPRIO_DIM], emb[:, : n - 1]), dim=-1)
    return torch.cat(
        (past.reshape(batch, (n - 1) * ROW_WIDTH), packed[:, n - 1]), dim=-1
    )


class EmbeddingsEqualsFramesTests(unittest.TestCase):
    def test_forward_equal_at_zero_staleness_for_every_head(self) -> None:
        n = 8
        for temporal in HEAD_KINDS:
            with self.subTest(temporal=temporal):
                encoder, packed, emb = window_rows(n)
                embeddings_score, frames_score = score_pair(temporal, n)
                # The collection-time embeddings must come from the SAME encoder
                # weights the frames mode re-encodes with: graft them together.
                for score in (embeddings_score, frames_score):
                    score.depth_encoder.load_state_dict(encoder.state_dict())
                latent = torch.randn(4, 12)
                out_embeddings = embeddings_score(
                    latent, flat_embeddings(packed, emb), 3
                )
                out_frames = frames_score(latent, flat_frames(packed), 3)
                # Equal up to batched-conv reassociation: the two pipelines run
                # the same CNN over the same rows in different batch shapes.
                self.assertTrue(
                    torch.allclose(out_embeddings, out_frames, rtol=1e-6, atol=1e-6)
                )
                loss_embeddings = out_embeddings.square().mean()
                loss_frames = out_frames.square().mean()
                loss_embeddings.backward()
                loss_frames.backward()
                for (name, left), (_, right) in zip(
                    embeddings_score.named_parameters(), frames_score.named_parameters()
                ):
                    if name.startswith("depth_encoder."):
                        continue  # history_grad=current_only: by design not equal
                    if left.grad is not None or right.grad is not None:
                        self.assertTrue(
                            torch.allclose(left.grad, right.grad, atol=1e-6),
                            f"gradient mismatch at {name} for {temporal}",
                        )

    def test_history_grad_is_current_frame_only(self) -> None:
        n = 8
        encoder, packed, emb = window_rows(n)
        embeddings_score, frames_score = score_pair("mean", n)
        for score in (embeddings_score, frames_score):
            score.depth_encoder.load_state_dict(encoder.state_dict())
        latent = torch.randn(4, 12)
        embeddings_score(
            latent, flat_embeddings(packed, emb), 3
        ).square().mean().backward()
        frames_score(latent, flat_frames(packed), 3).square().mean().backward()
        # Both backprop through the newest frame's CNN; only ``frames`` also
        # gradients the past rows (pf3.md: history_grad=current_only).
        left = embeddings_score.depth_encoder.cnn[0].weight.grad
        right = frames_score.depth_encoder.cnn[0].weight.grad
        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        self.assertGreater(float((left - right).abs().max()), 1e-4)

    def test_staleness_documented_past_embeddings_come_from_collection_weights(
        self,
    ) -> None:
        n = 8
        encoder, packed, emb = window_rows(n)
        embeddings_score, frames_score = score_pair("mean", n)
        for score in (embeddings_score, frames_score):
            score.depth_encoder.load_state_dict(encoder.state_dict())
        # New weights land between collection and update: only the frames
        # pipeline sees them for the past rows; the embeddings pipeline keeps the
        # behaviour-policy rows. That divergence is the documented staleness.
        with torch.no_grad():
            for parameter in embeddings_score.depth_encoder.cnn.parameters():
                parameter.mul_(1.1)
            frames_score.depth_encoder.load_state_dict(
                embeddings_score.depth_encoder.state_dict()
            )
        window_embeddings = flat_embeddings(packed, emb)
        rows_embeddings = embeddings_score._window_score_input(window_embeddings, None)
        rows_frames = frames_score._window_score_input(flat_frames(packed), None)
        self.assertGreater(
            float((rows_embeddings - rows_frames).abs().max().detach()), 1e-3
        )
        latent = torch.ones(4, 12)
        out_embeddings = embeddings_score(latent, window_embeddings, 3)
        out_frames = frames_score(latent, flat_frames(packed), 3)
        self.assertFalse(torch.allclose(out_embeddings, out_frames, atol=1e-3))

    def test_hoisted_encode_is_reused_across_denoise_steps(self) -> None:
        torch.manual_seed(19)
        actor = DiffusionActor(
            PROPRIO_DIM,
            12,
            steps=4,
            width=8,
            layers=2,
            camera_shape=CAMERA_SHAPE,
            window=WindowLayout(8, 1, "embeddings", "mean"),
        )
        encoder, packed, emb = window_rows(8, batch=3)
        actor.forward_score.depth_encoder.load_state_dict(encoder.state_dict())
        window = flat_embeddings(packed, emb)
        features = actor._encode_observation(window)
        self.assertEqual(tuple(features.shape), (3, DEPTH_FEATURE_DIM))
        # One encode, K reused transitions: every step sees the same features.
        for step in range(4):
            mean = actor.transition_mean(
                torch.randn(3, 12), window, step, features=features
            )
            self.assertEqual(tuple(mean.shape), (3, 12))
        action, log_prob = actor.sample_with_log_prob(window, sampler="ode")
        self.assertEqual(tuple(action.shape), (3, 12))
        self.assertEqual(tuple(log_prob.shape), (3,))
        self.assertTrue(torch.isfinite(action).all())


class HistoryCheckpointStampTests(unittest.TestCase):
    def config(
        self,
        temporal: str = "tconv",
        stride: int = 1,
        storage: str = "embeddings",
        enabled: bool = True,
    ):
        from tests.trudi.test_go2_depth_checkpoint import depth_config

        config = depth_config(0.0)
        config["observations"] = {
            "streams": {
                "proprio": {
                    "group": "actor",
                    "history": {
                        "window_seconds": 0.2,
                        "stride": stride,
                        "enabled": enabled,
                    },
                },
                "depth": {
                    "group": "camera",
                    "history": {
                        "window_seconds": 0.2,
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
        return config

    def test_old_schema2_checkpoint_loads_unchanged(self) -> None:
        from scaldp.trainers.base import (
            create_base_trainer,
            create_base_trainer_from_checkpoint,
        )
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            depth_policy_schema_version,
        )

        schema = depth_policy_schema(task_id="Unitree-Go2-Rough-G1Cmd-Depth")
        self.assertNotIn("history", schema["observation"])
        self.assertEqual(
            depth_policy_schema_version(schema, "Unitree-Go2-Rough-G1Cmd-Depth"), 2
        )
        self.assertEqual(
            schema,
            depth_policy_schema(
                task_id="Unitree-Go2-Rough-G1Cmd-Depth", schema_version=2
            ),
        )
        torch.manual_seed(23)
        trainer = create_base_trainer(self.config(enabled=False), 2, "cpu")
        self.assertIsNone(trainer.window_layout)
        payload = trainer.checkpoint_payload()
        restored, _ = create_base_trainer_from_checkpoint(payload, 2, "cpu")
        self.assertIsNone(restored.window_layout)
        self.assertTrue(
            torch.equal(
                restored.actor.state_dict()["forward_score.net.0.weight"],
                trainer.actor.state_dict()["forward_score.net.0.weight"],
            )
        )

    def test_history_schema_stamps_four_fields_and_version3(self) -> None:
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            depth_policy_schema_version,
        )
        from scaldp.observations.history import history_stamp

        config = self.config()
        stamp = history_stamp(config)
        self.assertEqual(
            stamp,
            {
                "history_steps": 10,
                "history_stride": 1,
                "history_storage": "embeddings",
                "temporal": "tconv",
            },
        )
        schema = depth_policy_schema(config)
        self.assertEqual(schema["observation"]["history"], stamp)
        self.assertEqual(
            depth_policy_schema_version(schema, "Unitree-Go2-Rough-G1Cmd-Depth"), 3
        )
        # Inert histories stamp nothing: they are today's path.
        self.assertIsNone(history_stamp(self.config(temporal="none")))
        self.assertIsNone(history_stamp(self.config(enabled=False)))
        self.assertIsNone(history_stamp({}))

    def test_resume_refused_across_history_change(self) -> None:
        from scaldp.trainers.base import create_base_trainer
        from scaldp.observations.history import history_resume_guard

        torch.manual_seed(29)
        payload = create_base_trainer(self.config(), 2, "cpu").checkpoint_payload()
        old_payload = create_base_trainer(
            self.config(enabled=False), 2, "cpu"
        ).checkpoint_payload()
        with self.assertRaisesRegex(ValueError, "resume refuses a history change"):
            history_resume_guard(old_payload["resolved_config"], self.config())
        with self.assertRaisesRegex(ValueError, "resume refuses a history change"):
            history_resume_guard(
                payload["resolved_config"], self.config(temporal="gru")
            )
        with self.assertRaisesRegex(ValueError, "resume refuses a history change"):
            history_resume_guard(
                payload["resolved_config"], self.config(storage="frames")
            )
        history_resume_guard(payload["resolved_config"], self.config())
        history_resume_guard(old_payload["resolved_config"], self.config(enabled=False))
        # The engine-level backstop fires before any weights load.
        trainer = create_base_trainer(self.config(temporal="mean"), 2, "cpu")
        with self.assertRaisesRegex(ValueError, "resume refuses a history change"):
            trainer.load_checkpoint_payload(payload)
        trainer = create_base_trainer(self.config(temporal="tconv"), 2, "cpu")
        trainer.load_checkpoint_payload(payload)

    def test_history_checkpoint_roundtrips(self) -> None:
        from scaldp.trainers.base import (
            create_base_trainer,
            create_base_trainer_from_checkpoint,
        )

        torch.manual_seed(31)
        trainer = create_base_trainer(self.config(temporal="gru"), 2, "cpu")
        payload = trainer.checkpoint_payload()
        restored, _ = create_base_trainer_from_checkpoint(payload, 2, "cpu")
        self.assertEqual(restored.window_layout, trainer.window_layout)
        self.assertTrue(
            torch.equal(
                restored.actor.state_dict()[
                    "forward_score.temporal_head.gru.weight_ih_l0"
                ],
                trainer.actor.state_dict()[
                    "forward_score.temporal_head.gru.weight_ih_l0"
                ],
            )
        )


if __name__ == "__main__":
    unittest.main()
