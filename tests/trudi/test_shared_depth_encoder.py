"""PF6a: the shared depth encoder (PHP's small encoder) and its users.

`conv_elu_gap_v1` stays the schema of every pre-PF6 checkpoint; `php_small_v1`
is what new depth models use. These tests pin the new graph against a literal
copy of PHP's `DepthOnlyFCBackbone58x87Small` (holosoma depth_backbone.py:50-77,
init included), the schema selection and refusal in both directions, and the
79-D window rows.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from scaldp.checkpoints.contracts import config_depth_encoder_kind
from scaldp.trainers.base.registry import (
    depth_checkpoint_schemas,
    validate_base_checkpoint_payload,
)
from scaldp.observations.depth_transport import (
    CAMERA_SHAPE,
    DEPTH_FEATURE_DIM,
    PROPRIO_DIM,
    TRANSPORT_DIM,
    encoder_feature_dim,
)
from scaldp.observations.depth_encoder_ids import ENCODER_PHP, ENCODER_V1
from scaldp.policies.depth import DepthEncoder, build_depth_cnn
from scaldp.policies.diffusion import DiffusionActor
from scaldp.policies.score import TimeConditionedScore
from scaldp.observations.temporal import ROW_WIDTH, WindowLayout, head_output_width
from scaldp.policies.temporal import TemporalHead
from scaldp.observations.window_buffer import estimate_window_memory

from tests.trudi import test_privfb_combinations as combos

ROOT = Path(__file__).resolve().parents[2]
PHP_PRIV = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_php_kd001.yaml"
PHP_PRIV_WINDOW = (
    ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_php_window_kd001.yaml"
)
PRIV = combos.PRIV
HEADS = ("none", "mean", "tconv", "gru")


def php_reference() -> nn.Sequential:
    """A literal copy of holosoma's DepthOnlyFCBackbone58x87Small, num_frames=1,
    output_activation=None (its output activation is then the shared ELU)."""
    activation = nn.ELU()
    return nn.Sequential(
        nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, stride=2, padding=2),
        activation,
        nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
        activation,
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
        activation,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(64, 32),
        activation,
    )


def v1_reference() -> nn.Sequential:
    """The pre-PF6 DepthEncoder.cnn, verbatim."""
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=5, stride=2),
        nn.ELU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2),
        nn.ELU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2),
        nn.ELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(start_dim=1),
    )


class EncoderSpecTests(unittest.TestCase):
    def test_php_encoder_equals_the_php_reference_including_init(self) -> None:
        torch.manual_seed(5)
        reference = php_reference()
        torch.manual_seed(5)
        encoder = DepthEncoder(ENCODER_PHP)
        reference_state, state = reference.state_dict(), encoder.cnn.state_dict()
        self.assertEqual(list(reference_state), list(state))
        for key in state:
            self.assertTrue(torch.equal(reference_state[key], state[key]), key)
        image = torch.randn(3, *CAMERA_SHAPE)
        self.assertTrue(torch.equal(reference(image), encoder.cnn(image)))

    def test_php_encoder_shapes_and_parameters(self) -> None:
        encoder = DepthEncoder(ENCODER_PHP)
        self.assertEqual((encoder.latent_dim, encoder.feature_dim), (32, 79))
        self.assertEqual(sum(p.numel() for p in encoder.parameters()), 25_632)
        transport = torch.randn(5, TRANSPORT_DIM)
        out = encoder(transport)
        self.assertEqual(tuple(out.shape), (5, 79))
        self.assertTrue(torch.equal(out[:, :PROPRIO_DIM], transport[:, :PROPRIO_DIM]))
        # The last layer is an ELU: the latent cannot go below -1.
        self.assertGreaterEqual(float(out[:, PROPRIO_DIM:].min()), -1.0)
        self.assertTrue(torch.isfinite(out).all())

    def test_gradient_reaches_every_parameter(self) -> None:
        encoder = DepthEncoder(ENCODER_PHP)
        encoder(torch.randn(4, TRANSPORT_DIM)).square().sum().backward()
        for name, parameter in encoder.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0, name)

    def test_encode_window_matches_per_frame_forward(self) -> None:
        encoder = DepthEncoder(ENCODER_PHP)
        flat = torch.randn(3, 4 * TRANSPORT_DIM)
        rows = encoder.encode_window(flat, 4, chunk=5)
        self.assertEqual(tuple(rows.shape), (3, 4, 79))
        expected = encoder(flat.reshape(-1, TRANSPORT_DIM)).reshape(3, 4, 79)
        self.assertTrue(torch.allclose(rows, expected, atol=1e-6))

    def test_default_encoder_is_the_original_graph_bit_for_bit(self) -> None:
        torch.manual_seed(9)
        reference = v1_reference()
        torch.manual_seed(9)
        encoder = DepthEncoder()
        self.assertEqual(encoder.kind, ENCODER_V1)
        self.assertEqual(
            (encoder.latent_dim, encoder.feature_dim), (64, DEPTH_FEATURE_DIM)
        )
        self.assertEqual(list(reference.state_dict()), list(encoder.cnn.state_dict()))
        for key, value in encoder.cnn.state_dict().items():
            self.assertTrue(torch.equal(reference.state_dict()[key], value), key)
        image = torch.randn(2, *CAMERA_SHAPE)
        self.assertTrue(torch.equal(reference(image), encoder.cnn(image)))

    def test_unknown_kind_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown depth encoder"):
            DepthEncoder("conv_elu_gap_v2")
        with self.assertRaisesRegex(ValueError, "unknown depth encoder"):
            build_depth_cnn("nope")

    def test_cnn_slicing_still_works(self) -> None:
        # nn.Sequential slicing re-calls the class with one OrderedDict.
        self.assertEqual(len(DepthEncoder(ENCODER_PHP).cnn[:3]), 3)

    def test_rsl_rl_cnn_interface(self) -> None:
        cnn = build_depth_cnn(ENCODER_PHP)
        self.assertIsNone(cnn.output_channels)
        self.assertEqual(cnn.output_dim, 32)
        self.assertEqual(build_depth_cnn(ENCODER_V1).output_dim, 64)
        self.assertEqual(encoder_feature_dim(ENCODER_PHP), 79)


class ScoreAndActorTests(unittest.TestCase):
    def test_score_with_php_encoder_takes_79_d_input(self) -> None:
        score = TimeConditionedScore(
            PROPRIO_DIM,
            12,
            width=16,
            layers=2,
            camera_shape=CAMERA_SHAPE,
            encoder_kind=ENCODER_PHP,
        )
        self.assertEqual(score.depth_encoder.kind, ENCODER_PHP)
        # latent 12 + score input 79 + time 32 (sinusoidal)
        self.assertEqual(score.net[0].in_features, 12 + 79 + 32)
        out = score(torch.randn(3, 12), torch.randn(3, TRANSPORT_DIM), 2)
        self.assertEqual(tuple(out.shape), (3, 12))
        legacy = TimeConditionedScore(
            PROPRIO_DIM, 12, width=16, layers=2, camera_shape=CAMERA_SHAPE
        )
        self.assertEqual(legacy.net[0].in_features, 12 + 111 + 32)

    def test_actor_trains_a_step_through_the_encoder(self) -> None:
        torch.manual_seed(3)
        actor = DiffusionActor(
            PROPRIO_DIM,
            12,
            steps=4,
            width=16,
            layers=2,
            camera_shape=CAMERA_SHAPE,
            depth_encoder=ENCODER_PHP,
        )
        action, log_prob = actor.sample_with_log_prob(
            torch.randn(3, TRANSPORT_DIM), sampler="sde"
        )
        (action.square().sum() + log_prob.sum()).backward()
        grads = [p.grad for p in actor.forward_score.depth_encoder.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

    def test_window_encoder_must_match_the_score_encoder(self) -> None:
        with self.assertRaisesRegex(ValueError, "disagrees with depth encoder"):
            TimeConditionedScore(
                PROPRIO_DIM,
                12,
                width=8,
                layers=2,
                camera_shape=CAMERA_SHAPE,
                window=WindowLayout(8, 1, "frames", "mean", encoder=ENCODER_PHP),
            )


class WindowTests(unittest.TestCase):
    def test_layout_widths(self) -> None:
        php = {
            kind: WindowLayout(8, 1, "frames", kind, encoder=ENCODER_PHP)
            for kind in HEADS
        }
        self.assertEqual(php["none"].row_width, 79)
        self.assertEqual(php["none"].cnn_width, 32)
        self.assertEqual([php[k].score_width for k in HEADS], [79, 79, 143, 207])
        v1 = {kind: WindowLayout(8, 1, "frames", kind) for kind in HEADS}
        self.assertEqual([v1[k].score_width for k in HEADS], [111, 111, 175, 239])
        self.assertEqual(php["tconv"].past_width, TRANSPORT_DIM)
        self.assertEqual(
            WindowLayout(8, 1, "embeddings", "mean", encoder=ENCODER_PHP).past_width, 79
        )
        self.assertEqual(WindowLayout(8, 1, "embeddings", "mean").past_width, ROW_WIDTH)
        self.assertEqual(
            WindowLayout(
                20, 5, "embeddings", "tconv", encoder=ENCODER_PHP
            ).actor_input_width,
            19 * 79 + TRANSPORT_DIM,
        )
        with self.assertRaisesRegex(ValueError, "unknown depth encoder"):
            WindowLayout(8, 1, "frames", "mean", encoder="nope")

    def test_head_parameter_counts(self) -> None:
        count = lambda head: sum(p.numel() for p in head.parameters())  # noqa: E731
        self.assertEqual(count(TemporalHead("tconv")), 33_728)  # unchanged for v1
        self.assertEqual(count(TemporalHead("gru")), 92_544)
        # Conv1d(79->64,k3) = 79*64*3 + 64 = 15,232; the second conv is unchanged.
        self.assertEqual(count(TemporalHead("tconv", ENCODER_PHP)), 15_232 + 12_352)
        self.assertEqual(
            count(TemporalHead("gru", ENCODER_PHP)),
            3 * (79 * 128 + 128 * 128 + 2 * 128),
        )

    def test_head_forward_with_79_d_rows(self) -> None:
        for kind in HEADS:
            with self.subTest(kind=kind):
                head = TemporalHead(kind, ENCODER_PHP)
                rows = torch.randn(4, 8, 79)
                out = head(rows, rows[:, -1, :PROPRIO_DIM], rows[:, -1, PROPRIO_DIM:])
                self.assertEqual(
                    tuple(out.shape), (4, head_output_width(kind, ENCODER_PHP))
                )
                with self.assertRaisesRegex(ValueError, "expects"):
                    head(
                        torch.randn(4, 8, 111),
                        rows[:, -1, :PROPRIO_DIM],
                        rows[:, -1, PROPRIO_DIM:],
                    )

    def test_embeddings_equal_frames_at_zero_staleness(self) -> None:
        n, batch = 8, 4
        for temporal in HEADS[1:]:  # "none" is inert: no window layout is built for it
            with self.subTest(temporal=temporal):
                torch.manual_seed(23)
                encoder = DepthEncoder(ENCODER_PHP)
                packed = torch.randn(batch, n, TRANSPORT_DIM)
                with torch.no_grad():
                    emb = encoder.cnn(
                        packed[:, :, PROPRIO_DIM:].reshape(batch * n, *CAMERA_SHAPE)
                    ).reshape(batch, n, 32)
                scores = {}
                for storage in ("embeddings", "frames"):
                    layout = WindowLayout(n, 1, storage, temporal, encoder=ENCODER_PHP)
                    scores[storage] = TimeConditionedScore(
                        PROPRIO_DIM,
                        12,
                        width=16,
                        layers=2,
                        camera_shape=CAMERA_SHAPE,
                        window=layout,
                        encoder_kind=ENCODER_PHP,
                    )
                    scores[storage].depth_encoder.load_state_dict(encoder.state_dict())
                scores["frames"].load_state_dict(scores["embeddings"].state_dict())
                past = torch.cat(
                    (packed[:, : n - 1, :PROPRIO_DIM], emb[:, : n - 1]), dim=-1
                )
                flat_emb = torch.cat(
                    (past.reshape(batch, (n - 1) * 79), packed[:, n - 1]), dim=-1
                )
                flat_frames = packed.reshape(batch, n * TRANSPORT_DIM)
                latent = torch.randn(batch, 12)
                out_emb = scores["embeddings"](latent, flat_emb, 3)
                out_frames = scores["frames"](latent, flat_frames, 3)
                self.assertTrue(
                    torch.allclose(out_emb, out_frames, rtol=1e-6, atol=1e-6)
                )

    def test_memory_estimate_follows_the_encoder(self) -> None:
        from tests.trudi.test_depth_window_storage import history_spec

        spec = history_spec(2.0, 5, "tconv", "embeddings")
        v1 = estimate_window_memory(spec, 64, 8)
        php = estimate_window_memory(spec, 64, 8, encoder=ENCODER_PHP)
        n_rows = php["ring_bytes"] // (64 * 4)  # ring rows * row_width
        self.assertEqual(v1["embeddings_bytes"], 8 * 64 * 64 * 4)
        self.assertEqual(php["embeddings_bytes"], 8 * 64 * 32 * 4)
        self.assertEqual(v1["ring_bytes"] // 111, php["ring_bytes"] // 79)
        self.assertGreater(php["activation_bytes"], v1["activation_bytes"])
        self.assertGreater(n_rows, 0)


class SchemaTests(unittest.TestCase):
    def test_schema_records(self) -> None:
        from scaldp.config import load_config

        legacy = load_config(PRIV)
        php = load_config(PHP_PRIV)
        self.assertEqual(config_depth_encoder_kind(legacy), ENCODER_V1)
        self.assertEqual(config_depth_encoder_kind(php), ENCODER_PHP)
        v1_record = depth_checkpoint_schemas(legacy)["depth_encoder"]
        php_record = depth_checkpoint_schemas(php)["depth_encoder"]
        self.assertEqual(v1_record["kind"], "conv_elu_gap_v1")
        self.assertEqual((v1_record["latent_dim"], v1_record["fusion_dim"]), (64, 111))
        self.assertEqual(
            (php_record["kind"], php_record["latent_dim"], php_record["fusion_dim"]),
            ("php_small_v1", 32, 79),
        )
        # The legacy record is the one every pre-PF6 checkpoint carries.
        self.assertEqual(
            v1_record,
            {
                "kind": "conv_elu_gap_v1",
                "proprio_dim": 47,
                "camera_shape": [1, 58, 87],
                "channels": [1, 16, 32, 64],
                "kernels": [5, 3, 3],
                "strides": [2, 2, 2],
                "padding": 0,
                "latent_dim": 64,
                "fusion_dim": 111,
            },
        )

    def test_php_configs_differ_from_their_parents_only_by_the_network_key(
        self,
    ) -> None:
        from scaldp.config import load_config

        configs = ROOT / "configs/trudi"
        pairs = [
            (PRIV, PHP_PRIV),
            (combos.PRIV_WINDOW, PHP_PRIV_WINDOW),
            (combos.KD001, configs / "candidate_a_go2_depth_stairs_php_kd001.yaml"),
            (
                combos.WINDOW,
                configs / "candidate_a_go2_depth_stairs_php_window_kd001.yaml",
            ),
            (
                configs / "candidate_a_go2_depth_stairs_window_n100_kd001.yaml",
                configs / "candidate_a_go2_depth_stairs_php_window_n100_kd001.yaml",
            ),
        ]
        for parent, child in pairs:
            old, new = load_config(parent), load_config(child)
            self.assertEqual(new["network"]["depth_encoder"], "php_small_v1")
            new["network"].pop("depth_encoder")
            self.assertEqual(old, new)

    def test_unknown_encoder_and_non_depth_task_are_refused(self) -> None:
        from scaldp.config import load_config, validate_config

        config = load_config(PHP_PRIV)
        config["network"]["depth_encoder"] = "conv_elu_gap_v2"
        with self.assertRaisesRegex(ValueError, "not a known depth encoder"):
            validate_config(config)
        scan = load_config(ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml")
        scan["network"]["depth_encoder"] = ENCODER_PHP
        with self.assertRaisesRegex(ValueError, "requires a depth task"):
            validate_config(scan)


class TrainerRoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._temp.name)
        cls.teacher = combos.write_privileged_teacher(cls.tmp / "privileged")

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def _payload(self, base: Path, name: str):
        config = combos.pinned_config(base, self.teacher, self.tmp / name)
        trainer, runner, metrics = combos.stub_run(config)
        return config, trainer, metrics, copy.deepcopy(trainer.checkpoint_payload())

    def test_php_student_collects_updates_saves_reloads_with_the_privileged_teacher(
        self,
    ) -> None:
        config, trainer, metrics, payload = self._payload(PHP_PRIV, "php")
        self.assertEqual(trainer.actor.forward_score.depth_encoder.kind, ENCODER_PHP)
        self.assertEqual(
            trainer.actor.forward_score.net[0].in_features, 12 + 79 + 16
        )  # fourier time dim 16
        self.assertTrue(any(key.startswith("guided_kd") for key in metrics))
        self.assertEqual(
            payload["score_architecture"]["depth_encoder"]["kind"], "php_small_v1"
        )
        saved = self.tmp / "php" / "model.pt"
        torch.save(payload, saved)
        actions = combos.query_reloaded(config, saved, window=False)
        self.assertEqual(tuple(actions.shape), (combos.N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())
        # Round trip is exact: the reloaded actor carries the saved weights.
        from scaldp.trainers.base import create_base_trainer_from_checkpoint

        restored, _ = create_base_trainer_from_checkpoint(
            torch.load(saved, map_location="cpu", weights_only=False),
            combos.N_ENVS,
            "cpu",
        )
        for (name, left), (_, right) in zip(
            trainer.actor.state_dict().items(), restored.actor.state_dict().items()
        ):
            self.assertTrue(torch.equal(left, right), name)

    def test_schema_mismatch_is_refused_in_both_directions(self) -> None:
        from scaldp.trainers.base import create_base_trainer_from_checkpoint

        _, _, _, v1_payload = self._payload(PRIV, "v1")
        _, _, _, php_payload = self._payload(PHP_PRIV, "php2")
        self.assertEqual(
            v1_payload["score_architecture"]["depth_encoder"]["kind"], "conv_elu_gap_v1"
        )
        # Each payload validates under its own config.
        validate_base_checkpoint_payload(v1_payload)
        validate_base_checkpoint_payload(php_payload)
        # A v1 record under a config that selects php, and the reverse.
        for payload, selects in ((v1_payload, ENCODER_PHP), (php_payload, ENCODER_V1)):
            bad = copy.deepcopy(payload)
            bad["resolved_config"].setdefault("network", {})["depth_encoder"] = selects
            with self.assertRaisesRegex(
                ValueError, "does not match the encoder its resolved_config selects"
            ):
                validate_base_checkpoint_payload(bad)
            with self.assertRaisesRegex(ValueError, "does not match the encoder"):
                create_base_trainer_from_checkpoint(bad, combos.N_ENVS, "cpu")
        # A config-only mismatch at resume: the loading trainer selects the other encoder.
        _, trainer_v1, _, _ = self._payload(PRIV, "v1b")
        with self.assertRaisesRegex(ValueError, "score architecture mismatch|schema"):
            trainer_v1.load_checkpoint_payload(php_payload)

    def test_php_window_trainer_builds_79_d_rows(self) -> None:
        config, trainer, metrics, payload = self._payload(PHP_PRIV_WINDOW, "phpw")
        layout = trainer.window_layout
        self.assertEqual(
            layout, WindowLayout(20, 5, "embeddings", "tconv", encoder=ENCODER_PHP)
        )
        self.assertEqual(layout.row_width, 79)
        self.assertEqual(trainer.storage.embeddings.shape[-1], 32)
        self.assertEqual(trainer.window_carry.rows.shape[-1], 32)
        head = trainer.actor.forward_score.temporal_head
        self.assertEqual(sum(p.numel() for p in head.parameters()), 27_584)
        self.assertTrue(any(key.startswith("guided_kd") for key in metrics))
        saved = self.tmp / "phpw" / "model.pt"
        torch.save(payload, saved)
        from scaldp.training_eval.depth_adapters import (
            depth_policy_schema,
            load_depth_model,
        )
        from scaldp.training_eval.policy_adapters import sha256

        act, _, _, model = load_depth_model(
            saved,
            sha256(saved),
            depth_policy_schema(config),
            "go2_depth_trudi",
            "cpu",
            return_model=True,
        )
        self.assertEqual(model.window, layout)
        actions = act(combos.groups_batch())
        self.assertEqual(tuple(actions.shape), (combos.N_ENVS, 12))
        self.assertTrue(torch.isfinite(actions).all())

    def test_one_active_kd_update_with_the_privileged_teacher(self) -> None:
        config, trainer, metrics, _ = self._payload(PHP_PRIV, "kd")
        self.assertGreater(config["guided_distillation"]["lambda"], 0.0)
        self.assertIsNotNone(trainer.guided_kd)
        kd_keys = sorted(key for key in metrics if key.startswith("guided_kd"))
        self.assertIn("guided_kd/lambda", kd_keys)
        self.assertIn("guided_kd/loss_weighted", metrics)

        # The gradient-cosine diagnostics are 0/0 on a first update whose KL gradient
        # is zero; that holds for the original encoder too, so compare the sets.
        def nonfinite(values):
            return {
                k
                for k in kd_keys_of(values)
                if not torch.isfinite(torch.as_tensor(float(values[k])))
            }

        def kd_keys_of(values):
            return [k for k in values if k.startswith("guided_kd")]

        _, _, legacy_metrics, _ = self._payload(PRIV, "kd_v1")
        self.assertEqual(nonfinite(metrics), nonfinite(legacy_metrics))
        self.assertTrue(all("cosine" in k for k in nonfinite(metrics)))
        encoder = trainer.actor.forward_score.depth_encoder
        self.assertTrue(all(torch.isfinite(p).all() for p in encoder.parameters()))


class DaggerStudentTests(unittest.TestCase):
    def test_v1_model_record_is_the_pre_pf6_literal(self) -> None:
        from scaldp.config import load_config
        from scaldp.trainers.depth_dagger import _model_schema

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
        )
        self.assertEqual(
            _model_schema(config),
            {
                "class": "CNNModel",
                "version": 1,
                "hidden_dims": [512, 256, 128],
                "activation": "elu",
                "cnn": {
                    "output_channels": [16, 32, 64],
                    "kernel_size": [5, 3, 3],
                    "stride": [2, 2, 2],
                    "padding": "zeros",
                    "activation": "elu",
                    "max_pool": [False] * 3,
                    "global_pool": "avg",
                },
                "derived_padding": [[2, 1], [0, 0], [1, 0]],
            },
        )
        config["network"]["depth_encoder"] = ENCODER_PHP
        record = _model_schema(config)
        self.assertEqual(record["version"], 2)
        self.assertEqual(record["depth_encoder"]["kind"], ENCODER_PHP)
        self.assertNotIn("cnn", record)

    def test_shared_encoder_student_acts_and_old_student_is_unchanged(self) -> None:
        from tensordict import TensorDict

        from scaldp.trainers.depth_dagger import DepthDaggerRunner

        obs = TensorDict(
            {"actor": torch.randn(3, 47), "camera": torch.randn(3, *CAMERA_SHAPE)},
            batch_size=[3],
        )
        torch.manual_seed(1)
        old = DepthDaggerRunner._make_student(obs, "cpu")
        torch.manual_seed(1)
        new = DepthDaggerRunner._make_student(obs, "cpu", ENCODER_PHP)
        self.assertEqual(old.cnn_latent_dim, 64)
        self.assertEqual(new.cnn_latent_dim, 32)
        self.assertEqual(tuple(old(obs).shape), (3, 12))
        self.assertEqual(tuple(new(obs).shape), (3, 12))
        self.assertEqual(new.mlp[0].in_features, 47 + 32)
        self.assertEqual(old.mlp[0].in_features, 47 + 64)
        self.assertEqual(
            list(new.cnns["camera"].state_dict()), list(php_reference().state_dict())
        )
        new(obs).square().sum().backward()
        self.assertTrue(
            all(p.grad is not None for p in new.cnns["camera"].parameters())
        )


class DaggerCheckpointTests(unittest.TestCase):
    def _runner(self, root: Path, kind: str):
        from types import SimpleNamespace

        from tensordict import TensorDict

        from tests.trudi import test_go2_depth_dagger as dagger_fixture
        from scaldp.trainers.depth_dagger import DepthDaggerRunner
        from scaldp.supervision.guided_kd import resolve_guided_config

        settings, _ = dagger_fixture._fixture(root)
        config = dagger_fixture.dagger_fixture_config()
        config["guided_distillation"]["teacher"]["manifest"] = "configs/fake.json"
        resolve_guided_config(config, None, root)
        if kind != ENCODER_V1:
            config["network"]["depth_encoder"] = kind
        r = object.__new__(DepthDaggerRunner)
        r.device, r.groups = torch.device("cpu"), {"student": ["actor", "camera"]}
        r.obs = TensorDict(
            {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)},
            batch_size=[1],
        )
        r.student = DepthDaggerRunner._make_student(r.obs, r.device, kind)
        r.optimizer = torch.optim.Adam(r.student.parameters(), lr=1e-3)
        r.resolved_config, r.repo_root = config, root
        r.targets = SimpleNamespace(gate=SimpleNamespace(routing=settings.routing))
        r.storage, r.valid = (
            SimpleNamespace(step=0),
            torch.zeros(24, 1, dtype=torch.bool),
        )
        r.completed_cycles, r.optimizer_steps, r.transitions = 3, 2, 48
        return r

    def test_roundtrip_for_both_schemas_and_refusal_across_them(self) -> None:
        from scaldp.trainers.depth_dagger import DepthDaggerRunner

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payloads = {}
            for kind in (ENCODER_V1, ENCODER_PHP):
                runner = self._runner(root / kind, kind)
                payload = runner.checkpoint_payload()
                payloads[kind] = payload
                obs = {
                    "actor": torch.randn(2, 47),
                    "camera": torch.rand(2, 1, 58, 87) - 0.5,
                }
                restored = DepthDaggerRunner.from_checkpoint(copy.deepcopy(payload))
                self.assertTrue(torch.equal(runner.act(obs), restored.act(obs)))
            self.assertEqual(payloads[ENCODER_V1]["schemas"]["model"]["version"], 1)
            self.assertEqual(payloads[ENCODER_PHP]["schemas"]["model"]["version"], 2)
            for kind, other in ((ENCODER_V1, ENCODER_PHP), (ENCODER_PHP, ENCODER_V1)):
                # The student weights of one schema under the config of the other.
                bad = copy.deepcopy(payloads[kind])
                bad["student"] = copy.deepcopy(payloads[other]["student"])
                with self.assertRaises(ValueError):
                    DepthDaggerRunner.from_checkpoint(bad)
                # The model record of one schema under the config of the other.
                bad = copy.deepcopy(payloads[kind])
                bad["schemas"]["model"] = copy.deepcopy(
                    payloads[other]["schemas"]["model"]
                )
                with self.assertRaisesRegex(ValueError, "schemas disagree"):
                    DepthDaggerRunner.from_checkpoint(bad)


if __name__ == "__main__":
    unittest.main()
