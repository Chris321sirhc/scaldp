"""PF6b: the tanh-Gaussian comparison student reads depth through the shared encoder.

The Gaussian objective, KD term and scan behaviour are unchanged; only the
actor gains an optional camera path (transport 5093 -> php_small_v1 -> 79-D mean
input), mirroring how TruDi consumes depth.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from scaldp.trainers.base.registry import (
    depth_checkpoint_schemas,
    validate_base_checkpoint_payload,
)
from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM
from scaldp.observations.depth_encoder_ids import ENCODER_PHP, ENCODER_V1
from scaldp.policies.gaussian import GaussianActor

from tests.trudi import test_privfb_combinations as combos

ROOT = Path(__file__).resolve().parents[2]
GAUSSIAN_PHP = (
    ROOT
    / "configs/trudi/candidate_a_go2_depth_stairs_privileged_gaussian_php_kd001.yaml"
)
TRUDI_PHP = (
    ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_php_kd001.yaml"
)


def depth_actor(**kwargs) -> GaussianActor:
    return GaussianActor(
        PROPRIO_DIM, 12, width=16, layers=2, camera_shape=CAMERA_SHAPE, **kwargs
    )


class ActorTests(unittest.TestCase):
    def test_depth_actor_reads_79_d_through_the_shared_encoder(self) -> None:
        actor = depth_actor()
        self.assertEqual(actor.depth_encoder.kind, ENCODER_PHP)
        self.assertEqual(actor.mean_net[0].in_features, 79)
        transport = torch.randn(4, TRANSPORT_DIM)
        self.assertEqual(tuple(actor.mean(transport).shape), (4, 12))
        for sampler in ("sde", "ode"):
            self.assertEqual(
                tuple(actor.sample(transport, sampler=sampler).shape), (4, 12)
            )
        action, log_prob = actor.sample_with_log_prob(transport)
        self.assertTrue(torch.isfinite(action).all() and torch.isfinite(log_prob).all())

    def test_gradient_reaches_the_encoder_and_the_head(self) -> None:
        actor = depth_actor()
        action, log_prob = actor.sample_with_log_prob(torch.randn(3, TRANSPORT_DIM))
        (action.square().sum() - log_prob.sum()).backward()
        for name, parameter in actor.named_parameters():
            if name.startswith(("depth_encoder.", "mean_net.", "raw_log_sigma")):
                self.assertIsNotNone(parameter.grad, name)
        self.assertGreater(
            float(actor.depth_encoder.cnn[0].weight.grad.abs().sum()), 0.0
        )

    def test_the_legacy_encoder_and_wrong_shapes_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "shared encoder"):
            depth_actor(depth_encoder=ENCODER_V1)
        with self.assertRaisesRegex(ValueError, "observation_dim=47"):
            GaussianActor(234, 12, camera_shape=CAMERA_SHAPE)
        with self.assertRaisesRegex(ValueError, "fp32"):
            depth_actor().mean(torch.randn(2, 47))

    def test_scan_actor_is_unchanged(self) -> None:
        # No camera: the construction, parameter order and RNG draw are the old ones.
        torch.manual_seed(4)
        actor = GaussianActor(234, 12, width=32, layers=2)
        torch.manual_seed(4)
        reference = nn.Sequential(
            nn.Linear(234, 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Linear(32, 12),
        )
        self.assertIsNone(actor.depth_encoder)
        self.assertEqual(
            set(actor.state_dict()),
            {f"mean_net.{k}" for k in reference.state_dict()}
            | {"raw_log_sigma", "log_temperature", "log_lagrangian"},
        )
        for key, value in reference.state_dict().items():
            self.assertTrue(
                torch.equal(actor.state_dict()[f"mean_net.{key}"], value), key
            )

    def test_reference_copy_carries_its_own_encoder(self) -> None:
        actor = depth_actor()
        reference = actor.reference_copy()
        self.assertFalse(any(p.requires_grad for p in reference.parameters()))
        transport = torch.randn(2, TRANSPORT_DIM)
        self.assertTrue(torch.equal(actor.mean(transport), reference.mean(transport)))
        with torch.no_grad():
            actor.depth_encoder.cnn[0].weight.add_(1.0)
        self.assertFalse(torch.equal(actor.mean(transport), reference.mean(transport)))


class SchemaTests(unittest.TestCase):
    def test_gaussian_depth_config_resolves_to_the_shared_encoder_record(self) -> None:
        from scaldp.config import load_config

        config = load_config(GAUSSIAN_PHP)
        self.assertEqual(config["algorithm_profile"], "gaussian_reverse_base")
        record = depth_checkpoint_schemas(config)["depth_encoder"]
        self.assertEqual(
            (record["kind"], record["latent_dim"], record["fusion_dim"]),
            (ENCODER_PHP, 32, 79),
        )
        legacy = copy.deepcopy(config)
        legacy["network"].pop("depth_encoder")
        with self.assertRaisesRegex(
            ValueError, "require network.depth_encoder: php_small_v1"
        ):
            depth_checkpoint_schemas(legacy)

    def test_gaussian_and_trudi_php_configs_share_everything_but_the_policy_class(
        self,
    ) -> None:
        from scaldp.config import load_config

        gaussian, trudi = load_config(GAUSSIAN_PHP), load_config(TRUDI_PHP)
        for key in (
            "contract",
            "perception",
            "training",
            "network",
            "guided_distillation",
            "task_id",
        ):
            left, right = copy.deepcopy(gaussian[key]), copy.deepcopy(trudi[key])
            if key == "guided_distillation":
                left.pop("kd_sigma_stopgrad")
            if key == "network":
                # shared.yaml defaults: identical network block, both select php_small_v1.
                self.assertEqual(left, right)
            self.assertEqual(left, right, key)
        self.assertEqual(
            gaussian["diffusion"]["action_bounds"], trudi["diffusion"]["action_bounds"]
        )
        self.assertNotIn("eta_max_fraction", gaussian["diffusion"])


class TrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._temp.name)
        cls.teacher = combos.write_privileged_teacher(cls.tmp / "privileged")

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def _run(self, name: str = "g"):
        config = combos.pinned_config(GAUSSIAN_PHP, self.teacher, self.tmp / name)
        trainer, runner, metrics = combos.stub_run(config)
        return config, trainer, runner, metrics

    def test_cpu_update_with_the_privileged_teacher(self) -> None:
        config, trainer, runner, metrics = self._run()
        self.assertIsInstance(trainer.actor, GaussianActor)
        self.assertEqual(trainer.actor.depth_encoder.kind, ENCODER_PHP)
        self.assertEqual(config["contract"]["teacher_kind"], "privileged_critic")
        self.assertIsNotNone(trainer.guided_kd)
        self.assertTrue(hasattr(trainer.storage, "teacher_actions"))
        self.assertGreater(metrics["guided_kd/lambda"], 0.0)
        # The KD term did work on real rows and the Gaussian objective ran. Gradient
        # cosines and the means over the (empty) violated set are 0/0 on a first update.
        self.assertGreater(metrics["guided_kd/valid_fraction"], 0.0)
        finite = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        bad = {
            k
            for k, v in finite.items()
            if not torch.isfinite(torch.tensor(float(v)))
            and "cosine" not in k
            and not k.endswith("_violated")
        }
        self.assertEqual(bad, set())
        # The encoder moved off its init under the update.
        torch.manual_seed(0)
        fresh = GaussianActor(
            PROPRIO_DIM, 12, width=1, layers=1, camera_shape=CAMERA_SHAPE
        )
        self.assertFalse(
            torch.equal(
                fresh.depth_encoder.cnn[0].weight,
                trainer.actor.depth_encoder.cnn[0].weight,
            )
        )

    def test_checkpoint_round_trip_acts_identically(self) -> None:
        from scaldp.trainers.base import create_base_trainer_from_checkpoint

        config, trainer, runner, _ = self._run("g2")
        payload = trainer.checkpoint_payload()
        self.assertEqual(payload["format_version"], 5)
        self.assertEqual(payload["profile"], "gaussian_reverse_base")
        self.assertEqual(
            payload["score_architecture"]["depth_encoder"]["kind"], ENCODER_PHP
        )
        validate_base_checkpoint_payload(payload)
        saved = self.tmp / "g2" / "model.pt"
        torch.save(payload, saved)
        restored, _ = create_base_trainer_from_checkpoint(
            torch.load(saved, map_location="cpu", weights_only=False),
            combos.N_ENVS,
            "cpu",
        )
        self.assertIsInstance(restored.actor, GaussianActor)
        actor_rows = torch.stack(
            [combos.packed_row(3, e) for e in range(combos.N_ENVS)]
        )
        critic_rows = torch.stack(
            [combos.critic_row(3, e) for e in range(combos.N_ENVS)]
        )
        a, c = trainer.normalize_collection(actor_rows, critic_rows)
        b, d = restored.normalize_collection(actor_rows, critic_rows)
        left, _ = trainer.action_and_value(a, c, sampler="ode")
        right, _ = restored.action_and_value(b, d, sampler="ode")
        self.assertTrue(torch.equal(left, right))
        self.assertEqual(tuple(left.shape), (combos.N_ENVS, 12))

    def test_encoder_mismatch_is_refused(self) -> None:
        _, trainer, _, _ = self._run("g3")
        payload = copy.deepcopy(trainer.checkpoint_payload())
        bad = copy.deepcopy(payload)
        bad["resolved_config"]["network"]["depth_encoder"] = ENCODER_V1
        with self.assertRaises(ValueError):
            validate_base_checkpoint_payload(bad)
        # A diffusion-profile payload cannot pose as a Gaussian one.
        bad = copy.deepcopy(payload)
        bad["profile"] = "canonical_reverse_base"
        with self.assertRaises(ValueError):
            validate_base_checkpoint_payload(bad)

    def test_the_gaussian_arm_without_the_shared_encoder_is_refused_at_build(
        self,
    ) -> None:
        from scaldp.trainers.base import create_base_trainer

        config = combos.pinned_config(GAUSSIAN_PHP, self.teacher, self.tmp / "g4")
        config["network"].pop("depth_encoder")
        with self.assertRaisesRegex(ValueError, "php_small_v1"):
            create_base_trainer(config, combos.N_ENVS, "cpu")


if __name__ == "__main__":
    unittest.main()
