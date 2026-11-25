"""CPU producer parity for flat PPO, including unseen values on constant dims."""

import copy
import unittest
from types import SimpleNamespace

import torch
from rsl_rl.modules import EmpiricalNormalization

from scaldp.eval.adapters.flat import ppo_model
from scaldp.supervision.ppo import _actor_state
from .test_adapters import ROOT, PINS, make_cell, guards
from .test_adapters_real import SCAN, real_ref


def producer_actor(payload, eps=None):
    """Build native normalization + independent ELU MLP from producer weights."""
    state, network_prefix, normalizer_prefix = _actor_state(payload)
    weights = sorted(
        (int(k[len(network_prefix) :].split(".")[0]), v)
        for k, v in state.items()
        if k.startswith(network_prefix) and k.endswith(".weight")
    )
    layers = []
    for i, (_, weight) in enumerate(weights):
        layers.append(torch.nn.Linear(weight.shape[1], weight.shape[0]))
        if i < len(weights) - 1:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Module()
    actor.mlp = torch.nn.Sequential(*layers)
    actor.mlp.load_state_dict(
        {
            k[len(network_prefix) :]: v
            for k, v in state.items()
            if k.startswith(network_prefix)
        }
    )
    actor.obs_normalizer = (
        EmpiricalNormalization(weights[0][1].shape[1])
        if eps is None
        else EmpiricalNormalization(weights[0][1].shape[1], eps=eps)
    )
    actor.obs_normalizer.load_state_dict(
        {
            k[len(normalizer_prefix) :]: v
            for k, v in state.items()
            if k.startswith(normalizer_prefix)
        }
    )
    return actor.eval().requires_grad_(False)


class FlatNormalizerTests(unittest.TestCase):
    def test_compact_bundle_uses_pinned_manifest_clock_and_epsilon(self):
        payload = {"actor_state_dict": self.payload["actor_state_dict"]}
        row = next(iter(self.source["specialists"].values()))
        row.update(iterations=2, inference_bundle={"size_bytes": 1},
                   source_checkpoint={"source_checkpoint_sha256": "a" * 64})
        self.source["loading"] = {"activation": "ELU", "normalizer_epsilon": 0.01}
        model, _, normalizer, provenance = ppo_model(payload, self.spec, self.source, self.ref, "cpu")
        self.assertEqual(normalizer["eps"], 0.01)
        self.assertEqual(provenance["iteration"], 1)
        expected = producer_actor(payload, eps=0.01)
        x = torch.tensor([[0.4, 0.8, 1.2]])
        self.assertTrue(torch.equal(model(x), expected.mlp(expected.obs_normalizer(x))))
        del row["source_checkpoint"]
        with self.assertRaisesRegex(ValueError, "pinned producer"):
            ppo_model(payload, self.spec, self.source, self.ref, "cpu")

    def setUp(self):
        torch.manual_seed(21)
        self.payload = {
            "actor_state_dict": {
                "mlp.0.weight": torch.randn(4, 3),
                "mlp.0.bias": torch.randn(4),
                "mlp.2.weight": torch.randn(2, 4),
                "mlp.2.bias": torch.randn(2),
                "obs_normalizer._mean": torch.tensor([[0.2, 0.3, 0.4]]),
                "obs_normalizer._std": torch.tensor([[0.0, 0.001, 0.8]]),
                "obs_normalizer._var": torch.tensor([[0.0, 0.000001, 0.64]]),
                "obs_normalizer.count": torch.tensor(10),
            },
            "iter": 1,
        }
        self.spec = SimpleNamespace(
            actor_obs_dim=3, action_dim=2, control_frequency_hz=50
        )
        self.ref = SimpleNamespace(
            loader="ppo_rsl_rl",
            checkpoint=SimpleNamespace(sha256="test-sha"),
            provenance={
                "training_task_id": "synthetic",
                "training_seed": 0,
                "transitions": 12,
            },
        )
        self.source = {
            "contract": {
                "actor_observation_dim": 3,
                "action_dim": 2,
                "control_frequency_hz": 50,
            },
            "trainer": {"num_envs": 2, "rollout_steps_per_env_per_iteration": 3},
            "specialists": {
                "test": {
                    "checkpoint": {"sha256": "test-sha"},
                    "task_id_as_trained": "synthetic",
                    "seed": 0,
                    "transitions": 12,
                }
            },
        }

    def check_parity(self, eps):
        actor, _, identity, _ = ppo_model(
            self.payload, self.spec, self.source, self.ref, "cpu"
        )
        producer = producer_actor(self.payload, eps)
        x = torch.tensor([[0.7, -0.2, 1.0], [-0.8, 1.3, -1.0]])
        expected = producer.obs_normalizer(x)
        torch.testing.assert_close(actor.obs_normalizer(x), expected, atol=0, rtol=0)
        torch.testing.assert_close(actor(x), producer.mlp(expected), atol=0, rtol=0)
        self.assertEqual(identity["eps"], eps)
        self.assertEqual(identity["formula"], "(x-mean)/(std+eps)")
        self.assertFalse(actor.obs_normalizer.training)
        return actor

    def test_zero_std_producer_default(self):
        actor = self.check_parity(0.01)
        self.assertEqual(
            float(actor.obs_normalizer(torch.tensor([[0.7, 0.3, 0.4]]))[0, 0]), 50.0
        )
        legacy = (torch.tensor(0.7) - 0.2) / 1e-8
        self.assertGreater(float(legacy), 1e7)

    def test_checkpoint_eps_and_producer_metadata_eps(self):
        self.source["loading"] = {}
        for owner in (self.payload, self.source["loading"]):
            owner["normalizer_eps"] = 0.025
            self.check_parity(0.025)
            del owner["normalizer_eps"]
        self.payload["metadata"] = {"actor_obs_normalizer": {"eps": 0.04}}
        self.check_parity(0.04)

    def test_invalid_or_conflicting_eps_refused(self):
        for value in (0.0, -0.1, float("nan"), float("inf"), True, "0.01", None):
            with self.subTest(eps=value):
                self.payload["normalizer_eps"] = value
                with self.assertRaisesRegex(ValueError, "normalizer eps"):
                    ppo_model(self.payload, self.spec, self.source, self.ref, "cpu")
        self.payload["normalizer_eps"] = 0.01
        self.source["loading"] = {"normalizer_eps": 0.02}
        with self.assertRaisesRegex(ValueError, "conflicting"):
            ppo_model(self.payload, self.spec, self.source, self.ref, "cpu")

    def test_missing_normalizer_still_refused(self):
        self.payload["actor_state_dict"] = {
            k: v
            for k, v in self.payload["actor_state_dict"].items()
            if not k.startswith("obs_normalizer.")
        }
        with self.assertRaisesRegex(ValueError, "learned normalizer is required"):
            ppo_model(self.payload, self.spec, self.source, self.ref, "cpu")

    def test_unrelated_generic_normalizer_cannot_set_eps(self):
        for owner in (self.payload, self.source):
            owner["normalizer"] = {"eps": 0.9}
        self.check_parity(0.01)
        _, _, identity, _ = ppo_model(
            self.payload, self.spec, self.source, self.ref, "cpu"
        )
        self.assertTrue(identity["eps_fallback"])
        self.assertIn("normalization.py:18,48", identity["producer_default_source"])
        self.source["obs_normalizer"] = {"eps": 0.03}
        self.check_parity(0.03)
        _, _, identity, _ = ppo_model(
            self.payload, self.spec, self.source, self.ref, "cpu"
        )
        self.assertFalse(identity["eps_fallback"])
        self.assertEqual(identity["eps_source"], ["producer.obs_normalizer.eps"])
        self.assertIsNone(identity["producer_default_source"])

    def test_safe_rl_requires_source_eps_and_rsl_oracle_keep_default(self):
        from scaldp.eval.adapters.common import UnsupportedActor

        for loader in ("ppo_rsl_rl", "oracle_ppo"):
            self.ref.loader = loader
            self.check_parity(0.01)
            _, _, identity, _ = ppo_model(
                self.payload, self.spec, self.source, self.ref, "cpu"
            )
            self.assertTrue(identity["eps_fallback"])
        self.ref.loader = "ppo_safe_rl"
        for checkpoint_eps in (None, 0.02):
            if checkpoint_eps is not None:
                self.payload["normalizer_eps"] = checkpoint_eps
            with self.assertRaisesRegex(
                UnsupportedActor, "safe_rl/safe_rl/modules/normalizer.py"
            ):
                ppo_model(self.payload, self.spec, self.source, self.ref, "cpu")
        del self.payload["normalizer_eps"]
        self.source["normalizer"] = {"eps": 0.02}
        with self.assertRaisesRegex(UnsupportedActor, "source-declared"):
            ppo_model(self.payload, self.spec, self.source, self.ref, "cpu")
        self.source["loading"] = {"normalizer_eps": 0.02}
        self.check_parity(0.02)
        _, _, identity, _ = ppo_model(
            self.payload, self.spec, self.source, self.ref, "cpu"
        )
        self.assertFalse(identity["eps_fallback"])
        self.assertEqual(identity["eps_source"], ["producer.loading.normalizer_eps"])

    @unittest.skipUnless(
        (ROOT / SCAN).is_file(), "requires dispatch read-only scan artifact mount"
    )
    def test_real_scan_random_nonzero_constant_dims_input_and_mean_action_parity(self):
        from scaldp.eval.adapters import describe_policy, load_actor
        from scaldp.eval.resolve import resolve_cell

        ref = real_ref("scan")
        payload = torch.load(
            ref.checkpoint.path, map_location="cpu", weights_only=False
        )
        producer = producer_actor(payload)
        with guards():
            desc = describe_policy(ref)
            actor = load_actor(ref, resolve_cell(make_cell(ref), desc, PINS), "cpu")
        zero = producer.obs_normalizer._std.squeeze(0) == 0
        self.assertTrue(bool(zero.any()))
        before = copy.deepcopy(actor.model.state_dict())
        generator = torch.Generator().manual_seed(934)
        for n in (1, 2, 17):
            x = torch.randn(n, 234, generator=generator)
            x[:, zero] = producer.obs_normalizer._mean[:, zero] + 0.37
            with torch.inference_mode():
                normalized = producer.obs_normalizer(x)
                torch.testing.assert_close(
                    actor.model.obs_normalizer(x), normalized, atol=0, rtol=0
                )
                expected = producer.mlp(normalized)
                actual = actor.model(x)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            print(
                "REAL producer parity batch",
                n,
                "zero_std_dims",
                int(zero.sum()),
                "max_abs_action_diff",
                float((actual - expected).abs().max()),
                flush=True,
            )
        self.assertTrue(
            all(torch.equal(before[k], v) for k, v in actor.model.state_dict().items())
        )
        actor.close()
