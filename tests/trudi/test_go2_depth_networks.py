from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from scaldp.observations.depth_transport import (
    CAMERA_SHAPE,
    DEPTH_FEATURE_DIM,
    TRANSPORT_DIM,
)
from scaldp.policies.depth import DepthEncoder
from scaldp.policies.diffusion import DiffusionActor
from scaldp.supervision.guided_kd import GuidedKdLoss


class DepthEncoderTests(unittest.TestCase):
    def test_shape_image_sensitivity_and_finite_cnn_gradients(self) -> None:
        torch.manual_seed(41)
        encoder = DepthEncoder()
        proprio = torch.randn(2, 47)
        images = torch.randn(2, *CAMERA_SHAPE)
        packed = torch.cat((proprio, images.flatten(start_dim=1)), dim=1)
        output = encoder(packed)
        self.assertEqual(tuple(output.shape), (2, DEPTH_FEATURE_DIM))
        self.assertTrue(torch.equal(output[:, :47], proprio))
        self.assertFalse(torch.allclose(output[0, 47:], output[1, 47:]))

        output[:, 47:].square().sum().backward()
        gradients = [parameter.grad for parameter in encoder.cnn.parameters()]
        self.assertTrue(all(grad is not None for grad in gradients))
        self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))
        self.assertTrue(all(float(grad.abs().sum()) > 0 for grad in gradients))

    def test_rejects_malformed_transport(self) -> None:
        encoder = DepthEncoder()
        with self.assertRaisesRegex(ValueError, "fp32"):
            encoder(torch.zeros(2, TRANSPORT_DIM - 1))
        with self.assertRaisesRegex(ValueError, "fp32"):
            encoder(torch.zeros(2, 1, TRANSPORT_DIM))
        with self.assertRaisesRegex(ValueError, "fp32"):
            encoder(torch.zeros(2, TRANSPORT_DIM, dtype=torch.float64))


class DepthDiffusionTests(unittest.TestCase):
    def _actor(self) -> DiffusionActor:
        torch.manual_seed(17)
        return DiffusionActor(
            47, 12, steps=2, width=8, layers=1, camera_shape=CAMERA_SHAPE
        )

    def _observations(self, batch: int = 2) -> torch.Tensor:
        return torch.randn(batch, TRANSPORT_DIM)

    def test_sampling_trace_objective_and_frozen_reference(self) -> None:
        actor = self._actor()
        observation = self._observations()
        reference = actor.reference_copy()
        live_cnn = actor.forward_score.depth_encoder.cnn
        ref_cnn = reference.forward_score.depth_encoder.cnn
        self.assertNotEqual(
            next(live_cnn.parameters()).data_ptr(),
            next(ref_cnn.parameters()).data_ptr(),
        )
        self.assertTrue(
            all(not parameter.requires_grad for parameter in ref_cnn.parameters())
        )
        with torch.no_grad():
            ode1 = actor.sample(observation, "ode", torch.Generator().manual_seed(4))
            ode2 = actor.sample(observation, "ode", torch.Generator().manual_seed(4))
            action, trace = actor.sample(
                observation, "sde", torch.Generator().manual_seed(5), True
            )
            log_prob = actor.log_prob_from_trace(observation, trace)
        self.assertEqual(tuple(action.shape), (2, 12))
        self.assertTrue(torch.isfinite(action).all() and torch.isfinite(log_prob).all())
        self.assertTrue(torch.equal(ode1, ode2))
        objective, _ = actor.trajectory_dime_loss(
            observation.requires_grad_(),
            torch.zeros(2, 261),
            lambda _obs, actions: actions.square().sum(-1),
            reference,
            1e6,
            generator=torch.Generator().manual_seed(6),
        )
        objective.backward()
        camera_grad = observation.grad[:, 47:]
        self.assertTrue(torch.isfinite(objective) and torch.isfinite(camera_grad).all())
        self.assertGreater(float(camera_grad.abs().sum()), 0)

    def test_guided_score_uses_depth_encoder_and_flat_none_keeps_keys(self) -> None:
        actor = self._actor()
        settings = SimpleNamespace(
            active=True,
            routing=None,
            smoothing_std=0.2,
            kd_seed_offset=1,
            lambda_=0.1,
            delta=0.95,
            eta_min=1e-5,
            a_min=0.01,
        )
        guided = GuidedKdLoss(
            settings,
            steps=2,
            action_dim=12,
            initial_std=2.5,
            seed=3,
            device=torch.device("cpu"),
        )
        features = self._observations()
        loss, _ = guided(
            actor,
            features,
            torch.zeros(2, 12),
            torch.ones(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
        )
        loss.backward()
        self.assertGreater(
            float(actor.forward_score.depth_encoder.cnn[0].weight.grad.abs().sum()), 0
        )
        torch.manual_seed(33)
        flat = DiffusionActor(4, 3, steps=1, width=8, layers=1)
        flat_next_rng = torch.rand(1)
        torch.manual_seed(33)
        flat_none = DiffusionActor(4, 3, steps=1, width=8, layers=1, camera_shape=None)
        flat_none_next_rng = torch.rand(1)
        self.assertEqual(flat.state_dict().keys(), flat_none.state_dict().keys())
        self.assertTrue(
            all(
                torch.equal(value, flat_none.state_dict()[key])
                for key, value in flat.state_dict().items()
            )
        )
        self.assertTrue(torch.equal(flat_next_rng, flat_none_next_rng))
        self.assertIsNone(flat.forward_score.depth_encoder)

    def test_depth_rejects_wrong_shape_and_legacy_actor(self) -> None:
        with self.assertRaisesRegex(ValueError, "camera_shape"):
            DiffusionActor(47, 12, camera_shape=(1, 58, 86))
        with self.assertRaisesRegex(ValueError, "canonical score path"):
            DiffusionActor(47, 12, legacy=True, camera_shape=CAMERA_SHAPE)
