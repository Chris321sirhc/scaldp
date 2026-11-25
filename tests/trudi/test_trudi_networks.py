from __future__ import annotations

import unittest

import torch
from torch import nn

from scaldp.policies.diffusion import DiffusionActor
from scaldp.policies.critic import DistributionalCritic, hl_gauss
from scaldp.policies.time import FourierTimeCoder
from scaldp.policies.score import TimeConditionedScore


class TestHLGauss(unittest.TestCase):
    def test_centre_edges_and_legacy_pdf_path(self) -> None:
        values = torch.tensor([[-1.0], [0.0], [1.0]])
        probabilities = hl_gauss(values, -1.0, 1.0, 3)
        self.assertTrue(
            torch.allclose(probabilities.sum(dim=-1), torch.ones(3), atol=1e-6)
        )
        self.assertGreater(float(probabilities[1, 1]), float(probabilities[1, 0]))
        self.assertGreater(float(probabilities[1, 1]), float(probabilities[1, 2]))
        self.assertTrue(
            torch.equal(
                hl_gauss(torch.tensor([[-99.0]]), -1.0, 1.0, 3),
                hl_gauss(torch.tensor([[-1.0]]), -1.0, 1.0, 3),
            )
        )
        self.assertTrue(
            torch.equal(
                hl_gauss(torch.tensor([[99.0]]), -1.0, 1.0, 3),
                hl_gauss(torch.tensor([[1.0]]), -1.0, 1.0, 3),
            )
        )

        critic = DistributionalCritic(
            2, 1, width=4, atoms=3, support=(-1.0, 1.0), target_mode="pdf_centres"
        )
        target = torch.tensor([0.25])
        weights = torch.exp(
            -0.5
            * ((critic.support.reshape(1, -1) - target.reshape(-1, 1)) / 1.0).square()
        )
        self.assertTrue(
            torch.equal(
                critic.target_distribution(target),
                weights / weights.sum(dim=-1, keepdim=True),
            )
        )


class TestZeroDist(unittest.TestCase):
    def test_zero_prior_initialisation_shift_and_gradient(self) -> None:
        critic = DistributionalCritic(
            2, 1, width=4, atoms=5, support=(0.0, 4.0), zero_dist_prior=True
        )
        self.assertTrue(
            torch.equal(
                critic.zero_dist.detach(), hl_gauss(torch.zeros(1), 0.0, 4.0, 5)
            )
        )
        with torch.no_grad():
            for parameter in critic.value_head.parameters():
                parameter.zero_()
        observation, action = torch.zeros(3, 2), torch.zeros(3, 1)
        self.assertLess(float(critic(observation, action).mean()), 2.0)
        before = critic.zero_dist.detach().clone()
        critic.loss(observation, action, torch.ones(3)).backward()
        torch.optim.SGD(critic.parameters(), lr=0.1).step()
        self.assertFalse(torch.equal(before, critic.zero_dist.detach()))


class TestScoreDepth(unittest.TestCase):
    def test_two_hidden_layers_match_reference_depth(self) -> None:
        score = TimeConditionedScore(
            4, 3, width=512, layers=2, time_embedding="fourier_mlp", activation=nn.GELU
        )
        linears = [module for module in score.net if isinstance(module, nn.Linear)]
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in linears],
            [(23, 512), (512, 512), (512, 3)],
        )
        self.assertEqual(
            sum(isinstance(module, nn.LayerNorm) for module in score.net), 1
        )
        self.assertIsInstance(score.net[3], nn.LayerNorm)


class TestFourierTimeCoder(unittest.TestCase):
    def test_shape_gradient_and_sinusoidal_state_dict(self) -> None:
        coder = FourierTimeCoder()
        output = coder(torch.tensor([0, 1, 2]))
        self.assertEqual(tuple(output.shape), (3, 16))
        output.sum().backward()
        self.assertIsNotNone(coder.timestep_phase.grad)
        score = TimeConditionedScore(
            4, 3, width=8, layers=1, time_embedding="sinusoidal"
        )
        self.assertEqual(
            {key.removeprefix("net.") for key in score.state_dict()},
            set(score.net.state_dict()),
        )


class TestScoreClip(unittest.TestCase):
    def test_clip_can_be_enabled_or_disabled(self) -> None:
        clipped = TimeConditionedScore(2, 1, width=2, layers=1, output_clip=1e4)
        unclipped = TimeConditionedScore(2, 1, width=2, layers=1, output_clip=None)
        for score in (clipped, unclipped):
            with torch.no_grad():
                for layer in score.net:
                    if isinstance(layer, nn.Linear):
                        layer.weight.fill_(1e5)
                        layer.bias.fill_(1e5)
        latent, observation = torch.ones(1, 1), torch.ones(1, 2)
        self.assertLessEqual(float(clipped(latent, observation, 0).abs().max()), 1e4)
        self.assertGreater(float(unclipped(latent, observation, 0).abs().max()), 1e4)


class TestScoreActivation(unittest.TestCase):
    def test_score_activation_does_not_change_critic_activation(self) -> None:
        gelu = TimeConditionedScore(2, 1, width=4, layers=1, activation=nn.GELU)
        silu = TimeConditionedScore(2, 1, width=4, layers=1, activation=nn.SiLU)
        self.assertTrue(any(isinstance(module, nn.GELU) for module in gelu.net))
        self.assertTrue(any(isinstance(module, nn.SiLU) for module in silu.net))
        critic = DistributionalCritic(2, 1, width=4, atoms=3, support=(-1.0, 1.0))
        self.assertTrue(any(isinstance(module, nn.SiLU) for module in critic.modules()))


class TestBlockParity(unittest.TestCase):
    def test_critic_one_layer_has_reference_block_shapes(self) -> None:
        critic = DistributionalCritic(4, 2, width=512, atoms=151, feature_dim=512)
        linears = {
            name: [
                (layer.in_features, layer.out_features)
                for layer in module
                if isinstance(layer, nn.Linear)
            ]
            for name, module in (
                ("encoder", critic.encoder),
                ("head", critic.value_head),
                ("predictor", critic.auxiliary_predictor),
            )
        }
        self.assertEqual(linears["encoder"], [(6, 512), (512, 512)])
        self.assertEqual(linears["head"], [(512, 512), (512, 151)])
        self.assertEqual(linears["predictor"], [(512, 512), (512, 512)])


class TestActorSwitchThreading(unittest.TestCase):
    def test_each_actor_switch_is_independent(self) -> None:
        actor = DiffusionActor(
            3, 2, steps=1, width=4, layers=1, score_activation="gelu"
        )
        self.assertTrue(
            any(isinstance(module, nn.GELU) for module in actor.forward_score.net)
        )
        actor = DiffusionActor(
            3, 2, steps=1, width=4, layers=1, time_embedding="fourier_mlp"
        )
        self.assertIsInstance(actor.forward_score.time_coder, FourierTimeCoder)
        actor = DiffusionActor(3, 2, steps=1, width=4, layers=1, score_output_clip=1e4)
        self.assertEqual(actor.forward_score.output_clip, 1e4)
