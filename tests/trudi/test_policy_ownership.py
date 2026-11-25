"""P2 public surfaces preserve actor state and constructor RNG order."""

import subprocess
import sys
import unittest


class HostLightSpecTests(unittest.TestCase):
    def test_registry_names_canonical_policy_owners(self):
        from scaldp.registry import FAMILIES

        expected = {
            "trudi": "scaldp.policies.diffusion",
            "forward_trudi": "scaldp.policies.diffusion",
            "gaussian": "scaldp.policies.gaussian",
            "depth_student": "scaldp.policies.diffusion",
        }
        for family in FAMILIES:
            if family.name in expected:
                self.assertEqual(family.policy.module, expected[family.name])

    def test_spec_import_draws_no_torch_dependency(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                'import sys; import scaldp.policies.specs; assert "torch" not in sys.modules',
            ],
            check=True,
        )


class ActorOwnershipTests(unittest.TestCase):
    def test_factory_matches_direct_constructor_including_rng_and_order(self):
        import torch
        from scaldp.policies.diffusion import DiffusionActor
        from scaldp.policies.factory import build_actor
        from scaldp.policies.specs import decode_actor_spec

        contract = dict(actor_observation_dim=4, action_dim=3)
        network = dict(actor_width=8, actor_layers=1)
        diffusion = dict(steps=2, initial_std=1.0)
        torch.manual_seed(71)
        direct = DiffusionActor(4, 3, 2, 1.0, 8, 1)
        rng = torch.get_rng_state().clone()
        torch.manual_seed(71)
        factory = build_actor(decode_actor_spec(contract, network, diffusion))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(list(direct.state_dict()), list(factory.state_dict()))
        self.assertEqual(
            [k for k, _ in direct.named_parameters()],
            [k for k, _ in factory.named_parameters()],
        )
        for k, v in direct.state_dict().items():
            self.assertTrue(torch.equal(v, factory.state_dict()[k]), k)

    def test_schedule_and_witness_are_detached_copies_without_rng_draws(self):
        import torch
        from scaldp.policies.diffusion import DiffusionActor

        actor = DiffusionActor(
            47, 12, steps=2, width=8, layers=1, camera_shape=(1, 58, 87)
        )
        rng = torch.get_rng_state().clone()
        snap = actor.schedule_snapshot()
        witness = actor.encoder_witness()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(snap.ordering, "sampler_step")
        self.assertEqual(tuple(snap.eta.shape), (2, 12))
        self.assertFalse(snap.eta.requires_grad)
        snap.eta.zero_()
        self.assertTrue(torch.all(actor.schedule_snapshot().eta > 0))
        saved = witness.state_dict()
        for v in saved.values():
            v.zero_()
        self.assertTrue(
            any(
                torch.any(v != 0) for v in actor.encoder_witness().state_dict().values()
            )
        )
        latent = torch.zeros(1, 12)
        obs = torch.zeros(1, 5093)
        actor.denoising_score(latent, obs, 0).sum().backward()
        self.assertTrue(
            any(
                p.grad is not None
                for p in actor.forward_score.depth_encoder.parameters()
            )
        )
        self.assertIs(actor.prepare_condition(obs), obs)

    def test_historical_symbols_are_identical_aliases(self):
        from trudi.diffusion import DiffusionActor as old
        from scaldp.policies.diffusion import DiffusionActor as new
        from trudi.depth import DepthEncoder as old_depth
        from scaldp.policies.depth import DepthEncoder as new_depth

        self.assertIs(old, new)
        self.assertIs(old_depth, new_depth)

    def test_gaussian_declares_absent_denoising_capabilities(self):
        from scaldp.policies.gaussian import GaussianActor

        actor = GaussianActor(4, 3, width=8)
        self.assertEqual(actor.architecture_manifest()["denoising"], False)
        self.assertIsNone(actor.encoder_witness())
        with self.assertRaises(NotImplementedError):
            actor.schedule_snapshot()
        with self.assertRaises(NotImplementedError):
            actor.denoising_score(None, None, 0)

    def test_structured_trajectory_loss_matches_legacy_loss(self):
        import torch
        from scaldp.policies.diffusion import DiffusionActor
        from scaldp.policies.gaussian import GaussianActor, gaussian_trajectory_loss
        from scaldp.policies.critic import DistributionalCritic

        for actor in (
            DiffusionActor(4, 3, steps=2, width=8, layers=1),
            GaussianActor(4, 3, width=8),
        ):
            critic = DistributionalCritic(5, 3, width=8, atoms=5, feature_dim=4)
            args = (
                torch.zeros(2, 4),
                torch.zeros(2, 5),
                critic,
                actor.reference_copy(),
                0.1,
            )
            result = actor.trajectory_terms(
                *args, generator=torch.Generator().manual_seed(23)
            )
            if isinstance(actor, DiffusionActor):
                old, _ = actor.trajectory_dime_loss(
                    *args, generator=torch.Generator().manual_seed(23)
                )
            else:
                old, _ = gaussian_trajectory_loss(
                    actor, *args, generator=torch.Generator().manual_seed(23)
                )
            self.assertTrue(torch.equal(result.loss, old))
            self.assertTrue(result.loss.requires_grad)
            self.assertTrue(all(not v.requires_grad for _, v in result.diagnostics))
            self.assertTrue(all(v.requires_grad for _, v in result.terms))
