"""Actor-only historical consumers keep source refusals and allocation limits."""
import ast
import copy
from pathlib import Path
import unittest


class HistoricalConsumerTests(unittest.TestCase):
    def test_decode_keeps_flags_clocks_and_has_no_training_allocation(self):
        import torch
        from unittest.mock import patch
        from tests.eval.test_adapters import BaseConstructorTests, guards
        from scaldp.policies.critic import DistributionalCritic
        from scaldp.inference.loading import load_base_actor_payload

        trainer, payload = BaseConstructorTests().fixture()
        original = DistributionalCritic.__init__
        schema_devices = []

        def meta_schema(model, *args, **kwargs):
            original(model, *args, **kwargs)
            schema_devices.extend(parameter.device.type for parameter in model.parameters())

        with guards(), patch.object(DistributionalCritic, '__init__', meta_schema), \
                patch('scaldp.supervision.guided_kd.GuidedKdLoss.__init__', side_effect=AssertionError('teacher allocation')):
            loaded = load_base_actor_payload(payload)
        self.assertTrue(schema_devices)
        self.assertEqual(set(schema_devices), {'meta'})
        self.assertFalse(any(hasattr(loaded, name) for name in ('critic', 'optimizer', 'storage', 'logger', 'env', 'guided_kd')))
        self.assertEqual(loaded.actor_normalizer.updates_enabled, trainer.actor_normalizer.updates_enabled)
        self.assertEqual(loaded.actor.training, trainer.actor.training)
        self.assertEqual(loaded.global_transitions, trainer.global_transitions)
        self.assertEqual(tuple(loaded.actor.state_dict()), tuple(trainer.actor.state_dict()))
        for name, parameter in loaded.actor.named_parameters():
            self.assertEqual(parameter.requires_grad, dict(trainer.actor.named_parameters())[name].requires_grad)
        raw = torch.linspace(-.2, .2, 468).reshape(2, 234)
        for sampler in ('ode', 'sde'):
            rng = torch.Generator().manual_seed(17)
            old_rng = torch.Generator().manual_seed(17)
            with torch.no_grad():
                actual = loaded.actor.sample(loaded.actor_normalizer(raw), sampler=sampler, generator=rng)
                expected = trainer.actor.sample(trainer.actor_normalizer(raw), sampler=sampler, generator=old_rng)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertTrue(torch.equal(rng.get_state(), old_rng.get_state()))

    def test_invalid_reference_critic_and_normalizers_still_refuse(self):
        import torch
        from tests.eval.test_adapters import BaseConstructorTests
        from scaldp.inference.loading import load_base_actor_payload
        _, payload = BaseConstructorTests().fixture()
        for key in ('reference_actor', 'critic', 'auxiliary_predictor', 'actor_normalizer', 'critic_normalizer'):
            bad = copy.deepcopy(payload)
            bad[key] = {}
            with self.subTest(field=key), self.assertRaises(RuntimeError):
                load_base_actor_payload(bad)
        bad = copy.deepcopy(payload)
        bad['reference_actor']['forward_score.net.0.weight'] = torch.zeros(1, 1)
        with self.assertRaisesRegex(RuntimeError, 'size mismatch'):
            load_base_actor_payload(bad)

    def test_consumers_import_source_owners(self):
        root = Path(__file__).resolve().parents[2]
        for name in ('src/scaldp/training_eval/policy_adapters.py', 'src/scaldp/playback/adapters/trudi.py',
                     'src/scaldp/playback/adapters/depth.py', 'src/scaldp/playback/adapters/ppo.py'):
            text = (root / name).read_text()
            self.assertIn('scaldp.inference.', text, name)
            tree = ast.parse(text)
            # The public loader keeps its R3c trainer return; actor consumers stay lower.
            tree.body = [node for node in tree.body
                         if not (isinstance(node, ast.FunctionDef)
                                 and node.name == 'load_ctrudi_checkpoint')]
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or '').startswith('scaldp.trainers'),
                                     f'{name}:{node.lineno}')
