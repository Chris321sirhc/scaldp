"""R9 L01: lower codec ownership, historical identity and seeded Base parity."""
import ast
import copy
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from scripts.check_concern_boundaries import import_targets, module_name, strongly_connected
from scaldp.checkpoints.io import capture_rng_state, restore_rng_state
from scaldp.supervision.action_matching_config import (
    ACTION_MATCHING_MODE, ACTION_MATCHING_OBJECTIVE, shaping_contract,
    shaping_contract_digest,
)
from scaldp.trainers.action_matching import ActionMatchingTrainer
from tests.trudi import test_action_matching as fixtures
from scaldp.actions.projection import action_contract_digest

ROOT = Path(__file__).resolve().parents[2]
OWNER = 'scaldp.checkpoints.action_matching'
CODEC = 'scaldp.checkpoints.action_matching_codec'
TRAINER = 'scaldp.trainers.action_matching'


class CodecArchitectureTests(unittest.TestCase):
    def test_static_and_lazy_import_graph_has_no_action_matching_scc(self):
        paths = list((ROOT / 'src/scaldp').rglob('*.py'))
        modules = {module_name(path.relative_to(ROOT)): path for path in paths}
        graph = {name: set() for name in modules}
        for name, path in modules.items():
            # ast.walk deliberately includes function-local and TYPE_CHECKING imports.
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for _, target in import_targets(node, name, path.name == '__init__.py'):
                        while target and target not in modules:
                            target = target.rpartition('.')[0]
                        if target and target != name:
                            graph[name].add(target)
        convenience = 'scaldp.runs.action_matching_checkpoint'
        self.assertEqual(graph[OWNER], {convenience})
        self.assertIn(TRAINER, graph[convenience])  # Historical convenience loader stays.
        self.assertIn(CODEC, graph[TRAINER])
        self.assertNotIn(OWNER, graph[TRAINER])
        for group in strongly_connected(graph):
            self.assertFalse({OWNER, TRAINER} <= set(group), group)
        pending, reachable = [CODEC], set()
        while pending:
            name = pending.pop()
            if name not in reachable:
                reachable.add(name)
                pending.extend(graph[name])
        self.assertNotIn(TRAINER, reachable)

    def test_fresh_codec_import_loads_no_trainer_or_factory(self):
        result = subprocess.run(
            [sys.executable, '-B', '-c',
             "import sys; import scaldp.checkpoints.action_matching_codec; "
             "assert not any(name == 'scaldp.trainers' or "
             "name.startswith('scaldp.trainers.') for name in sys.modules); "
             "assert 'scaldp.checkpoints.action_matching' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_historical_exports_are_the_same_function_objects(self):
        from scaldp.checkpoints import action_matching as old
        from scaldp.checkpoints import action_matching_codec as codec
        self.assertEqual(codec.__all__, ['checkpoint_payload', 'load_checkpoint_payload'])
        for name in codec.__all__:
            self.assertIs(getattr(old, name), getattr(codec, name))
            self.assertEqual(getattr(old, name).__module__, CODEC)
            self.assertIn(name, old.__all__)


class CodecParityTests(unittest.TestCase):
    def assert_tree_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.device, expected.device)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        elif isinstance(expected, dict):
            self.assertEqual(list(actual), list(expected))
            for key in expected:
                self.assert_tree_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertIs(type(actual), type(expected))
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_tree_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def fixture(self, seed):
        torch.manual_seed(seed)
        # Reuse the existing small action-matching learner fixture.
        config = fixtures.ActionMatchingTrainerTests()._config()
        trainer = ActionMatchingTrainer(config, 1, 'cpu')
        trainer.base.actor_normalizer.mean.fill_(0.2)
        trainer.base.actor_normalizer.var.fill_(0.5)
        trainer.base.actor_normalizer.count.fill_(11)
        trainer.base.critic_normalizer.mean.fill_(0.3)
        trainer.base.global_transitions = 12
        trainer.base.iteration = 3
        # Non-empty optimizer state distinguishes load_training_state=False.
        for optimizer in (trainer.base.actor_optimizer, trainer.base.critic_optimizer):
            for group in optimizer.param_groups:
                for parameter in group['params']:
                    parameter.grad = torch.full_like(parameter, 0.01)
            optimizer.step()
            optimizer.zero_grad()
        scaling = {
            'coordinate': 'post_tanh_pre_action_scale', 'dimension': 29,
            'scale': [1.0] * 29, 'offset': [0.0] * 29,
            'joint_order': [f'joint_{index}' for index in range(29)],
        }
        scaling['sha256'] = action_contract_digest(scaling)
        contract = shaping_contract(config, action_contract=scaling,
                                    families=tuple(config['student']['families']),
                                    teacher_hashes={family: '0' * 64 for family in config['student']['families']})
        metadata = {'shaping_contract': contract,
                    'shaping_contract_sha256': shaping_contract_digest(contract)}
        return trainer, metadata

    def test_payload_and_restore_match_base_for_all_flag_combinations(self):
        from scaldp.checkpoints import action_matching_codec as codec
        original_rng = capture_rng_state()
        self.addCleanup(restore_rng_state, original_rng)
        source, metadata = self.fixture(17)
        metadata_before = copy.deepcopy(metadata)
        expected = source.base.checkpoint_payload(dict(metadata))
        expected['training_mode'] = ACTION_MATCHING_MODE
        expected['objective'] = ACTION_MATCHING_OBJECTIVE
        expected['metadata'].update(training_mode=ACTION_MATCHING_MODE,
                                    objective=ACTION_MATCHING_OBJECTIVE)
        payload = codec.checkpoint_payload(source, metadata)
        self.assert_tree_equal(payload, expected)
        self.assert_tree_equal(metadata, metadata_before)
        for restore_rng in (False, True):
            for load_training_state in (False, True):
                with self.subTest(restore_rng=restore_rng, load_training_state=load_training_state):
                    actual, _ = self.fixture(23)
                    reference, _ = self.fixture(23)
                    start_rng = capture_rng_state(actual.base.per_environment_generators)
                    flags = dict(restore_rng=restore_rng, load_training_state=load_training_state)
                    reference.base.load_checkpoint_payload(copy.deepcopy(expected), **flags)
                    reference_payload = reference.base.checkpoint_payload()
                    restore_rng_state(start_rng, actual.base.per_environment_generators)
                    with patch.object(actual.base.storage, 'load_checkpoint_state_dict',
                                      wraps=actual.base.storage.load_checkpoint_state_dict) as load_storage:
                        actual.load_checkpoint_payload(copy.deepcopy(payload), **flags)
                        self.assertEqual(load_storage.call_count, int(load_training_state))
                    self.assert_tree_equal(actual.base.checkpoint_payload(), reference_payload)
                    final_rng = capture_rng_state(actual.base.per_environment_generators)
                    self.assert_tree_equal(final_rng, payload['rng'] if restore_rng and load_training_state else start_rng)

    def test_exact_marker_refusals_precede_shaping_and_base_restore(self):
        from scaldp.checkpoints import action_matching_codec as codec
        trainer = Mock(config={})
        markers = dict(training_mode=ACTION_MATCHING_MODE, objective=ACTION_MATCHING_OBJECTIVE)
        cases = [({}, 'checkpoint is not marked as the action-matching objective')]
        for key in markers:
            for bad in (None, 'wrong'):
                cases.append((dict(markers, **{key: bad}),
                              'checkpoint is not marked as the action-matching objective'))
                cases.append((dict(markers, metadata=dict(markers, **{key: bad})),
                              'action-matching checkpoint metadata marker is missing'))
        for metadata in (None, [], {}):
            cases.append((dict(markers, metadata=metadata),
                          'action-matching checkpoint metadata marker is missing'))
        with patch.object(codec, 'validate_shaping_contract') as validate:
            for payload, message in cases:
                with self.subTest(payload=payload), self.assertRaises(ValueError) as caught:
                    codec.load_checkpoint_payload(trainer, payload)
                self.assertEqual(str(caught.exception), message)
            validate.assert_not_called()
            trainer.base.load_checkpoint_payload.assert_not_called()
        with patch.object(codec, 'validate_shaping_contract', side_effect=ValueError('shaping refusal')) as validate:
            with self.assertRaisesRegex(ValueError, '^shaping refusal$'):
                codec.load_checkpoint_payload(trainer, dict(markers, metadata=markers))
            validate.assert_called_once_with(markers, trainer.config)
            trainer.base.load_checkpoint_payload.assert_not_called()
