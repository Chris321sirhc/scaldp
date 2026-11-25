"""R4a source ownership, decoder isolation and unchanged restore admission."""
import ast
import copy
import importlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class InferenceOwnershipTests(unittest.TestCase):
    def test_source_symbols_and_records_are_exact_reexports(self):
        pairs = {
            ('scaldp.eval.interfaces', 'scaldp.inference.contracts'):
                ('FileRef', 'PolicyDescription', 'FactRecord', 'FrozenFacts', 'freeze'),
            ('scaldp.eval.adapters.common', 'scaldp.checkpoints.source'):
                ('verify_file', 'read_payload', 'read_source', 'plain_recipe', 'validate_dimensions', 'validate_normalizer_state'),
            ('scaldp.eval.adapters.common', 'scaldp.inference.contracts'):
                ('UnsupportedActor', 'description'),
            ('scaldp.eval.adapters.common', 'scaldp.inference.adapters.common'):
                ('FrozenActor', 'freeze_module'),
            ('scaldp.eval.adapters.common', 'scaldp.inference.adapters.native'):
                ('source_recipe',),
            ('scaldp.eval.protocols.native', 'scaldp.inference.contracts'):
                ('facts',),
            ('scaldp.eval.adapters.flat', 'scaldp.inference.loading'):
                ('base_model',),
            ('scaldp.eval.adapters.depth', 'scaldp.inference.adapters.depth'):
                ('construct', 'dagger_model', 'ppo_model'),
            ('scaldp.eval.adapters.privileged', 'scaldp.inference.adapters.privileged'):
                ('construct',),
            ('scaldp.supervision.ppo', 'scaldp.inference.adapters.ppo'):
                ('FrozenPpoTeacher', '_ObservationNormalizer', '_actor_state'),
            ('scaldp.supervision.privileged_teacher', 'scaldp.inference.contracts'):
                ('PrivilegedTeacherContract', '_contract_from_stamp'),
            ('scaldp.training_eval.depth_adapters', 'scaldp.inference.inputs'):
                ('_groups',),
            ('trudi.depth_policy_adapters', 'scaldp.training_eval.depth_adapters'):
                ('load_depth_model',),
            ('trudi.depth_policy_adapters', 'scaldp.checkpoints.depth'):
                ('native_depth_checkpoint_stamp', 'depth_policy_schema', 'depth_policy_schema_version'),
        }
        for (old, new), names in pairs.items():
            old_module, new_module = importlib.import_module(old), importlib.import_module(new)
            for name in names:
                with self.subTest(symbol=name, old=old):
                    self.assertIs(getattr(old_module, name), getattr(new_module, name))

    def test_loading_import_does_not_import_lifecycle_owners(self):
        code = """
import sys
import scaldp.inference.loading
import scaldp.inference.adapters.flat
import scaldp.inference.adapters.depth
import scaldp.inference.adapters.privileged
for name in sys.modules:
    assert not any(name == prefix or name.startswith(prefix + '.')
                   for prefix in ('scaldp.trainers', 'scaldp.runs', 'scaldp.eval.runner')), name
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_inference_denial_fixture_catches_all_three_edges(self):
        from tests.architecture.test_concern_boundaries import guard
        import tempfile
        case = json.loads((ROOT / 'tests/architecture/fixtures/inference_lifecycle.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, source in case['files'].items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            findings = guard.check(root, dict(scan=['**/*.py'], exceptions=[], **case['manifest']))
        dependencies = [item for item in findings if item['rule'] == 'dependency']
        self.assertEqual(len(dependencies), 3, findings)

    def test_no_trainer_shell_in_the_source_loaders(self):
        for path in (ROOT / 'src/scaldp/inference').rglob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(node.func.attr, '__new__', str(path))

    def test_source_records_keep_freezing_equality_and_json(self):
        from scaldp.inference.contracts import PolicyDescription
        from scaldp.eval.interfaces import PolicyDescription as OldDescription
        values = ('p', 'go2', 'task', 'depth', {'groups': {'actor': [47]}},
                  {'dimension': 12}, 50, (), {}, {}, 'ode', {})
        source = PolicyDescription(*values)
        self.assertEqual(source, OldDescription(*values))
        self.assertIs(copy.deepcopy(source.observation), source.observation)
        self.assertEqual(json.loads(json.dumps(source.observation)), {'groups': {'actor': [47]}})
        with self.assertRaisesRegex(TypeError, 'frozen evaluation facts'):
            source.observation['groups']['actor'] = (48,)


class ActorDecodeTests(unittest.TestCase):
    def test_real_depth_source_loader_allocates_no_logger(self):
        import torch
        from unittest.mock import patch
        from tests.eval.test_adapters import guards
        from tests.eval.test_adapters_real import real_ref
        from scaldp.checkpoints.depth import depth_policy_schema
        from scaldp.inference.adapters.depth import load_depth_model
        ref = real_ref('depth')
        if not ref.checkpoint.path.is_file():
            self.skipTest('requires approved read-only depth artifact mount')
        schema = depth_policy_schema(task_id=ref.provenance['training_task_id'])
        # Native libraries initialize their own stdlib loggers on first import.
        # Check scaldp reconstruction after the declared runtime is imported.
        from src.tasks.velocity.config.go2 import depth_rl_cfg  # noqa: F401
        from rsl_rl.models import CNNModel  # noqa: F401
        with guards(), patch('logging.getLogger', side_effect=AssertionError('logger allocation')):
            act, digest, _, model = load_depth_model(ref.checkpoint.path, ref.checkpoint.sha256,
                schema, 'go2_depth_ppo', torch.device('cpu'), return_model=True)
        self.assertEqual(digest, ref.checkpoint.sha256)
        self.assertTrue(callable(act))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

    def test_dagger_source_keeps_current_admission_refusal_without_allocating(self):
        import tempfile
        import torch
        import yaml
        from unittest.mock import patch
        from tests.eval.test_adapters import guards
        from tests.trudi.test_go2_depth_dagger import _fixture
        from scaldp.config import _merge, default_shared_path
        from scaldp.supervision.guided_kd import resolve_guided_config
        from scaldp.envs.terrain import CANONICAL_FAMILIES
        from scaldp.checkpoints.source import sha256
        from scaldp.checkpoints.depth import dagger_schemas
        from scaldp.inference.inputs import _groups
        from scaldp.inference.loading import make_dagger_student, load_dagger_actor

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture(root)
            path = ROOT / 'configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml'
            config = _merge(yaml.safe_load(default_shared_path(path).read_text()), yaml.safe_load(path.read_text()))
            config['guided_distillation']['lambda'] = .01
            config['guided_distillation']['teacher']['manifest'] = 'configs/fake.json'
            resolve_guided_config(config, None, root)
            teacher = config['guided_distillation']['teacher']
            provenance = {'manifest': teacher['manifest'], 'manifest_sha256': sha256(root / teacher['manifest']),
                          'experts': [{'family': family, **teacher['experts'][family]} for family in CANONICAL_FAMILIES]}
            groups = {'actor': torch.zeros(2, 47), 'camera': torch.zeros(2, 1, 58, 87)}
            student = make_dagger_student(_groups(groups), 'cpu').eval()
            payload = {'format_version': 1, 'algorithm': 'routed_depth_dagger', 'student': student.state_dict(),
                       'optimizer': {}, 'rng': {}, 'storage': {'cursor': 0}, 'resolved_config': config,
                       'clocks': {'completed_cycles': 0, 'optimizer_steps': 0, 'transitions': 0},
                       'schemas': dagger_schemas(config, provenance)}
            with guards(), patch('torch.load', side_effect=AssertionError('expert read')), \
                    patch('scaldp.trainers.depth_dagger.DepthDaggerRunner.__init__', side_effect=AssertionError('trainer allocation')), \
                    patch('rsl_rl.storage.RolloutStorage.__init__', side_effect=AssertionError('storage allocation')):
                with self.assertRaisesRegex(ValueError, 'teacher-free mixed runs require terrain.families'):
                    load_dagger_actor(payload)

    def test_base_decoder_allocates_only_actor_and_normalizer(self):
        import torch
        from unittest.mock import patch
        from tests.eval.test_adapters import BaseConstructorTests, guards
        from scaldp.inference.loading import base_model
        trainer, payload = BaseConstructorTests().fixture()
        with guards(), patch('torch.optim.Adam', side_effect=AssertionError('optimizer allocation')):
            actor, normalizer, _, _ = base_model(payload, 'cpu')
        self.assertEqual(tuple(actor.state_dict()), tuple(trainer.actor.state_dict()))
        for key, value in actor.state_dict().items():
            self.assertTrue(torch.equal(value, trainer.actor.state_dict()[key]), key)
        for key, value in normalizer.state_dict().items():
            self.assertTrue(torch.equal(value, trainer.actor_normalizer.state_dict()[key]), key)
        self.assertFalse(normalizer.updates_enabled)
        self.assertTrue(all(not parameter.requires_grad for parameter in actor.parameters()))

    def test_base_restore_uses_the_shared_config_architecture(self):
        from scaldp.checkpoints.contracts import base_score_architecture, validate_base_restore
        from tests.eval.test_adapters import BaseConstructorTests
        trainer, payload = BaseConstructorTests().fixture()
        self.assertEqual(trainer._score_architecture(), base_score_architecture(trainer.config))
        validate_base_restore(payload, trainer.config, trainer.PROFILE_NAME)
        bad = copy.deepcopy(payload)
        bad['score_architecture']['actor_layers'] += 1
        with self.assertRaisesRegex(ValueError, 'score architecture mismatch:'):
            validate_base_restore(bad, trainer.config, trainer.PROFILE_NAME)
