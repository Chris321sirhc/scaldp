"""R9 narrow owner imports preserve hash, family and enriched profile contracts."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class NarrowImportTests(unittest.TestCase):
    def probe(self, source):
        env = dict(os.environ)
        env["PYTHONPATH"] = ":".join((str(ROOT / "src"), str(ROOT), str(ROOT / "unitree_rl_mjlab")))
        result = subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT,
                                env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_registry_import_and_resolution_are_lazy(self):
        self.probe('''
import sys
from scaldp import registry
assert not any(name.startswith('scaldp.trainers') for name in sys.modules)
row = registry.resolve_family('trudi', 'Unitree-G1-Stairs')
assert not any(name.startswith('scaldp.trainers') for name in sys.modules)
value = row.as_dict()
from scaldp.trainers.base.registry import get_base_profile
for name in ('canonical_reverse_base', 'forward_trajectory_kl_base', 'gaussian_reverse_base'):
    profile = registry.get_base_profile(name)
    assert profile is get_base_profile(name)
    assert callable(profile.trainer_factory)
profile = get_base_profile('canonical_reverse_base')
assert value['base_profile'] == {
    'name': profile.name, 'format_version': profile.format_version,
    'trainer_factory': 'scaldp.trainers.base.registry._create_canonical_trainer',
}
assert 'scaldp.trainers.base.reverse' not in sys.modules
assert 'scaldp.trainers.base.forward' not in sys.modules
assert 'scaldp.trainers.base.gaussian' not in sys.modules
assert 'torch' not in sys.modules
try: registry.get_base_profile('missing')
except ValueError as error:
    assert str(error) == "unknown Base TruDi profile 'missing'"
else: raise AssertionError('unknown profile accepted')
''')

    def test_multihead_uses_geometry_without_teacher_manifests(self):
        self.probe('''
import sys
from scaldp.policies import multihead
from scaldp.envs import terrain
assert 'scaldp.supervision.manifests' not in sys.modules
assert multihead.CANONICAL_FAMILIES is terrain.CANONICAL_FAMILIES
assert multihead.ordered_families is terrain.ordered_families
from scaldp.supervision import manifests
assert manifests.CANONICAL_FAMILIES is multihead.CANONICAL_FAMILIES
assert manifests.ordered_families is multihead.ordered_families
assert multihead.ordered_families(['waves', 'roughonly', 'stairs', 'random_rough', 'slopes']) == ('stairs', 'slopes', 'rough', 'waves')
# Geometry preserves additional family names; model lookup still refuses missing heads.
assert multihead.ordered_families(['custom', 'waves']) == ('waves', 'custom')
student = multihead.MultiTeacherStudent(observation_dim=3, action_dim=2, encoded_dim=3, families=['waves', 'stairs'])
assert student.families == ('stairs', 'waves')
try: student.label_of('missing')
except ValueError: pass
else: raise AssertionError('unknown family accepted')
try: multihead.MultiTeacherStudent(families=[])
except ValueError as error: assert str(error) == 'a student needs at least one terrain family'
else: raise AssertionError('empty families accepted')
import torch
for labels in (torch.tensor([-1]), torch.tensor([2])):
    try: student._check_labels(labels, 1)
    except ValueError as error: assert 'terrain label outside' in str(error)
    else: raise AssertionError('invalid terrain label accepted')
''')

    def test_hash_exports_match_empty_multiblock_and_missing_files(self):
        from scaldp.checkpoints.source import sha256
        from scaldp.training_eval.policy_adapters import sha256 as previous
        self.assertIs(sha256, previous)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint'
            for content in (b'', bytes(range(256)) * 8193):
                path.write_bytes(content)
                expected = hashlib.sha256(content).hexdigest()
                self.assertEqual(sha256(path), expected)
                self.assertEqual(previous(path), expected)
            missing = Path(directory) / 'missing'
            errors = []
            for function in (previous, sha256):
                with self.assertRaises(FileNotFoundError) as raised:
                    function(missing)
                errors.append(raised.exception)
            self.assertEqual(type(errors[0]), type(errors[1]))
            self.assertEqual(errors[0].args, errors[1].args)
            self.assertEqual(errors[0].filename, errors[1].filename)

    def test_depth_load_resolves_hash_from_source(self):
        self.probe('''
import importlib.abc
import sys
from unittest.mock import patch
from scaldp.playback.adapters import depth

class NoTrainingEval(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('scaldp.training_eval'):
            raise AssertionError('depth hash imported training evaluation')

sys.meta_path.insert(0, NoTrainingEval())
policy = object()
with patch('scaldp.checkpoints.io.load_checkpoint', return_value={}) as load:
    with patch.object(depth, 'build_policy', return_value=(policy, 'loader')) as build:
        with patch('scaldp.checkpoints.source.sha256', return_value='digest') as digest:
            assert depth.load_policy('checkpoint.pt', 'task', 'ode', 'cpu') == (policy, 'loader', 'digest')
load.assert_called_once_with('checkpoint.pt', map_location='cpu')
build.assert_called_once_with({}, 'task', 'ode', 'cpu')
digest.assert_called_once_with('checkpoint.pt')
assert not any(name.startswith('scaldp.training_eval') for name in sys.modules)
''')


if __name__ == '__main__':
    unittest.main()
