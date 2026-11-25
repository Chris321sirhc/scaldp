"""Compatibility checks for the family registry implementation move."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class FamilyRegistryMoveTests(unittest.TestCase):
    def probe(self, code):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            (str(ROOT / "src"), str(ROOT), str(ROOT / "unitree_rl_mjlab"))
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_module_identity_and_old_patch_paths_in_both_import_orders(self):
        for first, second in (
            ("scaldp.registry", "scaldp.runs.family_registry"),
            ("scaldp.runs.family_registry", "scaldp.registry"),
        ):
            with self.subTest(first=first):
                self.probe(f"""
import importlib
from unittest.mock import patch
first = importlib.import_module({first!r})
second = importlib.import_module({second!r})
from scaldp import registry
from scaldp.runs import family_registry
assert first is second is registry is family_registry
assert registry.resolve_family.__globals__ is vars(family_registry)
with patch('scaldp.registry.FAMILIES', ()):
    assert family_registry.list_families() == ()
    try: family_registry.resolve_family('scan_ppo', 'Ant-Flat')
    except ValueError: pass
    else: raise AssertionError('old patch did not reach resolver globals')
descriptor = family_registry.resolve_family('trudi', 'Unitree-G1-Stairs')
with patch('scaldp.registry.get_base_profile', return_value=None) as profile:
    assert descriptor.as_dict()['base_profile'] is None
    profile.assert_called_once_with('canonical_reverse_base')
""")

    def test_file_location_delegate_exports_exact_objects(self):
        self.probe("""
import importlib.util
import sys
from scaldp.runs import family_registry
spec = importlib.util.spec_from_file_location('registry_file_probe', 'src/scaldp/registry.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert sys.modules.pop('registry_file_probe') is family_registry
for name in ('SymbolRef', 'FamilySpec', 'ObservationSpec', 'FamilyDescriptor',
             'FAMILIES', 'get_base_profile', 'resolve_family', 'main'):
    assert getattr(module, name) is getattr(family_registry, name)
""")

    def test_import_resolution_and_explicit_profiles_stay_lazy(self):
        self.probe("""
import sys
from scaldp.runs import family_registry as registry
assert not any(name.startswith('scaldp.trainers') for name in sys.modules)
row = registry.resolve_family('trudi', 'Unitree-G1-Stairs')
assert not any(name.startswith('scaldp.trainers') for name in sys.modules)
value = row.as_dict()
from scaldp.trainers.base.registry import get_base_profile
for name in ('canonical_reverse_base', 'forward_trajectory_kl_base', 'gaussian_reverse_base'):
    profile = registry.get_base_profile(name)
    assert profile is get_base_profile(name)
    assert callable(profile.trainer_factory)
assert value['base_profile']['trainer_factory'] == 'scaldp.trainers.base.registry._create_canonical_trainer'
assert not any(name.split('.')[0] in {'torch', 'mjlab', 'rsl_rl', 'yaml', 'src'} for name in sys.modules)
assert not any('scaldp.trainers.base.' + name in sys.modules for name in ('reverse', 'forward', 'gaussian'))
""")

    def test_historical_pickle_paths_round_trip(self):
        self.probe("""
import pickle
from scaldp import registry
from scaldp.runs import family_registry
row = registry.resolve_family('trudi', 'Unitree-G1-Stairs')
for value in (registry.SymbolRef('scaldp.tasks', 'TASK_SPECS'), registry.FAMILIES[0], row.observations, row):
    assert type(value).__module__ == 'scaldp.registry'
    encoded = pickle.dumps(value, protocol=4)
    assert b'scaldp.registry' in encoded
    assert b'scaldp.runs.family_registry' not in encoded
    restored = pickle.loads(encoded)
    assert type(restored) is type(value)
    assert restored == value
for name in ('get_base_profile', '_ref', '_families', 'list_families', '_launch_config', 'resolve_family', 'main'):
    function = getattr(family_registry, name)
    assert function.__module__ == 'scaldp.registry'
    assert pickle.loads(pickle.dumps(function)) is function
""")

    def test_main_delegate_preserves_json_help_and_refusals(self):
        self.probe("""
import contextlib
import io
import sys
from scaldp import registry
from scaldp.runs import family_registry
sys.argv[0] = 'registry.py'
def capture(main, args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try: code = main(args)
        except SystemExit as error: code = error.code
    return code, stdout.getvalue(), stderr.getvalue()
for args in (['--help'], ['list'], ['describe', '--family', 'trudi', '--task', 'Unitree-G1-Stairs'],
             ['--invalid'], ['unknown'], ['describe', '--family', 'depth_dagger', '--task', 'Ant-Flat']):
    assert capture(registry.main, args) == capture(family_registry.main, args)
""")


if __name__ == "__main__":
    unittest.main()
