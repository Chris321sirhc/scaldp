"""Exercise final import directions and exact retained interfaces without simulator imports."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.architecture.test_concern_boundaries import guard

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / 'configs/architecture/concerns.json').read_text())


class FinalRules(unittest.TestCase):
    def scan(self, module, source, contract=None, extra=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'src' / Path(*module.split('.')).with_suffix('.py')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
            manifest = dict(scan=['src/**/*.py'], exceptions=[],
                            target_contract=copy.deepcopy(contract or MANIFEST['target_contract']))
            manifest.update(extra or {})
            return guard.check(root, manifest)

    def test_every_concern_denial(self):
        reviewed = json.loads((Path(__file__).parent / 'fixtures/r9/contracts/reviewed-contract.json').read_text())
        for rule in reviewed['deny_rules']:
            for target in rule['deny']:
                with self.subTest(owner=rule['from'], target=target):
                    errors = self.scan(rule['from'] + '.fixture', f'import {target}\n')
                    self.assertIn('dependency', {e['rule'] for e in errors}, errors)

    def test_negative_fixtures(self):
        for path in sorted((Path(__file__).parent / 'fixtures/r9').glob('*.json')):
            case = json.loads(path.read_text())
            extra = {'compatibility': {'scaldp.compat': {'owner': 'new', 'obligations': ['alias']}}} if case['module'] == 'scaldp.compat' else None
            with self.subTest(fixture=path.name):
                self.assertIn(case['rule'], {e['rule'] for e in self.scan(case['module'], case['source'], extra=extra)})

    def test_exact_carve_outs(self):
        for row in MANIFEST['target_contract']['carve_outs']:
            for target in row['targets']:
                for scope in row['scopes']:
                    statement = f'from {target.rpartition(".")[0]} import {target.rpartition(".")[2]}\n'
                    if scope in row.get('type_only_scopes', []):
                        statement = 'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    ' + statement
                    parts = [] if scope == '<module>' else scope.split('.')
                    source = ''.join('    ' * i + f'def {name}():\n' for i, name in enumerate(parts))
                    source += '    ' * len(parts) + statement
                    with self.subTest(site=row['id'], target=target, scope=scope):
                        self.assertEqual(self.scan(row['source'], source), [])
                        # A sibling symbol and a different consumer never inherit approval.
                        bad = source.replace(statement.strip(), statement.strip().rsplit(' ', 1)[0] + ' unreviewed_symbol')
                        self.assertIn('dependency', {e['rule'] for e in self.scan(row['source'], bad)})
                        self.assertIn('dependency', {e['rule'] for e in self.scan(row['source'] + '.other', source)})

    def test_activation_is_consumed_once_and_validated(self):
        contract = copy.deepcopy(MANIFEST['target_contract'])
        source = 'import scaldp.trainers\n'
        errors = self.scan('scaldp.inference.fixture', source, contract)
        self.assertEqual(len(errors), 1, errors)
        contract['enabled'] = False
        self.assertEqual(self.scan('scaldp.inference.fixture', source, contract), [])
        self.assertEqual({e['rule'] for e in self.scan('scaldp.inference.fixture', source, contract, {'enforcement_package': 'R9'})}, {'disabled-final-rules'})
        contract['activation_package'] = 'R10'
        self.assertIn('invalid-activation-package', {e['rule'] for e in self.scan('scaldp.inference.fixture', source, contract)})

    def test_segment_boundary_does_not_match_sibling_names(self):
        contract = dict(enabled=True, activation_package='R9', rules=[{'from': 'pkg.owner', 'deny': ['pkg.bad']}])
        self.assertEqual(self.scan('pkg.owner_extra', 'import pkg.bad\n', contract), [])
        self.assertEqual(self.scan('pkg.owner', 'import pkg.bad_extra\n', contract), [])

    def test_dynamic_registry_rows(self):
        source = (ROOT / 'src/scaldp/runs/family_registry.py').read_text()
        # No waiver covers a changed row, even with the generic resolver unchanged.
        mutated = source.replace('scaldp.policies.diffusion.DiffusionActor', 'scaldp.reporting.forbidden.Factory')
        errors = self.scan('scaldp.runs.family_registry', mutated)
        self.assertTrue(any(e['rule'] == 'dependency' and e['detail'] == 'scaldp.reporting.forbidden.Factory' for e in errors), errors)
        source = (ROOT / 'src/scaldp/runs/launch.py').read_text()
        mutated = source
        for quote in ("'", '"'):
            mutated = source.replace(f"{quote}scaldp.runs.launch_base{quote}", f"{quote}scaldp.runs.unreviewed{quote}")
            if mutated != source:
                break
        self.assertNotEqual(mutated, source)
        errors = self.scan('scaldp.runs.launch', mutated)
        self.assertIn('unresolved-dynamic', {e['rule'] for e in errors})
        errors = self.scan('scaldp.runs.launch', source.replace('module = TRAINING_FAMILIES[family]', 'module = family'))
        self.assertIn('unresolved-dynamic', {e['rule'] for e in errors})

    def test_fileref_is_not_an_import(self):
        self.assertEqual(self.scan('scaldp.eval.spec', '_ref(obj["suite"], path.parent, verify_contents=True)\n'), [])

    def test_dynamic_and_type_only_edges_enter_cycles(self):
        for source, typed in [('import importlib\nimportlib.import_module("b")\n', False),
                              ('from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import b\n', True)]:
            with self.subTest(typed=typed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'a.py').write_text(source)
                (root / 'b.py').write_text('from a import value\n')
                findings = guard.inspect(root, dict(scan=['*.py'], exceptions=[], target_contract=MANIFEST['target_contract']))
                cycle = next(e for e in findings if e['rule'] == 'cycle')
                self.assertEqual(cycle['type_only_edges'], [['a', 'b']] if typed else [])

    def probe(self, code):
        env = dict(os.environ, PYTHONPATH=f'{ROOT / "src"}:{ROOT}:{ROOT / "unitree_rl_mjlab"}')
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, env=env,
                                capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_actor_only_imports_bypass_historical_convenience_loaders(self):
        self.probe('''
import sys
import scaldp.inference.loading
import scaldp.inference.adapters.flat
import scaldp.inference.adapters.depth
import scaldp.inference.adapters.native
import scaldp.inference.adapters.privileged
for name in sys.modules:
    assert not any(name == p or name.startswith(p + '.') for p in (
        'scaldp.checkpoints.action_matching', 'scaldp.trainers', 'scaldp.runs', 'scaldp.eval.runner')), name
''')
        # Static calls are also constrained: actor decode cannot name these helpers.
        for path in (ROOT / 'src/scaldp/inference').rglob('*.py'):
            for _, target, _ in guard.dependency_edges(ast.parse(path.read_text()), guard.module_name(path.relative_to(ROOT)), path.name == '__init__.py', MANIFEST):
                self.assertFalse(target and guard.within(target, 'scaldp.checkpoints.action_matching'), str(path))

    def test_pure_gates_import_no_wandb_session(self):
        self.probe('''
import os, sys
before_path = list(sys.path)
before_env = dict(os.environ)
import scaldp.config
import scaldp.config_guided
import scaldp.config_action_matching
import scaldp.config_logging
import scaldp.supervision.config
import scaldp.supervision.action_matching_config
import scaldp.supervision.guided_kd
assert sys.path == before_path
assert os.environ == before_env
assert not any(n == 'wandb' or n.startswith('wandb.') for n in sys.modules)
assert not any(n == p or n.startswith(p + '.') for n in sys.modules
               for p in ('scaldp.runs.session', 'scaldp.eval.runner', 'scaldp.trainers', 'src.tasks', 'mjlab'))
''')

    def test_saved_reader_import_stays_offline(self):
        self.probe('''
import sys
import scaldp.analysis.adapters.managed
assert not any(n == p or n.startswith(p + '.') for n in sys.modules
               for p in ('torch', 'scaldp.inference', 'scaldp.eval.runner', 'scaldp.runs', 'mjlab'))
''')

    def test_gait_summarize_imports_no_live_collector(self):
        self.probe('''
import argparse, sys, tempfile
from pathlib import Path
from scaldp.analysis import gait_probe
with tempfile.TemporaryDirectory() as d:
    try:
        gait_probe.summarize(argparse.Namespace(out=Path(d), box_from='missing', tags=['missing']))
    except (FileNotFoundError, ValueError):
        pass
assert not any(n == p or n.startswith(p + '.') for n in sys.modules for p in (
    'scaldp.eval.diagnostics', 'scripts.tools.action_distribution', 'scaldp.runs', 'scaldp.inference', 'mjlab', 'torch'))
''')
