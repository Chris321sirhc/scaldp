"""Keep the B0 review evidence separate from the active migration allowances."""
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]


class RefactorContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / 'configs/architecture/concerns.json').read_text())

    def test_historical_roster_keeps_its_original_digest_and_native_pin(self):
        historical = self.manifest['historical_reference']
        digest = hashlib.sha256(json.dumps(historical['reference_exception_keys'], separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(digest, 'ba5097db6c22aef3115441351848b2649916d6d0ffa630f92066d451c7c2aa6b')
        self.assertEqual(historical['reference']['nested'], '63905a61e8ea2346f4b39a590ac5b7bd3288f4a5')
        self.assertLessEqual({e['key'] for e in historical['exceptions']}, set(historical['reference_exception_keys']))
        original = json.loads(subprocess.check_output(['git', 'show', self.manifest['reference']['parent'] + ':configs/architecture/concerns.json'], cwd=ROOT, text=True))
        self.assertEqual(historical['exceptions'], original['exceptions'])
        self.assertEqual(historical['reference_exception_keys'], original['reference_exception_keys'])

    def test_active_baseline_uses_b0_gitlink_and_existing_callsites(self):
        reference = self.manifest['reference']
        gitlink = subprocess.check_output(['git', 'ls-tree', reference['parent'], 'unitree_rl_mjlab'], cwd=ROOT, text=True).split()[2]
        self.assertEqual(reference['nested'], gitlink)
        for exception in self.manifest['exceptions']:
            with self.subTest(key=exception['key']):
                self.assertTrue(exception['owner'].strip())
                self.assertRegex(exception['package'], r'^(R[3-9][abc]?|native|retained)$')
                self.assertEqual(exception['package'], exception['remove_by'])
                if not exception['path'].startswith('<'):
                    path = ROOT / exception['path']
                    if exception['path'].startswith('unitree_rl_mjlab/') and not path.is_file():
                        common = Path(subprocess.check_output(['git', 'rev-parse', '--git-common-dir'], cwd=ROOT, text=True).strip())
                        if not common.is_absolute():
                            common = (ROOT / common).resolve()
                        path = common.parent / exception['path']
                    self.assertTrue(path.is_file(), path)

    def test_final_rules_are_enabled_at_the_r9_gate(self):
        target = self.manifest['target_contract']
        self.assertTrue(target['enabled'])
        self.assertEqual(self.manifest['enforcement_package'], 'R9')
        self.assertEqual(len([e for e in self.manifest['exceptions'] if e['package'] == 'retained']), 36)
        self.assertEqual({c['id'] for c in target['carve_outs']}, {'V001', 'V007', 'V009', 'V021', 'V022', 'V026', 'V027', 'V028', 'V029', 'V032', 'V033', 'H-E185-reset', 'H-E185-source'})
        self.assertEqual(target['activation_package'], 'R9')
        reviewed = json.loads((ROOT / 'tests/architecture/fixtures/r9/contracts/reviewed-contract.json').read_text())
        self.assertEqual(target['allow_concerns'], reviewed['allow_concerns'])
        self.assertEqual(target['pure_imports'], reviewed['pure_imports'])
        self.assertEqual(target['rules'][:len(reviewed['deny_rules'])], reviewed['deny_rules'])
        self.assertEqual([{k: v for k, v in row.items() if k != 'reason'} for row in target['carve_outs']], reviewed['carve_outs'])
        self.assertIn('src/scaldp/**/*.py', target['scan'])
        self.assertIn('src/scaldp/**/*.py', self.manifest['scan'])
        self.assertTrue((ROOT / target['document']).is_file())

    def test_simulator_requirement_versions_come_from_the_image_lock(self):
        project = tomllib.loads((ROOT / 'pyproject.toml').read_text())
        versions = {p['name']: p['version'] for p in tomllib.loads((ROOT / 'containers/uv.lock').read_text())['package']}
        # Notebook tools live only in the optional host analysis environment.
        # Shared numerical/runtime packages still use the image's exact pins.
        analysis_only = {'pandas', 'plotly', 'ipykernel', 'nbformat'}
        host_versions = {p['name']: p['version'] for p in tomllib.loads((ROOT / 'uv.lock').read_text())['package']}
        requirements = [('base', r) for r in project['project']['dependencies']] + [(extra, r) for extra, rs in project['project']['optional-dependencies'].items() if extra != 'lerobot' for r in rs]
        for extra, requirement in requirements:
            name, version = requirement.split('==')
            name = name.lower().replace('_', '-')
            if name in analysis_only:
                self.assertEqual(extra, 'analysis', requirement)
                self.assertNotIn(name, versions)
                self.assertEqual(version, host_versions[name], requirement)
            else:
                self.assertEqual(version, versions[name], requirement)
        self.assertTrue(analysis_only <= {r.split('==')[0] for r in project['project']['optional-dependencies']['analysis']})
        self.assertEqual(project['tool']['uv']['build-backend']['module-name'], ['scaldp', 'trudi', 'eval'])
        self.assertEqual(project['project']['requires-python'], '==3.11.*')

    def test_lerobot_cannot_join_any_simulator_consumer_extra(self):
        project = tomllib.loads((ROOT / 'pyproject.toml').read_text())
        conflicts = {frozenset(c['extra'] for c in pair) for pair in project['tool']['uv']['conflicts']}
        for extra in project['project']['optional-dependencies']:
            if extra != 'lerobot':
                self.assertIn(frozenset(['lerobot', extra]), conflicts, extra)
