"""Negative fixtures prove the guard rejects each declared structural violation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('concern_guard', ROOT / 'scripts/check_concern_boundaries.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class ConcernBoundaryTests(unittest.TestCase):
    def test_repository(self):
        errors = guard.check(ROOT, json.loads((ROOT / 'configs/architecture/concerns.json').read_text()))
        self.assertEqual(errors, [])

    def test_violation_fixtures(self):
        for fixture in sorted((Path(__file__).parent / 'fixtures').glob('*.json')):
            with self.subTest(fixture=fixture.name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                case = json.loads(fixture.read_text())
                for name, source in case['files'].items():
                    p = root / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(source)
                manifest = dict(scan=['**/*.py'], exceptions=[], **case.get('manifest', {}))
                findings = guard.check(root, manifest)
                self.assertIn(case['rule'], {f['rule'] for f in findings}, findings)

    def test_patch_denial_covers_old_and_canonical_namespaces(self):
        for namespace in ('trudi', 'scaldp'):
            with self.subTest(namespace=namespace), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                (root/'consumer.py').write_text(
                    'from unittest.mock import patch\n'
                    f"with patch('{namespace}.policies.diffusion.DiffusionActor'):\n    pass\n")
                findings=guard.check(root,dict(scan=['**/*.py'],exceptions=[]))
                self.assertIn('patch',{item['rule'] for item in findings},findings)

    def test_nested_reverse_import_denial_covers_old_and_canonical_namespaces(self):
        for namespace in ('trudi', 'scaldp'):
            with self.subTest(namespace=namespace), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);native=root/'unitree_rl_mjlab';native.mkdir()
                (native/'consumer.py').write_text(
                    f'from {namespace}.policies.diffusion import DiffusionActor\n')
                findings=guard.check(root,dict(scan=['**/*.py'],exceptions=[]))
                self.assertIn('nested-reverse-import',{item['rule'] for item in findings},findings)

    def test_exact_exception_and_stale_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/'client.py'; p.write_text('actor._coefficients(0)\n')
            manifest=dict(scan=['*.py'],exceptions=[])
            finding=guard.inspect(root,manifest)[0]
            manifest['exceptions']=[dict(finding,package='P2',remove_by='P2',reason='fixture')]
            manifest['reference_exception_keys']=[finding['key']]
            self.assertEqual(guard.check(root,manifest),[])
            p.write_text('actor._coefficients(1)\n')
            self.assertEqual({f['rule'] for f in guard.check(root,manifest)}, {'foreign-private-call','stale-exception'})

    def test_relative_import_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'pkg').mkdir()
            (root/'pkg/a.py').write_text('from . import b\n')
            (root/'pkg/b.py').write_text('from .a import x\n')
            self.assertIn('cycle',{f['rule'] for f in guard.check(root,dict(scan=['**/*.py'],exceptions=[]))})

    def test_declared_and_abstract_hooks_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'base.py').write_text('from abc import abstractmethod\nclass Base:\n    __hooks__ = ("update",)\n    def update(self): return 1\n    @abstractmethod\n    def sample(self): pass\n')
            (root/'child.py').write_text('from base import Base\nclass Child(Base):\n    def update(self): return 2\n    def sample(self): return 0\n')
            self.assertEqual(guard.check(root,dict(scan=['*.py'],exceptions=[])),[])

    def test_duplicated_exception_callsite_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/'client.py'; p.write_text('actor._coefficients(0)\n')
            manifest=dict(scan=['*.py'],exceptions=[])
            finding=guard.inspect(root,manifest)[0]
            manifest['exceptions']=[dict(finding,package='P2',remove_by='P2',reason='fixture')]
            manifest['reference_exception_keys']=[finding['key']]
            p.write_text('actor._coefficients(0)\nactor._coefficients(0)\n')
            self.assertIn('changed-callsite',{f['rule'] for f in guard.check(root,manifest)})

    def test_new_exception_is_rejected_even_with_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'client.py').write_text('actor._coefficients(0)\n')
            manifest=dict(scan=['*.py'],exceptions=[])
            finding=guard.inspect(root,manifest)[0]
            manifest['exceptions']=[dict(finding,package='P2',remove_by='P2',reason='unapproved')]
            self.assertIn('unreviewed-exception',{f['rule'] for f in guard.check(root,manifest)})

    def test_declared_split_owner_keeps_cycle_identity_but_new_member_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'old.py').write_text('from client import run\n')
            (root/'client.py').write_text('from old import run\n')
            manifest=dict(scan=['*.py'], exceptions=[])
            baseline=[f['key'] for f in guard.inspect(root,manifest) if f['rule']=='cycle']
            (root/'old.py').write_text('from new import run\n')
            (root/'new.py').write_text('from split import run\n')
            (root/'split.py').write_text('from client import run\n')
            (root/'client.py').write_text('from new import run\n')
            manifest['compatibility']={'old':{'owner':'new','split_owners':['split'],'obligations':[]}}
            relocated=[f['key'] for f in guard.inspect(root,manifest) if f['rule']=='cycle']
            self.assertEqual(relocated,baseline)
            (root/'split.py').write_text('from extra import run\n')
            (root/'extra.py').write_text('from client import run\n')
            expanded=[f['key'] for f in guard.inspect(root,manifest) if f['rule']=='cycle']
            self.assertNotEqual(expanded,baseline)

    def test_reference_exception_roster_is_pinned(self):
        import hashlib
        keys = json.loads((ROOT / 'configs/architecture/concerns.json').read_text())['reference_exception_keys']
        # R2 re-baselines B0; the pre-B0 roster stays in historical_reference.
        # R4b root go re-keys two moved allowances and the proved smaller SCC.
        # R6 root re-keys the two gait record mutations moved to eval.diagnostics.gait.
        # R8 wave 4 root re-keys moved script-body exceptions and admits their R9 docstring debt.
        # R9 META revalidated this digest; root then dropped the stale action-matching cycle after L01.
        # R9 L02/L05 add the module contract headers; root drops the 58 stale docstring/exports keys.
        # Symbol carve-outs live in target_contract and do not add blanket exception keys.
        self.assertEqual(hashlib.sha256(json.dumps(keys, separators=(',', ':')).encode()).hexdigest(),
                         "7a5146fae3853a5bdd8f6d2d679e55906e8c666adbddc320c3d90e31fdada195")

    def test_cycle_relocation_keeps_exact_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'old.py').write_text('from new import value\n')
            (root/'new.py').write_text('from other import value\n')
            (root/'other.py').write_text('from new import value\n')
            manifest = dict(scan=['*.py'], exceptions=[], compatibility={'old': {'owner': 'new', 'obligations': []}})
            cycle = next(f for f in guard.inspect(root, manifest) if f['rule'] == 'cycle')
            import hashlib
            self.assertEqual(cycle['key'], 'cycle:' + hashlib.sha256(b'old -> other').hexdigest())
            self.assertEqual(cycle['detail'], 'new -> other')
            (root/'other.py').write_text('from extra import value\n')
            (root/'extra.py').write_text('from new import value\n')
            grown = next(f for f in guard.inspect(root, manifest) if f['rule'] == 'cycle')
            self.assertNotEqual(grown['key'], cycle['key'])

    def test_split_owner_set_and_reasons_are_pinned(self):
        import hashlib
        manifest = json.loads((ROOT / 'configs/architecture/concerns.json').read_text())
        records = {**manifest['compatibility'], **manifest.get('migrations', {})}
        splits = {k: v['split_owners'] for k, v in records.items() if v.get('split_owners')}
        self.assertEqual(hashlib.sha256(json.dumps(splits, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                         "6d7233f4281999bc9ad95e5fc5d2f3ea0c474497d0f7830ec12af07b6ea91b2e")
        for alias, owners in splits.items():
            reasons = records[alias]['split_owner_reasons']
            self.assertEqual(set(reasons), set(owners))
            self.assertTrue(all(reason.strip() for reason in reasons.values()))
        # R4b root go retires the obsolete exact B0 reduction after SCC shrinkage.
        self.assertEqual(hashlib.sha256(json.dumps(manifest['cycle_reductions'], sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                         "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945")

    def test_forwarder_marker_required_on_new_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'old.py').write_text('from owner import value\n')
            (root/'owner.py').write_text('value = 1\n')
            manifest = dict(scan=['*.py'], exceptions=[], compatibility={'old': {
                'owner': 'owner', 'obligations': ['alias'], 'marker_required': True}})
            self.assertIn('forwarder-marker', {f['rule'] for f in guard.check(root, manifest)})
            (root/'old.py').write_text('"""Compatibility forwarder. Logic lives in owner. Kept because: fixture. Do not edit or patch this module."""\nfrom owner import value\n')
            self.assertEqual(guard.check(root, manifest), [])

    def test_policy_to_any_trainer_is_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'src/scaldp/policies').mkdir(parents=True)
            (root/'src/scaldp/policies/leaf.py').write_text('from scaldp.trainers.objectives.extra import value\n')
            manifest = dict(scan=['**/*.py'], exceptions=[], dependencies=[{'from': 'scaldp.policies', 'deny': ['scaldp.trainers']}])
            self.assertIn('dependency', {f['rule'] for f in guard.check(root, manifest)})

    def test_cli_delegate_allows_only_exact_main_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/'old.py'
            prefix = 'from owner import main\nimport sys\n'
            p.write_text(prefix + 'if __name__ == "__main__":\n    raise SystemExit(main(sys.argv))\n')
            (root/'owner.py').write_text('def main(argv): return 0\n')
            manifest = dict(scan=['*.py'], exceptions=[], compatibility={'old': {
                'owner': 'owner', 'obligations': ['alias', 'cli-delegate']}})
            self.assertEqual(guard.check(root, manifest), [])
            p.write_text(prefix + 'if __name__ == "__main__":\n    print("hidden implementation")\n')
            self.assertIn('alias-implementation', {f['rule'] for f in guard.check(root, manifest)})

    def test_exact_cycle_reduction_does_not_admit_another_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'a.py').write_text('from b import x\n')
            (root/'b.py').write_text('from a import x\n')
            manifest = dict(scan=['*.py'], exceptions=[], cycle_reductions=[{'reference_key': 'cycle:old', 'members': ['a', 'b']}])
            self.assertEqual(next(f for f in guard.inspect(root, manifest) if f['rule']=='cycle')['key'], 'cycle:old')
            (root/'b.py').write_text('from c import x\n')
            (root/'c.py').write_text('from a import x\n')
            self.assertNotEqual(next(f for f in guard.inspect(root, manifest) if f['rule']=='cycle')['key'], 'cycle:old')
