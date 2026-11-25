"""The export runner omits only named source-history checks and reports all others."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class SmokeRunnerTests(unittest.TestCase):
    def run_fixture(self, exclusion):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'scripts').mkdir()
            shutil.copy2(ROOT / 'scripts/smoke_full_export.py', root / 'scripts/smoke_full_export.py')
            (root / 'tests').mkdir()
            (root / 'tests/__init__.py').write_text('')
            (root / 'tests/test_sample.py').write_text(
                'import unittest\nclass Sample(unittest.TestCase):\n'
                '    def test_current(self): self.assertTrue(True)\n'
                '    def test_missing_history(self): self.fail("source-only fixture")\n')
            (root / 'PROVENANCE.json').write_text(json.dumps({'excluded_tests': exclusion}))
            result = subprocess.run([sys.executable, 'scripts/smoke_full_export.py', '-q', '--receipt', 'receipt.json'], cwd=root, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            receipt = json.loads((root / 'receipt.json').read_text()) if (root / 'receipt.json').exists() else None
            return result, receipt

    def test_named_source_check_is_skipped(self):
        result, receipt = self.run_fixture({'tests.test_sample.Sample.test_missing_history': 'source history omitted'})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((receipt['tests'], receipt['skipped'], receipt['failures']), (2, 1, 0))

    def test_other_failures_remain_failures(self):
        result, receipt = self.run_fixture({})
        self.assertEqual(result.returncode, 1)
        self.assertEqual(receipt['failures'], 1)

    def test_stale_exclusions_are_rejected(self):
        result, receipt = self.run_fixture({'tests.nonexistent': 'stale'})
        self.assertEqual(result.returncode, 2)
        self.assertIn('stale test exclusions', result.stderr)
