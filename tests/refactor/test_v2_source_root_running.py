"""Code identity refuses a source root that is not the running scaldp package."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scaldp import resources
from scaldp.analysis import provenance, runner

ROOT = Path(__file__).resolve().parents[2]


class RunningSourceRootTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("SCALDP_SOURCE_ROOT", None)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # A tree that passes the marker check but holds a different package.
        self.other = Path(directory.name) / "other-checkout"
        (self.other / "src" / "scaldp").mkdir(parents=True)

    def test_environment_mismatch_refuses(self):
        os.environ["SCALDP_SOURCE_ROOT"] = str(self.other)
        # Path resolution alone stays permissive; only code identity refuses.
        self.assertEqual(resources.source_root(), self.other)
        for call in (
            lambda: resources.source_root(require_running=True),
            provenance.code_state,
            runner._generator_identity,
        ):
            with self.assertRaises(resources.SourceRootMismatchError) as caught:
                call()
            message = str(caught.exception)
            self.assertIn("SCALDP_SOURCE_ROOT", message)
            self.assertIn(str(self.other / "src" / "scaldp"), message)
            self.assertIn(str(ROOT / "src" / "scaldp"), message)

    def test_explicit_mismatch_refuses(self):
        # The explicit root wins over a matching environment root and still refuses.
        os.environ["SCALDP_SOURCE_ROOT"] = str(ROOT)
        with self.assertRaises(resources.SourceRootMismatchError) as caught:
            provenance.code_state(self.other)
        message = str(caught.exception)
        self.assertIn("explicit", message)
        self.assertIn(str(self.other / "src" / "scaldp"), message)
        self.assertIn(str(ROOT / "src" / "scaldp"), message)

    def test_matching_checkout_records_its_commit(self):
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            stdin=subprocess.DEVNULL,
        ).stdout.strip()
        for value in (None, str(ROOT)):
            with self.subTest(SCALDP_SOURCE_ROOT=value):
                if value is not None:
                    os.environ["SCALDP_SOURCE_ROOT"] = value
                self.assertEqual(resources.source_root(require_running=True), ROOT)
                state = provenance.code_state()
                self.assertTrue(state["git_presence"])
                self.assertEqual(state["git_commit"], head)
                self.assertTrue(runner._generator_identity()[1])


if __name__ == "__main__":
    unittest.main()
