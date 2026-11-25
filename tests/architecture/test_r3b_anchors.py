"""R3b checkout anchors remain under the exact checkout root."""
import importlib
from pathlib import Path
import unittest
class R3bAnchors(unittest.TestCase):
    def test_launch_action_matching(self):
        self.assertEqual(importlib.import_module('scaldp.runs.launch_action_matching').REPO_ROOT, Path(__file__).resolve().parents[2])
    def test_launch_base(self):
        self.assertEqual(importlib.import_module('scaldp.runs.launch_base').REPO_ROOT, Path(__file__).resolve().parents[2])
    def test_launch_depth_dagger(self):
        self.assertEqual(importlib.import_module('scaldp.runs.launch_depth_dagger').ROOT, Path(__file__).resolve().parents[2])
    def test_launch_multihead(self):
        self.assertEqual(importlib.import_module('scaldp.runs.launch_multihead').REPO_ROOT, Path(__file__).resolve().parents[2])
    def test_logging_config(self):
        from scaldp.runs.logging import resolve_logging
        from unittest.mock import patch
        paths = []
        read = Path.read_text
        def capture(path, *args, **kwargs):
            paths.append(path.resolve())
            return read(path, *args, **kwargs)
        with patch.object(Path, "read_text", capture):
            resolve_logging({})
        self.assertIn(Path(__file__).resolve().parents[2]/"configs/trudi/shared.yaml", paths)
    def test_depth_adapters(self):
        self.assertEqual(importlib.import_module('scaldp.training_eval.depth_adapters').ROOT, Path(__file__).resolve().parents[2])
