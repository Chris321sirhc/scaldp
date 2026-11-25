"""R3c exact native facade, external data anchors and package layout."""

import ast
import importlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class R3cLayout(unittest.TestCase):
    def test_native_preflight_roster_and_identity(self):
        old = importlib.import_module("eval.preflight")
        new = importlib.import_module("scaldp.eval.preflight")
        roster = [
            "resolve_declaration",
            "prepare_ppo",
            "check_ppo_live",
            "write_record",
        ]
        self.assertEqual(old.__all__, roster)
        self.assertEqual(Path(old.__file__).resolve(), ROOT / "src/eval/preflight.py")
        self.assertEqual(
            Path(new.__file__).resolve(), ROOT / "src/scaldp/eval/preflight.py"
        )
        for name in roster:
            self.assertIs(getattr(old, name), getattr(new, name))
        for n in ast.parse(Path(old.__file__).read_text()).body:
            self.assertIsInstance(n, (ast.Expr, ast.ImportFrom, ast.Assign))

    def test_all_resource_anchors(self):
        for name, attribute in [
            ("scaldp.eval.cli", "ROOT"),
            ("scaldp.eval.preflight", "REPO_ROOT"),
            ("scaldp.analysis.gait_probe", "REPO_ROOT"),
        ]:
            with self.subTest(module=name):
                self.assertEqual(
                    getattr(importlib.import_module(name), attribute), ROOT
                )
        from scaldp.eval.resolve import EVAL_DATA_ROOT

        self.assertEqual(EVAL_DATA_ROOT, ROOT / "eval")
        self.assertTrue((EVAL_DATA_ROOT / "configs/native-facts-v1.json").is_file())
        self.assertTrue(
            (EVAL_DATA_ROOT / "configs/suites/mixed-factory-facts-v1.json").is_file()
        )

    def test_no_general_old_eval_or_analysis_alias(self):
        self.assertFalse((ROOT / "src/__init__.py").exists())
        self.assertFalse((ROOT / "eval/__init__.py").exists())
        self.assertFalse((ROOT / "analysis/__init__.py").exists())
        self.assertEqual(
            sorted(p.name for p in (ROOT / "src/eval").glob("*.py")),
            ["__init__.py", "preflight.py"],
        )

    def test_each_inventoried_checkout_expression(self):
        paths = [
            "eval/cli.py",
            "eval/preflight.py",
            "cli/gait_probe.py",
            "analysis/gait_figures.py",
            "resources.py",
        ]
        for rel in paths:
            path = ROOT / "src/scaldp" / rel
            anchor = "Path(__file__).resolve().parents"
            matches = [
                n
                for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.Subscript) and ast.unparse(n.value) == anchor
            ]
            self.assertEqual(len(matches), 1, rel)
            expression = ast.Expression(body=matches[0])
            with self.subTest(path=rel):
                value = eval(
                    compile(expression, str(path), "eval"),
                    {"Path": Path, "__file__": str(path)},
                )
                self.assertEqual(value, ROOT)
        # Library consumers delegate roots; only the leaf owns a checkout anchor.
        for rel in (
            "analysis/provenance.py",
            "analysis/runner.py",
            "config_logging/resources.py",
        ):
            source = (ROOT / "src/scaldp" / rel).read_text()
            self.assertNotIn("Path(__file__).resolve().parents", source)
