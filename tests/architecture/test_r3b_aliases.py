"""Manifest-driven exact R3b forwarder identity and inertness."""
import ast
import importlib
import json
from pathlib import Path
import unittest
ROOT = Path(__file__).resolve().parents[2]
class R3bAliases(unittest.TestCase):
    def test_every_roster_has_exact_identity_and_forwarder_shape(self):
        manifest=json.loads((ROOT / 'configs/architecture/r3b-moves.json').read_text())
        for move in manifest['moves']:
            with self.subTest(module=move['old_module']):
                old=importlib.import_module(move['old_module'])
                new=importlib.import_module(move['new_module'])
                roster=list(move['roster'])
                self.assertEqual(old.__all__,roster)
                tree=ast.parse((ROOT/move['old_path']).read_text())
                for node in tree.body:
                    if isinstance(node,ast.Expr):
                        self.assertIsInstance(node.value,ast.Constant)
                        self.assertIsInstance(node.value.value,str)
                    elif isinstance(node,ast.ImportFrom):
                        self.assertEqual(node.module, move['new_module'])
                        self.assertEqual(node.level,0)
                        self.assertFalse(any(a.name=='*' or a.asname for a in node.names))
                    elif isinstance(node, ast.If):
                        entry = {'trudi.registry': 'main()', 'trudi.runs.lambda_sweep': '_main()', 'trudi.runs.naming': 'main(sys.argv)'}[move['old_module']]
                        expected = ast.parse(f'if __name__ == \"__main__\":\n    raise SystemExit({entry})').body[0]
                        self.assertEqual(ast.dump(node), ast.dump(expected))
                    else:
                        self.assertIsInstance(node,ast.Assign)
                        self.assertEqual([t.id for t in node.targets],['__all__'])
                        self.assertEqual(ast.literal_eval(node.value),roster)
                for name in move.get('absent_at_b0',{}):
                    self.assertFalse(hasattr(old,name),name)
                    self.assertFalse(hasattr(new,name),name)
                for name in roster:self.assertIs(getattr(old,name),getattr(new,name),name)

    def test_evaluation_package_import_resolves_old_window_leaf(self):
        namespace = {}
        exec("from trudi.evaluation import window", namespace)
        old_leaf = importlib.import_module("trudi.evaluation.window")
        canonical = importlib.import_module("scaldp.inference.window")
        self.assertIs(namespace["window"], old_leaf)
        for name in ("WindowEvalPredictor", "window_layout_from_stamp", "HISTORY_STAMP_KEYS"):
            self.assertIs(getattr(old_leaf, name), getattr(canonical, name), name)
