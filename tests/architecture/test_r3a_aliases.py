"""Manifest-driven exact R3a forwarder identity and inertness."""
import ast
import importlib
import json
from pathlib import Path
import unittest
ROOT = Path(__file__).resolve().parents[2]
class R3aAliases(unittest.TestCase):
    def test_every_roster_has_exact_identity_and_forwarder_shape(self):
        manifest=json.loads((ROOT / 'configs/architecture/r3a-moves.json').read_text())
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
                        self.assertEqual(node.module,move['new_module'])
                        self.assertEqual(node.level,0)
                        self.assertFalse(any(a.name=='*' or a.asname for a in node.names))
                    else:
                        self.assertIsInstance(node,ast.Assign)
                        self.assertEqual([t.id for t in node.targets],['__all__'])
                        self.assertEqual(ast.literal_eval(node.value),roster)
                for name in roster:
                    self.assertIs(getattr(old, name), getattr(new, name), name)
