"""M11 canonical-import rewrite checks."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class M11CanonicalImportTests(unittest.TestCase):
    def test_flat_facts_imports_remain_lazy_and_use_contract_owner(self) -> None:
        path = ROOT / "src/scaldp/inference/adapters/flat.py"
        tree = ast.parse(path.read_text())
        imports = [
            (node.module, alias.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if alias.name == "facts"
        ]
        self.assertEqual(
            imports,
            [
                ("scaldp.inference.contracts", "facts"),
                ("scaldp.inference.contracts", "facts"),
            ],
        )

    def test_native_facts_reexports_the_contract_object(self) -> None:
        from scaldp.eval.protocols.native import facts as native_facts
        from scaldp.inference.contracts import facts as contract_facts

        self.assertIs(native_facts, contract_facts)

    def test_partial_imports_keep_each_symbol_with_its_owner(self) -> None:
        expected = {
            "scripts/go2_teacher_demand.py": {
                "scaldp.training_eval.diagnostic_policy": {"_action_term_scale"},
                "scripts.tools.action_distribution": {
                    "Recorder",
                    "_ProbeActor",
                    "_ProbeTrainer",
                    "action_statistics",
                },
            },
            "src/scaldp/envs/mixed_recipe.py": {
                "scaldp.tasks": {"CANONICAL_FAMILIES", "ordered_families"},
                "scaldp.envs.terrain": {
                    "TerrainColumn",
                    "family_for_subterrain",
                    "build_column_map",
                },
            },
        }
        for relative_path, modules in expected.items():
            with self.subTest(path=relative_path):
                tree = ast.parse((ROOT / relative_path).read_text())
                actual: dict[str, set[str]] = {}
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        actual.setdefault(node.module or "", set()).update(
                            alias.name for alias in node.names
                        )
                for module, names in modules.items():
                    self.assertTrue(names <= actual.get(module, set()), (module, names))


if __name__ == "__main__":
    unittest.main()
