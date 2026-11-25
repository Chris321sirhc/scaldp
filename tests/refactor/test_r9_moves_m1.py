"""Family vocabulary ownership preserves ordering and historical lookup identity."""

import pickle
import subprocess
import sys
import unittest
from unittest.mock import patch

from scaldp import tasks
from scaldp.envs import terrain


class FamilyVocabularyTests(unittest.TestCase):
    def test_split_module_exports_exact_objects(self):
        from scaldp.supervision import manifests

        for name in (
            "CANONICAL_FAMILIES",
            "FAMILY_ALIASES",
            "canonical_family",
            "ordered_families",
        ):
            self.assertIs(getattr(terrain, name), getattr(tasks, name), name)
            if hasattr(manifests, name):
                self.assertIs(getattr(manifests, name), getattr(tasks, name), name)
        self.assertEqual(tasks.canonical_family.__globals__["__name__"], "scaldp.tasks")
        self.assertEqual(tasks.ordered_families.__globals__["__name__"], "scaldp.tasks")

    def test_aliases_unknowns_duplicates_and_generator_order(self):
        self.assertEqual(
            tasks.CANONICAL_FAMILIES, ("stairs", "slopes", "rough", "waves")
        )
        self.assertEqual(
            tasks.FAMILY_ALIASES, {"random_rough": "rough", "roughonly": "rough"}
        )
        names = [
            "sand",
            "waves",
            "random_rough",
            "stairs",
            "roughonly",
            "gravel",
            "slopes",
            "sand",
            17,
        ]
        self.assertEqual(
            tasks.ordered_families(name for name in names),
            ("stairs", "slopes", "rough", "waves", "sand", "gravel", "17"),
        )
        self.assertEqual(tasks.ordered_families([]), ())
        self.assertEqual(tasks.canonical_family("other"), "other")

    def test_historical_lookup_pickles_remain_byte_identical(self):
        for name in ("canonical_family", "ordered_families"):
            function = getattr(tasks, name)
            self.assertEqual(function.__module__, "scaldp.envs.terrain")
            self.assertIs(pickle.loads(pickle.dumps(function)), function)
            # Protocol zero makes the historical module/name pair explicit.
            expected = f"cscaldp.envs.terrain\n{name}\np0\n.".encode()
            self.assertEqual(pickle.dumps(function, protocol=0), expected)

    def test_shared_alias_mapping_mutation_reaches_actual_function_globals(self):
        with patch.dict(terrain.FAMILY_ALIASES, {"gravel_alias": "gravel"}):
            self.assertEqual(tasks.canonical_family("gravel_alias"), "gravel")
            self.assertEqual(
                terrain.ordered_families(["gravel_alias", "stairs"]),
                ("stairs", "gravel"),
            )

    def test_fresh_import_orders_preserve_identity(self):
        for first, second in [
            ("scaldp.tasks", "scaldp.envs.terrain"),
            ("scaldp.envs.terrain", "scaldp.tasks"),
        ]:
            with self.subTest(first=first):
                code = f"""
import importlib, pickle
first = importlib.import_module({first!r})
second = importlib.import_module({second!r})
for name in ('CANONICAL_FAMILIES', 'FAMILY_ALIASES', 'canonical_family', 'ordered_families'):
    assert getattr(first, name) is getattr(second, name), name
for name in ('canonical_family', 'ordered_families'):
    function = getattr(first, name)
    assert pickle.loads(pickle.dumps(function)) is function
"""
                subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    check=True,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                )

    def test_tasks_import_stays_stdlib_only(self):
        code = """
import sys
import scaldp.tasks
assert 'torch' not in sys.modules
assert not any(name.startswith(('scaldp.envs', 'scaldp.supervision', 'scaldp.policies'))
               for name in sys.modules)
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
