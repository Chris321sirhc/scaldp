"""M6 focused refactor compatibility tests: stratified recipe and oracle label contracts.

Tests verify:
- Module object identity for whole-module delegates in both import orders and fresh processes.
- Attributed/patched names on old modules affect actual function globals (R7/W4).
- All symbols from symbol-inventory.json are present on both old and new modules.
- Historical dataclass/class pickle lookups and serializations are preserved.
- Importing recipe without labels does not acquire teachers or runners.
- Preservation of invalid-column and valid-row semantics on OracleTerrainLabels / OracleLabelBatch.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import scaldp.envs.oracle_labels as new_oracle
import scaldp.envs.stratified as new_stratified
import scaldp.supervision.oracle as old_oracle
import scaldp.training_eval.stratified as old_stratified
from scaldp.envs.terrain import TerrainColumn


class M6ModuleDelegateTests(unittest.TestCase):
    """Verify whole-module delegate identity and patching semantics."""

    def test_stratified_same_module_object(self) -> None:
        self.assertIs(old_stratified, new_stratified)
        self.assertIs(
            sys.modules["scaldp.training_eval.stratified"],
            sys.modules["scaldp.envs.stratified"],
        )

    def test_oracle_same_module_object(self) -> None:
        self.assertIs(old_oracle, new_oracle)
        self.assertIs(
            sys.modules["scaldp.supervision.oracle"],
            sys.modules["scaldp.envs.oracle_labels"],
        )

    def test_stratified_fresh_process_both_orders(self) -> None:
        code_order1 = (
            "import sys\n"
            "import scaldp.training_eval.stratified as old\n"
            "import scaldp.envs.stratified as new\n"
            "assert old is new\n"
            "assert sys.modules['scaldp.training_eval.stratified'] is sys.modules['scaldp.envs.stratified']\n"
        )
        res1 = subprocess.run(
            [sys.executable, "-B", "-c", code_order1], capture_output=True, text=True
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)

        code_order2 = (
            "import sys\n"
            "import scaldp.envs.stratified as new\n"
            "import scaldp.training_eval.stratified as old\n"
            "assert old is new\n"
            "assert sys.modules['scaldp.training_eval.stratified'] is sys.modules['scaldp.envs.stratified']\n"
        )
        res2 = subprocess.run(
            [sys.executable, "-B", "-c", code_order2], capture_output=True, text=True
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)

    def test_oracle_fresh_process_both_orders(self) -> None:
        code_order1 = (
            "import sys\n"
            "import scaldp.supervision.oracle as old\n"
            "import scaldp.envs.oracle_labels as new\n"
            "assert old is new\n"
            "assert sys.modules['scaldp.supervision.oracle'] is sys.modules['scaldp.envs.oracle_labels']\n"
        )
        res1 = subprocess.run(
            [sys.executable, "-B", "-c", code_order1], capture_output=True, text=True
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)

        code_order2 = (
            "import sys\n"
            "import scaldp.envs.oracle_labels as new\n"
            "import scaldp.supervision.oracle as old\n"
            "assert old is new\n"
            "assert sys.modules['scaldp.supervision.oracle'] is sys.modules['scaldp.envs.oracle_labels']\n"
        )
        res2 = subprocess.run(
            [sys.executable, "-B", "-c", code_order2], capture_output=True, text=True
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)

    def test_patch_on_old_module_reaches_function_globals(self) -> None:
        sentinel = (0.5, 0.9)
        with patch(
            "scaldp.training_eval.stratified.stratified_difficulty_band",
            return_value=sentinel,
        ):
            result = new_stratified.stratified_difficulty_band(0, (0.0, 1.0))
            self.assertEqual(result, sentinel)

        with patch("scaldp.supervision.oracle.route_switches", return_value=42):
            result = new_oracle.route_switches(torch.tensor([0]), torch.tensor([1]))
            self.assertEqual(result, 42)


class M6SymbolInventoryTests(unittest.TestCase):
    """Verify all inventory symbols exist and are identical across facades."""

    STRATIFIED_SYMBOLS = [
        "STRATIFIED_EVALUATION_PROFILE",
        "TRAIN_TERRAIN_ROWS",
        "DEFAULT_STRATIFIED_ROWS",
        "MIN_COMMANDED_PATH_M",
        "stratified_difficulty_band",
        "validate_stratified_rows",
        "_linear",
        "DIFFICULTY_PARAMETERS",
        "DIFFICULTY_INDEPENDENT",
        "_scalar_fields",
        "resolve_sub_terrain",
        "resolve_sub_terrains",
        "efficiency",
        "straightness",
        "TRAVEL_METRIC_DEFINITIONS",
        "__all__",
    ]

    ORACLE_SYMBOLS = [
        "OracleLabelBatch",
        "OracleTerrainLabels",
        "route_switches",
        "__all__",
    ]

    def test_stratified_symbols(self) -> None:
        for sym in self.STRATIFIED_SYMBOLS:
            self.assertTrue(
                hasattr(new_stratified, sym), f"Missing {sym} in new_stratified"
            )
            self.assertTrue(
                hasattr(old_stratified, sym), f"Missing {sym} in old_stratified"
            )
            self.assertIs(getattr(new_stratified, sym), getattr(old_stratified, sym))

    def test_oracle_symbols(self) -> None:
        for sym in self.ORACLE_SYMBOLS:
            self.assertTrue(hasattr(new_oracle, sym), f"Missing {sym} in new_oracle")
            self.assertTrue(hasattr(old_oracle, sym), f"Missing {sym} in old_oracle")
            self.assertIs(getattr(new_oracle, sym), getattr(old_oracle, sym))


class M6PickleCompatibilityTests(unittest.TestCase):
    """Verify historical pickle lookups and serializations are preserved."""

    def test_oracle_label_batch_module_stamp(self) -> None:
        self.assertEqual(
            new_oracle.OracleLabelBatch.__module__, "scaldp.supervision.oracle"
        )
        self.assertEqual(
            new_oracle.OracleTerrainLabels.__module__, "scaldp.supervision.oracle"
        )

    def test_pickle_roundtrip_oracle_label_batch(self) -> None:
        batch = new_oracle.OracleLabelBatch(
            labels=torch.tensor([0, 1]),
            columns=torch.tensor([0, 1]),
            rows=torch.tensor([0, 0]),
            column_in_range=torch.tensor([True, True]),
            row_in_range=torch.tensor([True, True]),
        )
        serialized = pickle.dumps(batch)
        self.assertIn(b"scaldp.supervision.oracle", serialized)

        deserialized = pickle.loads(serialized)
        self.assertIsInstance(deserialized, new_oracle.OracleLabelBatch)
        self.assertTrue(torch.equal(deserialized.labels, batch.labels))
        self.assertTrue(
            torch.equal(deserialized.column_in_range, batch.column_in_range)
        )

    def test_historical_unpickling_by_old_path(self) -> None:
        code = (
            "import pickle, torch\n"
            "from scaldp.supervision.oracle import OracleLabelBatch\n"
            "batch = OracleLabelBatch(\n"
            "    labels=torch.tensor([2]),\n"
            "    columns=torch.tensor([2]),\n"
            "    rows=torch.tensor([1]),\n"
            "    column_in_range=torch.tensor([True]),\n"
            "    row_in_range=torch.tensor([True]),\n"
            ")\n"
            "payload = pickle.dumps(batch)\n"
            "restored = pickle.loads(payload)\n"
            "assert isinstance(restored, OracleLabelBatch)\n"
            "assert restored.valid_fraction == 1.0\n"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, res.stderr)


class M6RecipeIsolationTests(unittest.TestCase):
    """Verify importing recipe does not acquire teachers or runners."""

    def test_import_recipe_no_runner_teacher(self) -> None:
        code = (
            "import sys\n"
            "import scaldp.envs.recipe\n"
            "modules = [m for m in sys.modules if 'runner' in m or 'teacher' in m or 'trainer' in m]\n"
            "modules = [m for m in modules if not m.startswith(('unittest', 'asyncio'))]\n"
            "if modules:\n"
            "    raise AssertionError(f'Found runner/teacher/trainer modules: {modules}')\n"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, res.stderr)


class M6OracleSemanticsTests(unittest.TestCase):
    """Verify invalid-column and valid-row semantics."""

    def setUp(self) -> None:
        self.column_map = (
            TerrainColumn(0, "flat", "rough"),
            TerrainColumn(1, "slope", "slopes"),
        )
        self.oracle = new_oracle.OracleTerrainLabels(
            self.column_map,
            families=("rough", "slopes"),
            num_rows=2,
            num_cols=2,
            size_x=8.0,
            size_y=8.0,
        )

    def test_valid_column_determines_validity(self) -> None:
        # Positions: env 0 inside grid (x=0, y=0), env 1 out of column (y=100.0), env 2 out of row (x=100.0)
        positions = torch.tensor(
            [
                [0.0, 0.0],  # in row, in col
                [0.0, 100.0],  # in row, out of col
                [100.0, 0.0],  # out of row, in col
            ]
        )
        batch = self.oracle.labels(positions)

        # env 0: column and row both in range -> valid
        self.assertTrue(batch.column_in_range[0])
        self.assertTrue(batch.row_in_range[0])
        self.assertTrue(batch.valid[0])

        # env 1: column out of range, row in range -> valid is FALSE (column gates validity)
        self.assertFalse(batch.column_in_range[1])
        self.assertTrue(batch.row_in_range[1])
        self.assertFalse(batch.valid[1])

        # env 2: column in range, row out of range -> valid is TRUE (row is diagnostic only)
        self.assertTrue(batch.column_in_range[2])
        self.assertFalse(batch.row_in_range[2])
        self.assertTrue(batch.valid[2])

        # Labels are clamped for out-of-range columns to allow safe actor head sampling
        self.assertEqual(
            batch.labels[1].item(), self.oracle.label_of("slopes")
        )  # clamped to last column (slopes)

    def test_route_switches_calculation(self) -> None:
        self.assertEqual(new_oracle.route_switches(None, torch.tensor([0, 1])), 0)
        prev = torch.tensor([0, 1, 0, 1])
        curr = torch.tensor([0, 0, 1, 1])
        self.assertEqual(new_oracle.route_switches(prev, curr), 2)
        with self.assertRaises(ValueError):
            new_oracle.route_switches(torch.tensor([0]), torch.tensor([0, 1]))


if __name__ == "__main__":
    unittest.main()
