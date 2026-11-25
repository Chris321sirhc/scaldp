"""Extraction tests for scripts/brief/extract.py on toy campaign fixtures."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures as fx  # noqa: E402
from scripts.brief.extract import main as extract_main  # noqa: E402

CKPTS = [13_107_200, 144_179_200]


class ExtractionTests(unittest.TestCase):
    def build(self, temp: Path) -> Path:
        return fx.build_brief_data(temp)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = json.loads(Path(self.build(Path(self._tmp.name))).read_text())

    def test_arms_discovered_by_lambda(self):
        arms = self.data["training"]["arms"]
        self.assertEqual(set(arms), {"kd0.01", "control"})
        self.assertEqual(arms["kd0.01"]["lambda"], 0.01)
        self.assertEqual(len(arms["kd0.01"]["runs"]), 2)

    def test_curves_any_seed_count(self):
        ode = self.data["training"]["curves"]["ode"]["kd0.01"]
        self.assertEqual(ode["mean"], [31.0, 51.0])
        self.assertAlmostEqual(ode["sd"][0], 1.4142135623730951)
        self.assertEqual(ode["per_seed"]["144179200"], [50.0, 52.0])

    def test_ode_sde_gap(self):
        gap = self.data["training"]["ode_sde_gap"]["control"]["144179200"]
        self.assertEqual(gap["per_seed"], [5.0])
        self.assertEqual(gap["mean"], 5.0)

    def test_eta_series_and_clamp_stats(self):
        eta = self.data["training"]["eta"]["trudi/eta_bound/eta_max"]
        finals = [s["final"] for s in eta["arms"]["kd0.01"]["per_seed"]]
        self.assertEqual(finals, [1.0, 1.1])
        self.assertTrue(eta["arms"]["kd0.01"]["clamped_ever"])
        self.assertEqual(eta["bound"], 1.25)

    def test_peak_record_dropped(self):
        self.assertEqual(
            self.data["experts"]["dropped_records"], ["control-s0-ode-peak104857600"]
        )
        control = self.data["experts"]["cells"]["ode/alpha/all"]["arms"]["control"]
        self.assertEqual(control["defined"]["return"]["n"], 1)
        self.assertAlmostEqual(control["defined"]["return"]["mean"], 60.0)

    def test_expert_solving_rule_and_fractions(self):
        cell = self.data["experts"]["cells"]["ode/alpha/all"]
        self.assertTrue(cell["expert_solving"])
        self.assertAlmostEqual(
            cell["arms"]["kd0.01"]["fraction"]["return"]["mean"],
            (60.0 + 59.5 + 79.5) / 3 / 70.0,
        )
        cell_beta = self.data["experts"]["cells"]["ode/beta/0"]
        self.assertFalse(cell_beta["expert_solving"])
        self.assertNotIn("fraction", cell_beta["arms"]["kd0.01"])

    def test_spawn_exclusion(self):
        # alpha has one spawn-terminated episode (row 3) for the kd ODE record
        cell = self.data["experts"]["cells"]["ode/alpha/all"]["arms"]["kd0.01"]
        self.assertEqual(cell["spawn_terminated"], [1])
        self.assertGreater(cell["defined"]["return"]["mean"], 0)
        excl = cell["excl"]["return"]["mean"]
        self.assertNotEqual(excl, cell["defined"]["return"]["mean"])

    def test_row_group_pooled(self):
        keys = {g["key"] for g in self.data["experts"]["groups"]}
        self.assertIn("alpha/all", keys)
        self.assertNotIn("alpha/0", keys)
        # the pooled alpha cell merges rows 0 and 3: kd ODE spawn-excluded mean over 6 kept episodes
        pooled = self.data["experts"]["cells"]["ode/alpha/all"]["arms"]["kd0.01"]
        self.assertEqual(pooled["excl"]["return"]["n"], 1)

    def test_clips_explicit_list(self):
        self.assertEqual([c["label"] for c in self.data["clips"]], ["alpha · row 0"])
        self.assertTrue(self.data["clips"][0]["solved"])
        self.assertEqual(
            sorted(self.data["clips"][0]["clips"]), ["control", "expert", "kd"]
        )
        self.assertEqual(self.data["clips_skipped"], [])


if __name__ == "__main__":
    unittest.main()
