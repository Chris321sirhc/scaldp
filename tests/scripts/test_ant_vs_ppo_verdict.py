"""The preregistered verdict rule for the TruDi-vs-PPO Ant-Flat campaign.

The rule is fixed in docs/reports/2026-09-19-ant-vs-ppo/prereg.md (hub ADR 2026-09-19):
outperforms = higher IQM with non-overlapping 95% bootstrap CIs; matches = within
5% of PPO's IQM or above; otherwise falls short. These tests pin the
implementation before any campaign number exists, so a result can never choose
its own yardstick.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ant_vs_ppo_verdict.py"
_spec = importlib.util.spec_from_file_location("ant_vs_ppo_verdict", _SCRIPT)
verdict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verdict)


def _write_report(
    directory: Path, arm: str, seed: int, point: int, return_mean: float
) -> None:
    payload = {
        "arm": arm,
        "transitions": point * 13_107_200,
        "training_seed": seed,
        "return_mean": return_mean,
    }
    (directory / f"{arm}-s{seed}-p{point}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


class InterquartileMeanTests(unittest.TestCase):
    def test_five_values_average_the_middle_three(self):
        self.assertEqual(
            verdict.interquartile_mean(np.array([1.0, 2.0, 3.0, 4.0, 5.0])), 3.0
        )

    def test_order_independent(self):
        shuffled = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
        self.assertEqual(verdict.interquartile_mean(shuffled), 3.0)

    def test_outliers_are_trimmed_from_both_ends(self):
        values = np.array([-100.0, 10.0, 11.0, 12.0, 100.0])
        self.assertEqual(verdict.interquartile_mean(values), 11.0)


class VerdictRuleTests(unittest.TestCase):
    def test_outperforms_requires_higher_iqm_and_disjoint_cis(self):
        ppo = (80.0, 75.0, 85.0)
        trudi = (100.0, 95.0, 105.0)
        self.assertEqual(verdict.decide_verdict(ppo, trudi, 0.05), "outperforms")

    def test_higher_iqm_with_overlapping_cis_is_a_match_not_outperform(self):
        ppo = (80.0, 70.0, 90.0)
        trudi = (85.0, 78.0, 92.0)
        self.assertEqual(verdict.decide_verdict(ppo, trudi, 0.05), "matches")

    def test_within_five_percent_matches(self):
        ppo = (80.0, 79.0, 81.0)
        trudi = (79.0, 78.0, 80.0)
        self.assertEqual(verdict.decide_verdict(ppo, trudi, 0.05), "matches")

    def test_exactly_at_the_tolerance_boundary_matches(self):
        ppo = (100.0, 99.0, 101.0)
        trudi = (95.0, 94.0, 96.0)
        self.assertEqual(verdict.decide_verdict(ppo, trudi, 0.05), "matches")

    def test_below_tolerance_falls_short(self):
        ppo = (80.0, 79.0, 81.0)
        trudi = (70.0, 69.0, 71.0)
        self.assertEqual(verdict.decide_verdict(ppo, trudi, 0.05), "falls short")

    def test_above_ppo_with_overlapping_cis_matches_even_with_a_huge_gap(self):
        ppo = (80.0, 60.0, 130.0)
        trudi = (120.0, 100.0, 140.0)
        self.assertEqual(verdict.decide_verdict(ppo, trudi, 0.05), "matches")

    def test_rule_order_outperforms_wins_when_both_apply(self):
        # A disjoint-CI result is also "within 5% or above" whenever the IQM is
        # higher; the stronger label must win.
        ppo = (80.0, 79.9, 80.0)
        trudi = (100.0, 99.9, 100.0)
        self.assertEqual(verdict.decide_verdict(ppo, trudi, 0.05), "outperforms")


class BootstrapTests(unittest.TestCase):
    def test_degenerate_scores_give_a_degenerate_ci(self):
        low, high = verdict.bootstrap_iqm_ci(
            np.array([7.0, 7.0, 7.0, 7.0, 7.0]), 500, seed=0
        )
        self.assertEqual((low, high), (7.0, 7.0))

    def test_ci_brackets_the_iqm(self):
        values = np.array([60.0, 61.0, 62.0, 63.0, 64.0])
        low, high = verdict.bootstrap_iqm_ci(values, 2000, seed=0)
        iqm = verdict.interquartile_mean(values)
        self.assertLessEqual(low, iqm)
        self.assertLessEqual(iqm, high)


class GridGroupingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_groups_by_arm_point_seed(self):
        _write_report(self.dir, "ppo", 1000, 3, 40.0)
        _write_report(self.dir, "trudi", 1000, 3, 39.0)
        grouped = verdict.group_by_grid(
            verdict._collect_reports([self.dir]), 13_107_200, 10
        )
        self.assertEqual(grouped[("ppo", 3)], {1000: 40.0})
        self.assertEqual(grouped[("trudi", 3)], {1000: 39.0})

    def test_refuses_off_grid_transitions(self):
        _write_report(self.dir, "ppo", 1000, 3, 40.0)
        path = self.dir / "ppo-s1000-p3.json"
        payload = json.loads(path.read_text())
        payload["transitions"] = 13_107_201
        path.write_text(json.dumps(payload))
        with self.assertRaises(SystemExit):
            verdict.group_by_grid(verdict._collect_reports([self.dir]), 13_107_200, 10)

    def test_refuses_points_past_the_grid(self):
        _write_report(self.dir, "ppo", 1000, 11, 40.0)
        with self.assertRaises(SystemExit):
            verdict.group_by_grid(verdict._collect_reports([self.dir]), 13_107_200, 10)

    def test_refuses_a_report_missing_required_keys(self):
        _write_report(self.dir, "ppo", 1000, 1, 40.0)
        path = self.dir / "ppo-s1000-p1.json"
        payload = json.loads(path.read_text())
        del payload["training_seed"]
        path.write_text(json.dumps(payload))
        with self.assertRaises(SystemExit):
            verdict.group_by_grid(verdict._collect_reports([self.dir]), 13_107_200, 10)

    def test_refuses_duplicate_reports_for_one_cell(self):
        _write_report(self.dir, "ppo", 1000, 1, 40.0)
        duplicate = self.dir / "ppo-s1000-p1-again.json"
        duplicate.write_text(
            json.dumps(
                {
                    "arm": "ppo",
                    "transitions": 13_107_200,
                    "training_seed": 1000,
                    "return_mean": 41.0,
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(SystemExit):
            verdict.group_by_grid(verdict._collect_reports([self.dir]), 13_107_200, 10)


class EndToEndTests(unittest.TestCase):
    def _run(self, directory: Path, extra: list[str]) -> str:
        import io
        import contextlib

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            import sys

            argv, sys.argv = sys.argv, ["ant_vs_ppo_verdict.py", str(directory)] + extra
            try:
                verdict.main()
            finally:
                sys.argv = argv
        return buffer.getvalue()

    def test_complete_grid_prints_the_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for point in range(1, 11):
                for index, seed in enumerate((1000, 2000, 3000, 4000, 5000)):
                    _write_report(directory, "ppo", seed, point, 80.0 + index * 0.1)
                    _write_report(directory, "trudi", seed, point, 79.0 + index * 0.1)
            output = self._run(directory, [])
            self.assertIn("VERDICT: TruDi matches PPO", output)

    def test_incomplete_grid_refuses_the_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for point in range(1, 11):
                _write_report(directory, "ppo", 1000, point, 80.0)
                _write_report(directory, "trudi", 1000, point, 79.0)
            output = self._run(directory, [])
            self.assertIn("VERDICT: unavailable", output)


if __name__ == "__main__":
    unittest.main()
