"""The gate must be arithmetic, not vibes."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repro import compare as compare_mod
from repro.compare import (
    GATE,
    ArmSeries,
    bootstrap_ci,
    collision_warning,
    iqm,
    overlaps,
    runner_section,
)


class IqmTests(unittest.TestCase):
    def test_iqm_drops_the_tails(self):
        # 1 and 100 are the outliers; the interquartile mean should ignore them.
        values = np.array([1.0, 10.0, 11.0, 12.0, 100.0])
        self.assertLess(iqm(values), float(values.mean()))
        self.assertGreater(iqm(values), 9.0)

    def test_iqm_of_a_constant_is_that_constant(self):
        self.assertAlmostEqual(iqm(np.full(5, 7.0)), 7.0)

    def test_bootstrap_ci_brackets_the_point_estimate(self):
        values = np.array([100.0, 105.0, 110.0, 95.0, 102.0])
        low, high = bootstrap_ci(values, samples=2000)
        self.assertLessEqual(low, iqm(values))
        self.assertGreaterEqual(high, iqm(values))

    def test_bootstrap_is_deterministic(self):
        values = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertEqual(bootstrap_ci(values, samples=500), bootstrap_ci(values, samples=500))


class OverlapTests(unittest.TestCase):
    def test_overlapping_intervals(self):
        self.assertTrue(overlaps((1.0, 3.0), (2.0, 4.0)))
        self.assertTrue(overlaps((1.0, 3.0), (3.0, 5.0)))  # touching counts

    def test_disjoint_intervals(self):
        self.assertFalse(overlaps((1.0, 2.0), (3.0, 4.0)))


class SeriesTests(unittest.TestCase):
    def test_common_steps_is_the_intersection(self):
        series = ArmSeries("ours", {0: {10: 1.0, 20: 2.0}, 1: {20: 3.0, 30: 4.0}})
        self.assertEqual(series.common_steps(), [20])

    def test_at_orders_values_by_seed(self):
        series = ArmSeries("ours", {1: {5: 9.0}, 0: {5: 8.0}})
        self.assertEqual(list(series.at(5)), [8.0, 9.0])

    def test_gate_threshold_is_five_percent(self):
        self.assertAlmostEqual(GATE, 0.05)


class CollisionTests(unittest.TestCase):
    """A run directory carries no budget, so two runs of one cell share it."""

    def test_one_run_per_seed_is_silent(self):
        series = ArmSeries("ours", {0: {10: 1.0}}, {0: {"abc"}})
        self.assertEqual(collision_warning([series]), [])

    def test_two_runs_in_one_seed_directory_are_named(self):
        series = ArmSeries("ours", {0: {10: 1.0}}, {0: {"abc", None}})
        warning = "\n".join(collision_warning([series]))
        self.assertIn("STOP", warning)
        self.assertIn("ours/seed0", warning)
        self.assertIn("abc", warning)

    def test_the_campaigns_null_ids_are_one_run_not_many(self):
        # All 880 records of campaign 6726574 carry wandb_run: null. That is one
        # value, so a clean campaign directory must not trip the check.
        series = ArmSeries("ours", {0: {10: 1.0}, 1: {10: 2.0}}, {0: {None}, 1: {None}})
        self.assertEqual(collision_warning([series]), [])


class RunnerSectionTests(unittest.TestCase):
    """P9's arm is read separately from the pre-registered two-arm gate."""

    def _arms(self, runner_value: float):
        seeds = (0, 1, 2, 3, 4)
        ours = ArmSeries("ours", {s: {100: 50.0 + s} for s in seeds})
        reference = ArmSeries("reference", {s: {100: 50.0 + s} for s in seeds})
        runner = ArmSeries("ours_runner", {s: {100: runner_value + s} for s in seeds})
        return ours, reference, runner

    def test_absent_runner_adds_nothing(self):
        ours, reference, _ = self._arms(50.0)
        self.assertEqual(runner_section(ours, reference, ArmSeries("ours_runner", {}), [100]), [])

    def test_all_three_agreeing_is_the_strongest_statement(self):
        ours, reference, runner = self._arms(50.0)
        text = "\n".join(runner_section(ours, reference, runner, [100]))
        self.assertIn("All three agree", text)

    def test_a_runner_that_misses_while_ours_passes_is_a_located_bug(self):
        ours, reference, runner = self._arms(10.0)
        text = "\n".join(runner_section(ours, reference, runner, [100]))
        self.assertIn("`trudi/runner.py` is not", text)
        self.assertIn("truncation mask", text)

    def test_no_shared_step_refuses_to_compare(self):
        ours, reference, runner = self._arms(50.0)
        runner = ArmSeries("ours_runner", {s: {999: 1.0} for s in range(5)})
        text = "\n".join(runner_section(ours, reference, runner, [100]))
        self.assertIn("shares no evaluation step", text)


class GateIsolationTests(unittest.TestCase):
    """Adding P9's arm must not move the number the gate is read from."""

    def _write(self, root, task, arm, seed, series, run_id):
        directory = root / "runs" / task / arm / f"seed{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        for step, value in series.items():
            (directory / f"eval_{step}.json").write_text(
                json.dumps(
                    {
                        "step": step,
                        "seed": seed,
                        "arm": arm,
                        "task": task,
                        "episode_return_ode_100": value,
                        "wandb_run": run_id,
                    }
                )
            )

    def test_a_third_arm_does_not_change_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = compare_mod.SUBDIR
            compare_mod.SUBDIR = root
            try:
                for seed in range(5):
                    self._write(root, "T", "ours", seed, {10: 100.0, 20: 100.0}, "a")
                    self._write(root, "T", "reference", seed, {10: 100.0, 20: 100.0}, "b")
                without = compare_mod.compare("T")
                # The runner evaluates on a grid of its own, including a LATER step.
                for seed in range(5):
                    self._write(root, "T", "ours_runner", seed, {20: 5.0, 30: 5.0}, "c")
                with_runner = compare_mod.compare("T")
            finally:
                compare_mod.SUBDIR = original

        self.assertIn("Gate: PASS", without)
        self.assertIn("Gate: PASS", with_runner)
        # Same gate sentence either side, so the third arm changed no verdict.
        gate = "At the final shared step the relative IQM gap is 0.0%"
        self.assertIn(gate, without)
        self.assertIn(gate, with_runner)
        self.assertNotIn("ours_runner", without)
        self.assertIn("ours_runner", with_runner)
        # Step 30 is the runner's alone and must not appear as a comparison row.
        self.assertNotIn("| 30 |", with_runner)


if __name__ == "__main__":
    unittest.main()
