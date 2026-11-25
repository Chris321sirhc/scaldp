"""Results figures from a published scope (F19 onward): reader, plan checks, render.

Fixture tests use a toy scope (`fixtures.write_results_scope`). The real-data tests
run only when SCALDP_RESULTS_DIR names a published scope folder, e.g. the hub's
planning/reports/final-results-data/full; their numbers are the plan checks quoted
in each PR.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx

HAVE_MPL = all(importlib.util.find_spec(n) for n in ("numpy", "matplotlib"))
REAL = os.environ.get("SCALDP_RESULTS_DIR")


def _render(root: Path, results: Path, ids: set[str]):
    from scaldp.reporting.thesis import render_all

    index, code = render_all.render(
        render_all.Inputs(
            campaigns=[], out=root, synthetic=True, results=results, only=frozenset(ids)
        )
    )
    return {item["register_id"]: item for item in index["figures"]}, code


@unittest.skipUnless(HAVE_MPL, "needs the analysis extra (numpy, matplotlib)")
class ReaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.scope = fx.write_results_scope(Path(self._tmp.name) / "scope")

    def test_a_changed_file_is_refused(self):
        from scaldp.reporting.thesis import published_figures as pf

        path = self.scope / "summaries.csv"
        path.write_text(path.read_text() + "\n")
        with self.assertRaises(pf.PublishedInputError):
            pf.PublishedResults(self.scope).rows("summaries.csv")

    def test_an_unlisted_file_is_refused(self):
        from scaldp.reporting.thesis import published_figures as pf

        (self.scope / "extra.csv").write_text("a\n1\n")
        with self.assertRaises(pf.PublishedInputError):
            pf.PublishedResults(self.scope).rows("extra.csv")

    def test_a_scope_with_a_failed_publisher_check_is_refused(self):
        from scaldp.reporting.thesis import published_figures as pf

        manifest = json.loads((self.scope / "manifest.json").read_text())
        manifest["checks"] = {"complete matrix": True, "raw rows complete": False}
        (self.scope / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(pf.PublishedInputError) as raised:
            pf.PublishedResults(self.scope)
        self.assertIn("raw rows complete", str(raised.exception))

    def test_normalized_auc_of_a_constant_curve_is_the_constant(self):
        from scaldp.reporting.thesis import published_figures as pf

        for constant in (0.0, 2.5, -7.0):
            self.assertAlmostEqual(
                pf.normalized_auc([0, 1, 4, 10], [constant] * 4), constant, 12
            )
        self.assertAlmostEqual(pf.normalized_auc([0, 2], [0.0, 4.0]), 2.0, 12)

    def test_provenance_names_every_file_read(self):
        from scaldp.reporting.thesis import published_figures as pf

        results = pf.PublishedResults(self.scope)
        results.rows("summaries.csv")
        names = [f["path"] for f in results.provenance()["files"]]
        self.assertEqual(names, ["manifest.json", "summaries.csv"])


@unittest.skipUnless(HAVE_MPL, "needs the analysis extra (numpy, matplotlib)")
class FixtureRenderTests(unittest.TestCase):
    IDS = {"F19", "F20", "F21", "F22", "F23", "T6", "F24", "F25"}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.scope = fx.write_results_scope(self.root / "scope")

    def test_every_published_id_renders_real_with_its_checks(self):
        figures, code = _render(self.root / "out", self.scope, self.IDS)
        self.assertEqual(code, 0)
        for register_id, item in figures.items():
            self.assertEqual(
                item["state"], "rendered", (register_id, item.get("reason"))
            )
            self.assertFalse(item["synthetic"])
            primary = "csv" if register_id.startswith("T") else "png"
            self.assertIn(f"by-id/{register_id}.{primary}", item["by_id"])
            checks = json.loads(
                (
                    self.root
                    / "out/generated"
                    / register_id
                    / f"{register_id}-checks.json"
                ).read_text()
            )
            self.assertTrue(checks["passed"], checks)
            self.assertEqual(item["inputs"]["scope_id"], "fixture")

    def test_p6_check_catches_a_row_that_breaks_the_equal_row_mean(self):
        path = self.scope / "row-metrics.csv"
        rows = list(csv.reader(path.open()))
        header = rows[0]
        target = next(
            i
            for i, r in enumerate(rows[1:], 1)
            if r[header.index("metric")] == "task_return_v1"
        )
        rows[target][header.index("mean")] = str(
            float(rows[target][header.index("mean")]) + 0.5
        )
        with path.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        fx.rewrite_results_manifest(self.scope)
        figures, _ = _render(self.root / "bad6", self.scope, {"F21"})
        self.assertEqual(figures["F21"]["real_state"], "error")
        self.assertIn("row mean", figures["F21"]["real_reason"])

    def test_f23_writes_its_second_figure_as_id_dash_2(self):
        figures, _ = _render(self.root / "f23", self.scope, {"F23"})
        self.assertIn("by-id/F23-2.png", figures["F23"]["by_id"])
        self.assertIn("by-id/F23.png", figures["F23"]["by_id"])

    def test_f25_writes_table_twin_and_layout_with_zero_sd_marked(self):
        figures, _ = _render(self.root / "f25", self.scope, {"F25"})
        self.assertIn("by-id/F25.png", figures["F25"]["by_id"])
        table = self.root / "f25/generated/F25/F25-table.csv"
        tex = self.root / "f25/generated/F25/F25-table.tex"
        self.assertTrue(table.is_file())
        self.assertTrue(tex.is_file())
        rows = list(csv.DictReader(table.open()))
        self.assertEqual(len(rows), 18)  # 2 students x 3 weights x 3 checkpoints
        # The fixture task reward is positive from the first logged checkpoint,
        # so onset is that checkpoint and the signed ratio is negative (the
        # matching term opposes a positive reward).
        self.assertEqual(rows[0]["checkpoint"], "onset")
        self.assertEqual(int(rows[0]["transitions"]), 3_750_000)
        self.assertTrue(all(float(r["ratio_term_over_task"]) < 0 for r in rows))
        # The fixture logs a seed-constant task reward, so the seed SD is zero
        # and the last column is an em dash with its reason, never zero.
        self.assertTrue(all(r["term_over_seed_sd_task"] == "" for r in rows))
        self.assertTrue(
            all("across-seed SD of the task reward is zero" in r["note"] for r in rows)
        )
        tex_text = tex.read_text()
        self.assertEqual(tex_text.count("---"), 18)
        self.assertIn("across-seed SD of the task reward is zero", tex_text)
        self.assertIn("onset", tex_text)
        self.assertNotIn("resizebox", tex_text)

    def test_f25_onset_is_an_em_dash_when_the_task_reward_never_turns_positive(self):
        import gzip

        path = self.scope / "diagnostic-histories.csv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        header = rows[0]
        for row in rows[1:]:
            if (
                row[header.index("raw_key")]
                == "trudi/teacher/task_reward_mean"
                and row[header.index("arm")] == "am"
                and row[header.index("student")] == "trudi"
            ):
                # Negate the task reward; drop the shaped rows, whose sum
                # identity would otherwise break (the check treats shaped as
                # optional and only compares where all three are logged).
                row[header.index("value")] = str(-abs(float(row[header.index("value")])))
        rows = [
            row
            for row in rows
            if not (
                row[header.index("raw_key")]
                == "trudi/teacher/shaped_reward_mean"
                and row[header.index("arm")] == "am"
                and row[header.index("student")] == "trudi"
            )
        ]
        with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        fx.rewrite_results_manifest(self.scope)
        figures, code = _render(self.root / "f25-neg", self.scope, {"F25"})
        self.assertEqual(figures["F25"]["state"], "rendered")
        self.assertEqual(code, 0)
        table = list(
            csv.DictReader((self.root / "f25-neg/generated/F25/F25-table.csv").open())
        )
        onset = [r for r in table if r["student"] == "trudi" and r["checkpoint"] == "onset"]
        self.assertEqual(len(onset), 3)  # one per weight
        self.assertTrue(all(r["transitions"] == "" for r in onset))
        self.assertTrue(all(r["mean_task"] == "" for r in onset))
        self.assertTrue(
            all("no logged checkpoint with a positive seed-mean" in r["note"] for r in onset)
        )
        ratios = [
            r
            for r in table
            if r["student"] == "trudi" and r["checkpoint"] in ("middle", "last")
        ]
        self.assertTrue(all(r["ratio_term_over_task"] == "" for r in ratios))
        self.assertTrue(
            all("not positive at this checkpoint" in r["note"] for r in ratios)
        )
        tex_text = (self.root / "f25-neg/generated/F25/F25-table.tex").read_text()
        self.assertIn("no logged checkpoint with a positive seed-mean", tex_text)

    def test_f25_check_catches_a_positive_matching_part(self):
        import gzip

        path = self.scope / "diagnostic-histories.csv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        header = rows[0]
        target = next(
            i
            for i, r in enumerate(rows[1:], 1)
            if r[header.index("raw_key")] == "trudi/teacher/matching_reward_mean"
            and r[header.index("arm")] == "am"
        )
        rows[target][header.index("value")] = "0.5"
        with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        fx.rewrite_results_manifest(self.scope)
        figures, _ = _render(self.root / "bad25", self.scope, {"F25"})
        self.assertEqual(figures["F25"]["real_state"], "error")
        self.assertIn("matching part", figures["F25"]["real_reason"])

    def test_f25_marks_a_seed_without_a_matching_history(self):
        import gzip

        path = self.scope / "diagnostic-histories.csv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        header = rows[0]
        kept = [
            r
            for r in rows
            if not (
                r[header.index("run_id")] == "trudi-am-0.1-s1"
                and r[header.index("raw_key")]
                == "trudi/teacher/matching_reward_mean"
            )
        ]
        with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(kept)
        fx.rewrite_results_manifest(self.scope)
        figures, code = _render(self.root / "f25-gap", self.scope, {"F25"})
        self.assertEqual(figures["F25"]["state"], "rendered")
        self.assertEqual(code, 0)
        checks = json.loads(
            (self.root / "f25-gap/generated/F25/F25-checks.json").read_text()
        )
        self.assertTrue(checks["passed"], checks["failures"])
        table = list(
            csv.DictReader(
                (self.root / "f25-gap/generated/F25/F25-table.csv").open()
            )
        )
        gaps = [
            r
            for r in table
            if r["student"] == "trudi"
            and r["lambda"] == "0.1"
            and "seed(s) 1" in r["note"]
        ]
        self.assertEqual(len(gaps), 3)  # first, middle, last

    def test_an_uncorrected_waves_row_stops_f19(self):
        path = self.scope / "row-metrics.csv"
        rows = list(csv.reader(path.open()))
        header = rows[0]
        target = next(
            i
            for i, r in enumerate(rows[1:], 1)
            if r[header.index("condition")] == "waves"
        )
        rows[target][header.index("spawn_regime")] = "managed-grid"
        with path.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        fx.rewrite_results_manifest(self.scope)
        figures, _ = _render(self.root / "bad8", self.scope, {"F19"})
        self.assertEqual(figures["F19"]["real_state"], "error")
        self.assertIn("correction", figures["F19"]["real_reason"])

    def test_t6_exports_as_a_table(self):
        figures, _ = _render(self.root / "t6", self.scope, {"T6"})
        self.assertEqual(
            sorted(figures["T6"]["by_id"]), ["by-id/T6.csv", "by-id/T6.tex"]
        )

    def test_without_results_the_id_says_what_it_needs(self):
        from scaldp.reporting.thesis import render_all

        index, _ = render_all.render(
            render_all.Inputs(
                campaigns=[],
                out=self.root / "none",
                synthetic=True,
                only=frozenset({"F19"}),
            )
        )
        item = index["figures"][0]
        self.assertEqual(item["state"], "placeholder")
        self.assertIn("--results", item["real_reason"])

    def test_p5_check_catches_a_cell_that_differs_from_final_rows(self):
        path = self.scope / "matrix-cells.csv"
        rows = list(csv.reader(path.open()))
        header = rows[0]
        rows[1][header.index("iqm")] = str(float(rows[1][header.index("iqm")]) + 1e-6)
        with path.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        fx.rewrite_results_manifest(self.scope)
        figures, code = _render(self.root / "bad", self.scope, {"F19"})
        # The synthetic pass covers the id with a placeholder; the error stays on record
        # and the exit code says so.
        self.assertEqual(figures["F19"]["real_state"], "error")
        self.assertIn("summaries", figures["F19"]["real_reason"])
        self.assertEqual(code, 2)


@unittest.skipUnless(HAVE_MPL, "needs the analysis extra (numpy, matplotlib)")
class EffectNumberTests(unittest.TestCase):
    """The F25 table arithmetic: signed means, the ratio gated on a positive
    task-reward mean, the onset rule, and the reasons a cell is missing."""

    def test_signed_means_and_ratio_gated_on_a_positive_task_reward(self):
        import math

        from scaldp.reporting.thesis import published_figures as pf

        numbers = pf.effect_numbers([-1.0, -2.0, 3.0], [-0.1, -0.3, 0.5])
        self.assertAlmostEqual(numbers["mean_task"], 0.0, 12)
        self.assertAlmostEqual(numbers["mean_matching_term"], 0.0333333333, 9)
        self.assertIsNone(numbers["ratio"])
        self.assertIn(
            "not positive at this checkpoint", numbers["reasons"]["ratio"]
        )

        numbers = pf.effect_numbers([1.0, 2.0, 3.0], [-0.1, -0.3, -0.5])
        self.assertAlmostEqual(numbers["mean_task"], 2.0, 12)
        self.assertAlmostEqual(numbers["mean_matching_term"], -0.3, 12)
        self.assertAlmostEqual(numbers["ratio"], -0.15, 12)
        self.assertAlmostEqual(numbers["sd_task"], 1.0, 12)
        self.assertAlmostEqual(numbers["term_over_sd"], -0.3, 12)
        self.assertEqual(numbers["reasons"], {})

    def test_a_zero_seed_sd_is_missing_with_its_reason(self):
        from scaldp.reporting.thesis import published_figures as pf

        numbers = pf.effect_numbers([1.0, 1.0, 1.0], [-0.2, -0.2, -0.2])
        self.assertIsNone(numbers["term_over_sd"])
        self.assertIn(
            "across-seed SD of the task reward is zero", numbers["reasons"]["term_over_sd"]
        )
        self.assertAlmostEqual(numbers["ratio"], -0.2, 12)

    def test_a_single_seed_and_an_empty_checkpoint_are_missing(self):
        from scaldp.reporting.thesis import published_figures as pf

        single = pf.effect_numbers([2.0], [-0.1])
        self.assertIsNone(single["term_over_sd"])
        self.assertIn("fewer than two seeds", single["reasons"]["term_over_sd"])
        empty = pf.effect_numbers([], [])
        self.assertIn("no logged history", empty["reasons"]["all"])

    def test_positive_onset_picks_the_first_positive_seed_mean(self):
        from scaldp.reporting.thesis import published_figures as pf

        grid = [10, 20, 30, 40]
        means = {10: -0.5, 20: -0.1, 30: 0.2, 40: 0.3}
        point, reason = pf.positive_onset(grid, means)
        self.assertEqual(point, 30)
        self.assertEqual(reason, "")
        never = {10: -0.5, 20: -0.1, 30: -0.2, 40: -0.3}
        point, reason = pf.positive_onset(grid, never)
        self.assertIsNone(point)
        self.assertIn("no logged checkpoint with a positive seed-mean", reason)
        point, reason = pf.positive_onset([], {})
        self.assertIsNone(point)
        self.assertIn("no logged checkpoint", reason)


@unittest.skipUnless(HAVE_MPL and REAL, "set SCALDP_RESULTS_DIR to a published scope")
class RealScopeChecks(unittest.TestCase):
    """The plan checks on the real published scope; quoted in the PRs."""

    @classmethod
    def setUpClass(cls):
        from scaldp.reporting.thesis import published_figures as pf

        cls.pf = pf
        cls.results = pf.PublishedResults(Path(REAL))

    def test_p5_check_f19_equals_final_rows_mixed_column_included(self):
        checks = self.pf.check_family_matrix(self.results)
        print(
            "\nP5/F19:",
            {k: checks[k] for k in ("compared", "worst_abs_diff", "passed")},
        )
        self.assertTrue(checks["passed"], checks["failures"])
        self.assertEqual(checks["compared"], 14 * 5)

    def test_p6_check_row_means_reproduce_family_values(self):
        checks = self.pf.check_difficulty_rows(self.results)
        print(
            "\nP6/F21:",
            {
                k: checks[k]
                for k in (
                    "runs_compared",
                    "cells_compared",
                    "worst_abs_diff_run",
                    "worst_abs_diff_cell",
                    "passed",
                )
            },
        )
        self.assertTrue(checks["passed"], checks["failures"])
        self.assertEqual(checks["cells_compared"], 14 * 5)

    def test_p7_check_am_reward_parts_sum_to_the_shaped_reward(self):
        checks = self.pf.check_am_decomposition(self.results)
        print(
            "\nP7/F22:",
            {k: checks[k] for k in ("compared", "runs", "worst_abs_diff", "passed")},
        )
        self.assertTrue(checks["passed"], checks["failures"])
        self.assertEqual(checks["runs"], 18)
        gaps = self.pf.kd_family_decomposition(self.results)["worst_relative_gap"]
        print("P7/F23 per-family KD decomposition gap (reported, not enforced):", gaps)

    def test_f25_check_teacher_term_recombines_its_parts(self):
        checks = self.pf.check_am_teacher_term(self.results)
        print(
            "\nP7/F25:",
            {
                k: checks[k]
                for k in (
                    "runs",
                    "updates",
                    "sum_compared",
                    "identity_verified",
                    "worst_abs_diff",
                    "passed",
                )
            },
        )
        self.assertTrue(checks["passed"], checks["failures"])
        # 18 AM runs x 573 logged updates, all with the runner's penalty parts.
        self.assertEqual(checks["identity_verified"], 18 * 573)
        self.assertLess(checks["worst_abs_diff"], 1e-6)

    def test_p8_check_auc_reproduces_the_published_values(self):
        checks = self.pf.check_auc(self.results)
        print(
            "\nP8/T6:",
            {k: checks[k] for k in ("runs_compared", "worst_abs_diff", "passed")},
        )
        self.assertTrue(checks["passed"], checks["failures"])

    def test_p8_compute_inputs_join_and_add_up(self):
        checks = self.pf.check_compute(self.results)
        print(
            "\nP8/F24:",
            {
                k: checks[k]
                for k in ("runs", "joined", "worst_abs_diff_seconds", "passed")
            },
        )
        self.assertTrue(checks["passed"], checks["failures"])

    def test_every_mixed_and_waves_row_carries_the_correction(self):
        checks = self.pf.check_corrections(self.results)
        print("\ncorrections:", {k: checks[k] for k in ("corrected_rows", "passed")})
        self.assertTrue(checks["passed"], checks["failures"])

    def test_p5_check_f20_bars_are_seed_iqm_of_their_seeds(self):
        checks = self.pf.check_failure_modes(self.results)
        print(
            "\nP5/F20:",
            {k: checks[k] for k in ("compared", "worst_abs_diff", "passed")},
        )
        self.assertTrue(checks["passed"], checks["failures"])


if __name__ == "__main__":
    unittest.main()
