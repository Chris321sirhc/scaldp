"""Result analyses F1/T1, F6, F7/F8/T3, F2/T2 on synthetic verified-grid assets."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx  # noqa: F401  (puts src on sys.path)

FULL = all(importlib.util.find_spec(name) for name in ("numpy", "matplotlib", "yaml"))
GRID = (15_000_000, 75_000_000, 150_000_000)


def _cell(transitions, row, mean, valid=200):
    return {
        "transitions": transitions,
        "condition": "mixed",
        "protocol": "mixed_grid_v1",
        "observation_profile": "depth",
        "declared_rows": [0, 3],
        "declared_row_weights": [0.5, 0.5],
        "row": row,
        "condition_fingerprint": "f" * 64,
        "metrics": {
            "task_return_v1": {
                "unit": "native_reward",
                "mean": mean,
                "valid_count": valid,
                "requested_count": 200,
            }
        },
    }


def make_ctx(name, spec_runs, parameters=None):
    """spec_runs: [(student, arm, lam, seed, [value per GRID point], valid)]."""
    from scaldp.analysis import registry
    from scaldp.analysis.analyses.base import AnalysisContext
    from scaldp.analysis.metrics import AdapterResult
    from scaldp.analysis.request import Options
    from scaldp.analysis.selector import RunRecord, SourceRef

    letter = {"trudi": "T", "gaussian": "G"}
    runs, prepared = [], {}
    for student, arm, lam, seed, values, valid in spec_runs:
        group = (
            f"{letter[student]}-0"
            if arm == "zero"
            else f"{letter[student]}-{arm.upper()} {lam:g}"
        )
        run_id = f"{group} s{seed}".replace(" ", "_")
        source = SourceRef(
            "grid", "managed_grid", "managed-grid", None, "m", {}, Path(".")
        )
        run = RunRecord(
            run_id=run_id,
            run_dir=Path("."),
            label=f"{group} s{seed}",
            env_profile="go2_depth_velocity_v2",
            policy_profile="p",
            state="terminal",
            task_id="t",
            sources=[source],
            raw={
                "thesis_cell": {
                    "student": student,
                    "arm": arm,
                    "lambda": lam,
                    "seed": seed,
                    "group": group,
                    "label": f"{group} s{seed}",
                }
            },
        )
        result = AdapterResult(source_id="grid")
        cells = []
        for transitions, value in zip(GRID, values):
            v = valid if transitions == GRID[-1] else 200
            cells += [_cell(transitions, 0, value, v), _cell(transitions, 3, value, v)]
        result.typed_assets["managed_grid"] = {"cells": cells}
        runs.append(run)
        prepared[run_id] = {"grid": result}
    params = registry.validate_parameters(name, parameters or {})
    return AnalysisContext(
        spec=registry.get_spec(name),
        parameters=params,
        runs=runs,
        prepared=prepared,
        output_dir=Path("."),
        options=Options(),
        req_hash="h",
        generator={},
        helper_hashes={},
    )


def zero_and_kd(kd_lambdas=(0.005, 0.01, 0.02), shift=None, student="trudi"):
    shift = shift or {0.005: 1.0, 0.01: 3.0, 0.02: 2.0}
    spec = [(student, "zero", 0.0, s, [1.0, 2.0, 3.0 + s], 200) for s in range(3)]
    for lam in kd_lambdas:
        spec += [
            (student, "kd", lam, s, [1.0, 2.5, 3.0 + s + shift[lam]], 200)
            for s in range(3)
        ]
    return spec


@unittest.skipUnless(FULL, "needs the analysis extra")
class FinalReturnTests(unittest.TestCase):
    def run_rows(self, spec):
        from scaldp.analysis.analyses import thesis_results

        out = thesis_results.run_final_return_intervals(
            make_ctx("final_return_intervals", spec)
        )
        return out, {row["group"]: row for row in out.tables[0].csv_rows}

    def test_iqm_per_cell_and_d73_selection(self):
        _out, rows = self.run_rows(zero_and_kd())
        # seeds 3,4,5 -> seed-iqm/v1 weights 1/6,2/3,1/6 -> 4.0
        self.assertAlmostEqual(rows["T-0"]["iqm"], 4.0)
        self.assertAlmostEqual(rows["T-KD 0.01"]["iqm"], 7.0)
        self.assertEqual(json.loads(rows["T-KD 0.01"]["seed_values"]), [6.0, 7.0, 8.0])
        # best is 0.01; 0.005 (IQM 5) CI overlaps -> the smaller lambda wins under D7.3
        self.assertTrue(rows["T-KD 0.005"]["selected"])
        self.assertFalse(rows["T-KD 0.01"]["selected"])
        self.assertIn("smaller", rows["T-KD 0.005"]["selection"])

    def test_missing_lambda_is_pending_not_guessed(self):
        _out, rows = self.run_rows(zero_and_kd(kd_lambdas=(0.005, 0.01)))
        self.assertTrue(
            all(not row["selected"] for g, row in rows.items() if g != "T-0")
        )
        self.assertIn("selection pending", rows["T-KD 0.01"]["selection"])

    def test_short_episode_count_excludes_the_run_visibly(self):
        spec = zero_and_kd()
        spec[0] = ("trudi", "zero", 0.0, 0, [1.0, 2.0, 3.0], 150)
        out, rows = self.run_rows(spec)
        self.assertEqual((rows["T-0"]["n"], rows["T-0"]["n_excluded"]), (2, 1))
        exclusions = out.tables[0].payload["metadata"]["exclusions"]
        self.assertIn("300 of 400", exclusions[0]["reason"])  # summed over both rows

    def test_figures_rerun_byte_identical(self):
        out, _rows = self.run_rows(zero_and_kd())
        with tempfile.TemporaryDirectory() as tmp:
            hashes = []
            for attempt in range(2):
                for figure in out.figures:
                    path = Path(tmp) / f"{attempt}.{figure.ext}"
                    figure.render(path)
                    hashes.append(
                        (figure.ext, hashlib.sha256(path.read_bytes()).hexdigest())
                    )
            self.assertEqual(hashes[:2], hashes[2:])


@unittest.skipUnless(FULL, "needs the analysis extra")
class SweepAndContrastTests(unittest.TestCase):
    def test_sweep_marks_the_selected_lambda(self):
        from scaldp.analysis.analyses import thesis_results

        out = thesis_results.run_sweep_curves(make_ctx("sweep_curves", zero_and_kd()))
        selected = [row["lambda"] for row in out.tables[0].csv_rows if row["selected"]]
        self.assertEqual(selected, [0.005])
        self.assertEqual(sorted(f.ext for f in out.figures), ["png", "svg"])

    def test_difference_estimate_and_unpaired_ci(self):
        from scaldp.analysis.analyses.thesis_results import bootstrap_difference

        estimate, ci = bootstrap_difference(
            [(+1, [6.0, 7.0, 8.0]), (-1, [3.0, 4.0, 5.0])]
        )
        self.assertAlmostEqual(estimate, 3.0)
        self.assertLess(ci[0], 3.0)
        self.assertGreater(ci[1], 3.0)
        self.assertEqual(
            bootstrap_difference([(+1, [6.0, 7.0, 8.0]), (-1, [3.0, 4.0, 5.0])]),
            (estimate, ci),
        )
        self.assertIsNone(bootstrap_difference([(+1, [1.0]), (-1, [2.0, 3.0])])[1])

    def test_contrasts_need_their_cells(self):
        from scaldp.analysis.analyses import thesis_results

        spec = zero_and_kd() + zero_and_kd(student="gaussian")
        out = thesis_results.run_arm_contrasts(make_ctx("arm_contrasts", spec))
        rows = out.tables[0].csv_rows
        for row in rows:
            if row["figure"] == "F7":
                self.assertEqual(row["state"], "unavailable")
                self.assertIsNone(row["estimate"])
            elif row["figure"] == "F8a":
                self.assertAlmostEqual(row["estimate"], 0.0)
            elif row["figure"] == "T3":
                self.assertAlmostEqual(row["estimate"], 1.0)


@unittest.skipUnless(FULL, "needs the analysis extra")
class CrossingTests(unittest.TestCase):
    def test_first_crossing_and_censoring(self):
        from scaldp.analysis.analyses.thesis_results import crossing

        curve = [(15, 1.0), (75, 4.0), (150, 3.0)]
        self.assertEqual(crossing(curve, 3.5), (75, False))
        self.assertEqual(crossing(curve, 9.0), (150, True))

    def test_without_reference_curves_render_and_no_rows(self):
        from scaldp.analysis.analyses import thesis_results

        out = thesis_results.run_threshold_crossings(
            make_ctx("threshold_crossings", zero_and_kd())
        )
        self.assertEqual(out.tables[0].csv_rows, [])
        self.assertTrue(any("crossing overlay skipped" in w for w in out.warnings))
        self.assertEqual(sorted(f.ext for f in out.figures), ["png", "svg"])

    def test_reference_file_gives_three_fractions_per_run_and_never_drops(self):
        from scaldp.analysis.analyses import thesis_results

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": "thesis-reference-return/v1",
                        "reference_return": 8.0,
                        "unit": "native_reward",
                        "condition": "mixed",
                    }
                )
            )
            spec = zero_and_kd()
            ctx = make_ctx("threshold_crossings", spec, {"reference_file": str(path)})
            out = thesis_results.run_threshold_crossings(ctx)
        rows = out.tables[0].csv_rows
        self.assertEqual(len(rows), len(spec) * 3)
        t0s0 = [r for r in rows if r["label"] == "T-0 s0"]
        self.assertEqual(
            [(r["fraction"], r["censored"]) for r in t0s0],
            [(0.7, True), (0.8, True), (0.9, True)],
        )
        self.assertEqual(t0s0[0]["censored_at"], GRID[-1])
        kd = [r for r in rows if r["label"] == "T-KD 0.01 s2" and r["headline"]][0]
        self.assertEqual(
            (kd["crossing_transitions"], kd["censored"]), (GRID[-1], False)
        )

    def test_bad_reference_file_is_refused(self):
        from scaldp.analysis.analyses import thesis_results
        from scaldp.analysis.errors import RequestError

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": "thesis-reference-return/v1",
                        "reference_return": 8.0,
                        "unit": "m/s",
                        "condition": "mixed",
                    }
                )
            )
            with self.assertRaises(RequestError):
                thesis_results.load_reference(str(path))


if __name__ == "__main__":
    unittest.main()
