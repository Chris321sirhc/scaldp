"""A6 teacher-reference reductions and exact 10-27 regression."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from scaldp.analysis.registry_results import CPE, NATIVE_RETURN
from scaldp.analysis.results.regression import assert_matches_csv, regression_paths
from scaldp.analysis.results.scope import apply_scope, load_scope
from scaldp.analysis.results.table import ScopedTable
from scaldp.analysis.results.teacher import MEAN_ROW, reference_means, reference_rows
from scaldp.analysis.results import synthetic
from scaldp.analysis.analyses.results_teacher_reference import run

ROOT = Path(__file__).resolve().parents[2]
SCOPES = ROOT / "configs/results/scopes"


def _table(frames=None, *, conditions=synthetic.CONDITIONS, rows=(0, 3)):
    frames = frames or synthetic.synthetic_frames()
    scope = replace(
        load_scope(SCOPES / "full.yaml"),
        conditions=conditions,
        rows=rows,
        required_corrections={},
    )
    scoped_frames = apply_scope(frames, scope)
    return ScopedTable(
        **scoped_frames,
        scope=scope,
        table_sha256="test-table",
        table_path="test-table.pkl",
        scope_path=str(SCOPES / "full.yaml"),
    )


class TeacherReferenceTests(unittest.TestCase):
    def test_emits_row_values_and_equal_row_means(self):
        st = _table(conditions=("stairs", "mixed", "waves"))
        lines = reference_rows(st, (NATIVE_RETURN, CPE))
        self.assertEqual(len(lines), 18)
        self.assertEqual(set(lines["scope_id"]), {"full"})
        means = reference_means(st, (NATIVE_RETURN, CPE))
        self.assertEqual(len(means), 6)
        for (_, metric), group in lines.groupby(["condition", "metric"]):
            cells = group.loc[group["terrain_row"] != MEAN_ROW].sort_values("terrain_row")
            mean = group.loc[group["terrain_row"] == MEAN_ROW, "value"].iloc[0]
            self.assertEqual(mean, sum(cells["value"].tolist()) / len(cells))

    def test_missing_declared_row_refuses_mean(self):
        frames = synthetic.synthetic_frames()
        teacher_id = "synthetic.teacher-reference"
        frames["evals"] = frames["evals"].loc[
            ~(
                frames["evals"]["run_id"].eq(teacher_id)
                & frames["evals"]["condition"].eq("mixed")
                & frames["evals"]["terrain_row"].eq(3)
                & frames["evals"]["metric"].eq(NATIVE_RETURN)
            )
        ].copy()
        with self.assertRaisesRegex(ValueError, "mixed/task_return_v1.*declared row 3"):
            reference_means(_table(frames))

    def test_analysis_emits_the_registered_table_artifact(self):
        st = _table(conditions=("stairs", "mixed", "waves"))
        ctx = SimpleNamespace(
            parameters={"metrics": [NATIVE_RETURN, CPE]},
            prepared={"__run_table__": st},
            req_hash="test-request",
            generator={},
            helper_hashes={},
            options={},
        )
        output = run(ctx)
        self.assertEqual(output.analysis, "results_teacher_reference")
        self.assertEqual(len(output.tables), 1)
        self.assertEqual(output.tables[0].artifact_id, "teacher-reference")
        self.assertEqual(len(output.tables[0].csv_rows), 18)

    @unittest.skipUnless(os.environ.get("SCALDP_RUN_TABLE"), "needs the full run-table/v2 input")
    @unittest.skipUnless(os.environ.get("SCALDP_RESULTS_BASELINE"), "needs the 10-27 baseline root")
    @unittest.skipUnless(regression_paths(), "needs regression environment")
    def test_full_scope_matches_teacher_reference_and_brief_cpe_means(self):
        import pandas as pd

        from scaldp.analysis.results.scope import apply_scope, load_scope

        run_table_path, baseline = regression_paths()
        scoped_frames = apply_scope(
            pd.read_pickle(run_table_path), load_scope(ROOT / "configs/results/scopes/full.yaml")
        )
        scope = load_scope(ROOT / "configs/results/scopes/full.yaml")
        st = ScopedTable(
            **scoped_frames,
            scope=scope,
            table_sha256="regression-table",
            table_path=str(run_table_path),
            scope_path=str(ROOT / "configs/results/scopes/full.yaml"),
        )
        actual = reference_rows(st, (NATIVE_RETURN, CPE))
        target = baseline / "2026-10-27-results-collection" / "teacher-reference.csv"
        match = assert_matches_csv(
            # trial_se (H-R12) postdates the 10-27 collection.
            actual.drop(columns=["trial_se"]),
            target,
            keys=("condition", "terrain_row", "metric"),
            ignore=("source",),
            where={"metric": NATIVE_RETURN},
        )
        self.assertEqual(match, {"rows": 25, "exact_match": True})

        reference_path = baseline / "2026-10-27-teacher-reference" / "reference-return.json"
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        cpe_means = reference_means(st, (CPE,)).set_index("condition")["value"]
        for condition in scope.conditions:
            cells = [
                cell for cell in reference["cells"]
                if cell["condition"] == condition
            ]
            cells.sort(key=lambda cell: cell["row"])
            self.assertEqual([cell["row"] for cell in cells], list(scope.rows))
            wanted = sum(
                cell["metrics"]["travel_v1"]["fields"]["command_progress_efficiency"]["mean"]
                for cell in cells
            ) / len(cells)
            self.assertEqual(cpe_means.loc[condition], wanted)


if __name__ == "__main__":
    unittest.main()
