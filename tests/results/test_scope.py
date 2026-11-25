"""F2 scope loader and run-table filter contracts."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import yaml

from scaldp.analysis.results import synthetic
from scaldp.analysis.results.schema import ScopeError
from scaldp.analysis.results.scope import apply_scope, load_scope

ROOT = Path(__file__).resolve().parents[2]
SCOPES = ROOT / "configs/results/scopes"


class ScopeTests(unittest.TestCase):
    def test_load_scope_hashes_exact_yaml_bytes(self):
        path = SCOPES / "full.yaml"
        scope = load_scope(path)
        self.assertEqual(scope.scope_id, "full")
        self.assertEqual(scope.sha256, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_unknown_scope_key_is_refused(self):
        data = synthetic.synthetic_scope_data()
        data["unexpected"] = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scope.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            with self.assertRaisesRegex(ScopeError, "unknown keys.*unexpected"):
                load_scope(path)

    def test_full_scope_keeps_analyzed_and_context_rows_and_sets_attrs(self):
        frames = synthetic.synthetic_frames()
        from dataclasses import replace

        scope = replace(load_scope(SCOPES / "full.yaml"), conditions=synthetic.CONDITIONS)
        result = apply_scope(frames, scope)
        runs = result["runs"]
        self.assertEqual(set(runs["cohort"]), {"final-42", "teacher-reference", "historical-pointer"})
        self.assertEqual(len(runs.loc[runs["cohort"] == "final-42"]), 30)
        self.assertEqual(set(result["evals"]["condition"]), {"stairs", "mixed", "waves"})
        for frame in result.values():
            self.assertEqual(frame.attrs["scope_id"], "full")
            self.assertEqual(frame.attrs["scope_sha256"], scope.sha256)
            self.assertEqual(frame.attrs["schema_version"], "run-table/v2")

    def test_empty_run_selection_is_refused(self):
        frames = synthetic.synthetic_frames()
        scope = load_scope(SCOPES / "full.yaml")
        from dataclasses import replace

        with self.assertRaisesRegex(ScopeError, "selects no runs"):
            apply_scope(frames, replace(scope, cohorts=("absent",), context_cohorts=()))

    def test_no_slopes_refuses_missing_mixed_noslopes_condition(self):
        frames = synthetic.synthetic_frames()
        scope = load_scope(SCOPES / "no-slopes.yaml")
        with self.assertRaisesRegex(ScopeError, "mixed-noslopes"):
            apply_scope(frames, scope)

    def test_no_slopes_fixture_excludes_slope_training_and_eval_rows(self):
        frames = synthetic.synthetic_frames()
        evals = frames["evals"].copy()
        evals.loc[evals["condition"] == "mixed", "condition"] = "mixed-noslopes"
        frames["evals"] = evals
        from dataclasses import replace

        scope = replace(load_scope(SCOPES / "no-slopes.yaml"), conditions=("stairs", "mixed-noslopes", "waves"))
        result = apply_scope(frames, scope)
        self.assertNotIn("slopes", set(result["evals"]["condition"]))
        self.assertNotIn("slopes", set(result["runs"]["train_terrain"]))
        self.assertEqual(scope.label_of("mixed-noslopes"), "mixed (no slopes)")

    @unittest.skipUnless(os.environ.get("SCALDP_RUN_TABLE"), "needs the real F1 run table")
    def test_full_scope_real_table_counts(self):
        import pandas as pd

        frames = pd.read_pickle(os.environ["SCALDP_RUN_TABLE"])
        result = apply_scope(frames, load_scope(SCOPES / "full.yaml"))
        final_runs = result["runs"].loc[result["runs"]["cohort"] == "final-42", ["run_id", "transitions"]]
        final_evals = result["evals"].merge(final_runs, on=["run_id", "transitions"])
        attempts = final_evals[["run_id", "condition", "terrain_row"]].drop_duplicates()
        self.assertEqual(len(attempts), 840)
        self.assertEqual(len(final_evals), 11760)
        kept_ids = set(result["runs"]["run_id"])
        self.assertTrue(set(result["histories"]["run_id"]).issubset(kept_ids))
