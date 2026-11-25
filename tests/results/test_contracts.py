"""F0 contracts: schema constants, strict declared-input parsers, the scoped
accessor helpers, the regression helper and the spec table (hub plan §3)."""

from __future__ import annotations

import ast
import pickle
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

from scaldp.analysis.errors import RequestError, UnavailableError
from scaldp.analysis.registry import REGISTRY, ArtifactSpec, AnalysisSpec
from scaldp.analysis.registry_results import RESULTS_MODULES, results_specs
from scaldp.analysis.results import schema, synthetic
from scaldp.analysis.results.naming import LEGACY_NAMES, published_name
from scaldp.analysis.results.regression import assert_matches_csv, assert_matches_json
from scaldp.analysis.results.table import (
    ScopedTable,
    corrected_evals,
    group_frame,
    load_run_table,
    scoped,
    table_inputs,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "scaldp" / "analysis"

# The plan's §3.4 examples, verbatim in format.
CONTRASTS_YAML = """
schema_version: results-contrasts/v1
interpretation: exploratory fixed-weight comparison; not selected-lambda or final hypothesis verdict
families:
  - id: H1 scoped
    label: loss − Base
    pairing: within_student
    students: [trudi, gaussian]
    a: {arm: kd, lambdas: null}
    b: {arm: zero, lambdas: null}
  - id: H1b scoped
    label: loss − reward
    pairing: within_student
    students: [trudi, gaussian]
    a: {arm: kd, lambdas: null}
    b: {arm: am, lambdas: null}
  - id: H2 scoped
    label: "loss: TruDi − Gaussian"
    pairing: across_students
    a: {student: trudi, arm: kd, lambdas: null}
    b: {student: gaussian, arm: kd, lambdas: null}
"""

HYPOTHESES_YAML = """
schema_version: results-hypotheses/v1
wording_source: planning/research/2026-10-12-problem-statement-review.md#A2
hypotheses:
  - id: H1
    wording: Knowledge distillation consolidates multiple expert policies into a single policy more effectively than training from the Base (λ = 0) control, measured by sample efficiency and final performance.
    test: loss − Base, per student. 3 contrasts per cell (loss λ 0.005 / 0.01 / 0.02 against the Base arm).
    family: H1 scoped
verdict_rule:
  interval: [ci95_low, ci95_high]
  classes:
    - {id: supported,    when: all_above_zero,  display: supported, legend: "Every contrast interval lies above zero."}
    - {id: against,      when: all_below_zero,  display: against,   legend: "Every contrast interval lies below zero."}
    - {id: inconclusive, when: none_clear_zero, display: mixed,     legend: "Every interval includes zero."}
    - {id: mixed,        when: otherwise,       display: mixed,     legend: "Intervals disagree."}
  not_answerable: {display: pending, legend: "The comparison needs a result that does not exist yet."}
  not_in_scope:   {display: not in scope, legend: "Every condition of this question lies outside the scope."}
questions:
  - {question: H1 scoped / gaussian, family: H1 scoped, student: gaussian, contrast: "loss − Base; fixed-weight sweep", metrics: [task_return_v1, travel_v1/command_progress_efficiency]}
  - {question: H1 combined classes, declared: true, conditions: stairs/slopes/rough, direction: student-specific split, effect_range: see scoped rows, interval_summary: no pooled student-class interval, verdict: inconclusive, contrast: "student-specific loss − Base", evidence: "planning/research/2026-10-12-problem-statement-review.md:H1 KD vs scratch"}
  - {question: H1 headline mixed, contrast: "TruDi: loss − Base; Gaussian: loss − Base", status: h1-headline-mixed}
agreement_classes:
  - {nr: up,   cpe: up,   label: both up,         class: supported}
  - {nr: down, cpe: down, label: both down,       class: against}
  - {nr: up,   cpe: down, label: "NR up, CPE down", class: mixed}
  - {nr: down, cpe: up,   label: "NR down, CPE up", class: mixed}
  - {nr: flat, cpe: flat, label: both flat,       class: flat}
  - {nr: flat, cpe: any,  label: NR flat,         class: flat}
  - {nr: any,  cpe: flat, label: CPE flat,        class: flat}
"""

STATUS_YAML = """
schema_version: results-status/v1
entries:
  - id: h1a-1
    question: H1a.1
    result: null
    dependency: H-E159 / supervisor cohort
    blocks: null
    status: not answerable / pending
    outstanding: 12 TruDi zero runs queued (KIT 8022292 / KISSKI 16897690); 48 KD/AM runs start after λ selection
    jobs: [{site: kit, job_id: "8022292"}, {site: kisski, job_id: "16897690"}]
    lambda_only: false
    as_of: 2026-10-28
    attributed_to: controller list 2026-10-28
    source: planning/reports/2026-10-28-results-brief/build.py:OUTSTANDING
answered:
  - {question: H1 sample efficiency, as_of: 2026-10-28, source: "lane sample-efficiency (a3b5541e)"}
"""


def _scope(**overrides):
    return schema.parse_scope(synthetic.synthetic_scope_data(**overrides), "0" * 64)


def _scoped_table(frames=None, **scope_overrides) -> ScopedTable:
    frames = synthetic.synthetic_frames() if frames is None else frames
    return ScopedTable(frames["runs"], frames["evals"], frames["histories"], _scope(**scope_overrides), "f" * 64)


class SchemaTests(unittest.TestCase):
    def test_v2_columns_extend_v1(self) -> None:
        from scaldp.analysis.run_table import EVAL_COLUMNS, RUN_COLUMNS

        self.assertEqual(schema.RUN_COLUMNS_V2[: len(RUN_COLUMNS)], RUN_COLUMNS)
        self.assertEqual(schema.RUN_COLUMNS_V2[len(RUN_COLUMNS):], schema.NON_NULL_RUN_COLUMNS)
        self.assertEqual(schema.EVAL_COLUMNS_V2, EVAL_COLUMNS + ("correction",))
        self.assertEqual(
            schema.GROUP_KEYS, ("cohort", "student", "arm", "lambda", "inputs_ablation", "spawn_regime")
        )

    def test_schema_module_loads_no_pandas(self) -> None:
        code = "import sys, scaldp.analysis.results.schema, scaldp.analysis.registry; print('pandas' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "False")

    def test_scope_parses_synthetic(self) -> None:
        scope = _scope()
        self.assertEqual(scope.spawn_regimes, ("default",))
        self.assertEqual(scope.required_corrections["mixed"], "waves_surface_lift_v1")
        self.assertEqual(scope.label_of("mixed"), "mixed")

    def test_scope_refusals(self) -> None:
        cases = {
            "null spawn regime": {"spawn_regimes": [None]},
            "headline outside": {"headline_condition": "slopes"},
            "correction outside": {"required_corrections": {"slopes": "waves_surface_lift_v1"}},
            "label outside": {"condition_labels": {"slopes": "x"}},
            "empty conditions": {"conditions": []},
            "string row": {"rows": ["0"]},
            "wrong schema": {"schema_version": "results-scope/v0"},
        }
        for name, override in cases.items():
            with self.subTest(name), self.assertRaises(schema.ScopeError):
                _scope(**override)
        data = synthetic.synthetic_scope_data()
        data["extra"] = 1
        with self.assertRaises(schema.ScopeError):
            schema.parse_scope(data, "0" * 64)
        del data["extra"], data["required_corrections"]
        with self.assertRaises(schema.ScopeError):
            schema.parse_scope(data, "0" * 64)

    def test_contrasts_example_parses(self) -> None:
        book = schema.parse_contrasts(yaml.safe_load(CONTRASTS_YAML))
        self.assertEqual([f.family_id for f in book.families], ["H1 scoped", "H1b scoped", "H2 scoped"])
        self.assertEqual(book.families[2].a.student, "trudi")
        self.assertEqual(book.families[0].students, ("trudi", "gaussian"))
        self.assertEqual(schema.comparison_label("trudi", "kd", 0.005, "trudi", "zero", 0.0),
                         "trudi/kd/0.005 minus trudi/zero/0")
        bad = yaml.safe_load(CONTRASTS_YAML)
        bad["families"][2]["pairing"] = "within_student"
        with self.assertRaises(schema.DeclaredInputError):
            schema.parse_contrasts(bad)

    def test_hypotheses_example_parses(self) -> None:
        book = schema.parse_hypotheses(yaml.safe_load(HYPOTHESES_YAML))
        self.assertEqual([c.class_id for c in book.classes], ["supported", "against", "inconclusive", "mixed"])
        self.assertEqual(book.classes[2].display, "mixed")
        combined = book.questions[1]
        self.assertTrue(combined.declared)
        self.assertEqual(combined.fields["verdict"], "inconclusive")
        self.assertEqual(book.questions[2].status, "h1-headline-mixed")
        self.assertEqual(book.agreement("up", "up").agreement_class, "supported")
        self.assertEqual(book.agreement("flat", "up").label, "NR flat")
        self.assertEqual(book.agreement("down", "flat").label, "CPE flat")
        self.assertEqual(book.agreement("flat", "flat").label, "both flat")

    def test_hypotheses_refusals(self) -> None:
        data = yaml.safe_load(HYPOTHESES_YAML)
        data["verdict_rule"]["classes"][0]["when"] = "majority_above_zero"
        with self.assertRaises(schema.DeclaredInputError):
            schema.parse_hypotheses(data)
        data = yaml.safe_load(HYPOTHESES_YAML)
        data["questions"][1]["rule"] = "student_split"  # r2b A: no derived rule on a declared row
        with self.assertRaises(schema.DeclaredInputError):
            schema.parse_hypotheses(data)

    def test_status_example_parses(self) -> None:
        book = schema.parse_status(yaml.safe_load(STATUS_YAML))
        self.assertEqual(book.entries[0].jobs[0], {"site": "kit", "job_id": "8022292"})
        self.assertEqual(book.entries[0].as_of, "2026-10-28")
        data = yaml.safe_load(STATUS_YAML)
        data["entries"][0]["jobs"][0]["job_id"] = 8022292  # an unquoted id would lose leading zeros
        with self.assertRaises(schema.DeclaredInputError):
            schema.parse_status(data)

    def test_claim_predicates_closed_list(self) -> None:
        self.assertEqual(
            sorted(schema.CLAIM_PREDICATES),
            sorted(["all_conditions_argmax", "only_group_crosses", "count_crossing", "range_within",
                    "group_above_others", "rows_count"]),
        )


class TableHelperTests(unittest.TestCase):
    def test_group_frame_refuses_null_key(self) -> None:
        frames = synthetic.synthetic_frames()
        runs = frames["runs"]
        runs = runs.loc[runs["cohort"] == synthetic.COHORT].copy()
        runs.loc[0, "spawn_regime"] = None
        with self.assertRaisesRegex(ValueError, "spawn_regime.*trudi-zero-0-s0"):
            group_frame(runs)
        # Context cohorts carry no student and never enter a GROUP_KEYS grouping.
        with self.assertRaisesRegex(ValueError, "student"):
            group_frame(frames["runs"])

    def test_group_frame_keeps_blind_apart(self) -> None:
        runs = synthetic.synthetic_frames()["runs"]
        students = runs.loc[runs["cohort"] == synthetic.COHORT]
        groups = group_frame(students).size()
        self.assertEqual(len(groups), 2 * 5 + 1)  # 10 student × arm × λ groups + the blind group
        self.assertTrue((groups.loc[groups.index.get_level_values("inputs_ablation") == "none"] == 3).all())

    def test_corrected_evals_drops_only_uncorrected_required_cells(self) -> None:
        st = _scoped_table()
        kept = corrected_evals(st)
        dropped = st.evals.loc[~st.evals.index.isin(kept.index)]
        self.assertEqual(set(dropped["run_id"]), {synthetic.SYNTHETIC_UNCORRECTED_RUN})
        self.assertEqual(set(dropped["condition"]), {"mixed"})
        self.assertEqual(len(dropped), len(synthetic.ROWS) * len(synthetic.METRIC_UNITS))
        self.assertEqual(
            kept.attrs["uncorrected_dropped"],
            [{"run_id": synthetic.SYNTHETIC_UNCORRECTED_RUN, "transitions": 1000, "condition": "mixed",
              "terrain_row": row} for row in synthetic.ROWS],
        )
        # Stairs needs no correction, so its None cells stay.
        self.assertTrue(kept.loc[kept["condition"] == "stairs", "correction"].isna().all())
        no_rule = corrected_evals(_scoped_table(required_corrections={}))
        self.assertEqual(len(no_rule), len(st.evals))

    def test_scoped_requires_run_table(self) -> None:
        class Ctx:
            prepared = {}

        with self.assertRaises(UnavailableError):
            scoped(Ctx())
        st = _scoped_table()
        self.assertEqual(table_inputs(st)[0]["sha256"], "f" * 64)

    def test_load_run_table_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path, sha, _ = synthetic.write_synthetic(Path(tmp))
            frames = load_run_table(path, sha)
            self.assertEqual(len(frames["runs"]), 33)
            with self.assertRaisesRegex(RequestError, "does not match"):
                load_run_table(path, "0" * 64)
            v1 = synthetic.synthetic_frames()
            for frame in v1.values():
                frame.attrs["schema_version"] = "run-table/v1"
            path, sha, _ = synthetic.write_synthetic(Path(tmp) / "v1", frames=v1)
            with self.assertRaisesRegex(RequestError, "run-table/v2"):
                load_run_table(path, sha)
            nulls = synthetic.synthetic_frames()
            nulls["runs"].loc[3, "inputs_ablation"] = None
            path, sha, _ = synthetic.write_synthetic(Path(tmp) / "null", frames=nulls)
            with self.assertRaisesRegex(RequestError, "inputs_ablation"):
                load_run_table(path, sha)
            with open(Path(tmp) / "bad.pkl", "wb") as stream:
                pickle.dump([1, 2], stream)
            from scaldp.analysis.hashing import sha256_file

            with self.assertRaisesRegex(RequestError, "expected frames"):
                load_run_table(Path(tmp) / "bad.pkl", sha256_file(Path(tmp) / "bad.pkl")[0])


class SyntheticTests(unittest.TestCase):
    def test_shape(self) -> None:
        frames = synthetic.synthetic_frames()
        runs, evals = frames["runs"], frames["evals"]
        self.assertEqual(list(runs.columns), list(schema.RUN_COLUMNS_V2))
        self.assertEqual(list(evals.columns), list(schema.EVAL_COLUMNS_V2))
        self.assertEqual(set(runs["cohort"]), {"final-42", "teacher-reference", "historical-pointer"})
        self.assertEqual(int((runs["cohort"] == "final-42").sum()), 31)  # 30 + blind
        per_run = 2 * 3 * 2 * 2  # checkpoints × conditions × rows × metrics
        self.assertEqual(len(evals), 31 * per_run + 3 * 2 * 2)
        for column in schema.NON_NULL_RUN_COLUMNS:
            self.assertFalse(runs[column].isna().any(), column)
        self.assertEqual(
            evals.loc[evals["run_id"] == synthetic.run_id("gaussian", "am", 1.0, 2), "value"].iloc[0],
            synthetic.synthetic_value("gaussian", "am", 1.0, 2, "stairs", 0, 1000, "task_return_v1"),
        )


class RegressionHelperTests(unittest.TestCase):
    def test_exact_csv_match_and_ulp_failure(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: where-column ('student') is absent from expected; actual drops it.
            expected = Path(tmp) / "x.csv"
            expected.write_text("run_id,value,source\na,0.1,/hub/a\nb,0.30000000000000004,/hub/b\n")
            actual = pd.DataFrame({"scope_id": ["s", "s"], "student": ["t", "t"], "run_id": ["b", "a"],
                                   "value": [0.1 + 0.2, 0.1], "source": ["x", "y"]})
            result = assert_matches_csv(actual, expected, keys=["run_id"], ignore=["source"], where={"student": "t"})
            self.assertEqual(result, {"rows": 2, "exact_match": True})
            actual.loc[0, "value"] = 0.3
            with self.assertRaises(AssertionError):
                assert_matches_csv(actual, expected, keys=["run_id"], ignore=["source"], where={"student": "t"})
            with self.assertRaises(ValueError):
                assert_matches_csv(actual, expected, keys=["run_id"], ignore=["value"])

            # Case 2: where-column ('metric') is present in expected; expected is filtered and column is retained.
            expected_sliced = Path(tmp) / "sliced.csv"
            expected_sliced.write_text(
                "metric,run_id,value,source\n"
                "m1,a,0.1,/hub/a\n"
                "m1,b,0.30000000000000004,/hub/b\n"
                "m2,c,0.9,/hub/c\n"
            )
            actual_sliced = pd.DataFrame({
                "scope_id": ["s", "s", "s"],
                "student": ["t", "t", "t"],
                "metric": ["m1", "m1", "m2"],
                "run_id": ["b", "a", "c"],
                "value": [0.1 + 0.2, 0.1, 0.9],
                "source": ["x", "y", "z"],
            })
            result_sliced = assert_matches_csv(
                actual_sliced,
                expected_sliced,
                keys=["metric", "run_id"],
                ignore=["source"],
                where={"student": "t", "metric": "m1"},
            )
            self.assertEqual(result_sliced, {"rows": 2, "exact_match": True})
            actual_sliced.loc[0, "value"] = 0.3
            with self.assertRaises(AssertionError):
                assert_matches_csv(
                    actual_sliced,
                    expected_sliced,
                    keys=["metric", "run_id"],
                    ignore=["source"],
                    where={"student": "t", "metric": "m1"},
                )

    def test_json_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / "x.json"
            expected.write_text('{"a": 1, "source": "/hub"}')
            assert_matches_json({"a": 1, "source": "/other"}, expected, ignore=["source"])
            with self.assertRaises(AssertionError):
                assert_matches_json({"a": 2}, expected, ignore=["source"])


class SpecTableTests(unittest.TestCase):
    def test_spec_names_equal_dispatch_names(self) -> None:
        names = [spec.name for spec in results_specs(AnalysisSpec, ArtifactSpec)]
        self.assertEqual(names, list(RESULTS_MODULES))
        self.assertEqual(len(names), 11)
        tree = ast.parse((SRC / "analyses" / "__init__.py").read_text())
        loaded = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is None
            for alias in node.names
            if alias.name.startswith("results_")
        }
        self.assertEqual(loaded, set(names))

    def test_specs_are_run_table_only(self) -> None:
        for spec in results_specs(AnalysisSpec, ArtifactSpec):
            with self.subTest(spec.name):
                self.assertIs(REGISTRY[spec.name], REGISTRY[spec.name])
                self.assertEqual(REGISTRY[spec.name], spec)
                self.assertEqual(spec.required_capabilities, ("run_table",))
                self.assertEqual(spec.environment_profiles, ("go2_depth_velocity", "go2_depth_velocity_v2"))
                for value in spec.parameters.values():
                    self.assertNotIn("mixed", str(value))  # no terrain lists in parameters
                tables = {o.artifact_id for o in spec.outputs if o.media == "json"}
                for table in tables:
                    self.assertTrue(any(o.artifact_id == table and o.media == "json" and o.required
                                        for o in spec.outputs))
        others = [s for s in REGISTRY.values() if s.name not in RESULTS_MODULES]
        self.assertFalse(any("run_table" in s.required_capabilities for s in others))

    def test_declared_not_implemented(self) -> None:
        from importlib.util import find_spec

        from scaldp.analysis.analyses import runner_for

        for name in RESULTS_MODULES:
            if find_spec(f"scaldp.analysis.analyses.{name}") is None:
                with self.subTest(name), self.assertRaisesRegex(RequestError, "declared, not implemented"):
                    runner_for(name)

    def test_published_names(self) -> None:
        self.assertEqual(published_name("curves", "png", "trudi"), "curves-trudi.png")
        self.assertEqual(published_name("diagnostic-histories", "csv"), "diagnostic-histories.csv.gz")
        self.assertIn("2026-10-27-results-collection/trudi-curves.csv", LEGACY_NAMES["curves.csv"])
        with self.assertRaises(ValueError):
            published_name("x", "html")


class CorrectedEvalsOnlyTests(unittest.TestCase):
    """r2 finding 4: analyses read eval rows only through corrected_evals."""

    def test_no_direct_evals_attribute(self) -> None:
        files = [p for p in (SRC / "results").glob("*.py") if p.name != "table.py"]
        files += sorted((SRC / "analyses").glob("results_*.py"))
        offenders = []
        for path in files:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Attribute) and node.attr == "evals":
                    offenders.append(f"{path.name}:{node.lineno}")
        self.assertEqual(offenders, [], textwrap.dedent("""
            Read eval rows through results.table.corrected_evals(st), never st.evals.
        """))


if __name__ == "__main__":
    unittest.main()
