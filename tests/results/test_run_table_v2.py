"""Run-table v2 identity columns and correction provenance (H-R2 F1).

Unit tests build small grids through the real readers. The regression block
needs the real table (`SCALDP_RUN_TABLE`) and the 10-27 collection
(`SCALDP_RESULTS_BASELINE`); see docs/reference/run-table.md for the build.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

try:
    import pandas as pd
except ImportError:  # pragma: no cover - the analysis extra is required
    pd = None

from scaldp.analysis.errors import RequestError
from scaldp.analysis.results.schema import (
    EVAL_COLUMNS_V2,
    NON_NULL_RUN_COLUMNS,
    RUN_COLUMNS_V2,
    RUN_TABLE_SCHEMA,
    NOT_RECORDED,
)
from scaldp.analysis.results.table import check_run_identity
from scaldp.analysis.run_table import build_table, run_row
from scaldp.analysis.selector import Selection, SourceRef
from scaldp.reporting.thesis.run_table_inputs import bind_eval_campaign, prepare_selection
from tests.eval.test_consumers_managed_grid import ROWS, GridFixture

CORRECTION = "waves_surface_lift_v1"


class EvalCampaignSkipTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.campaign = self.root / "campaign"
        jobs = []
        for name in ("one", "two", "pending"):
            jobs.append({"campaign_slug": "h1a", "run": name,
                         "run_dir": f"/workspace/h1a/{name}"})
            if name != "pending":
                (self.campaign / "harvest/h1a" / name / "eval-mixed-noslopes").mkdir(parents=True)
        # Repeated plan entries still identify one harvested grid.
        jobs.append(jobs[0])
        (self.campaign / "deployment-plan.json").write_text(
            json.dumps({"waves": [{"jobs": jobs}]}))

    def test_skip_records_each_harvested_grid_without_binding(self):
        run = GridFixture(self.root / "runs/one").run(run_id="one")
        selection = Selection([run])
        sources = list(run.sources)
        notes = bind_eval_campaign(selection, self.root, self.campaign, [],
                                   skip_slugs=["h1a", "h1a"])
        self.assertEqual(run.sources, sources)
        self.assertEqual(selection.runs, [run])
        self.assertEqual(notes, [
            {"run": name, "reason": "eval grid skipped: campaign h1a not ingested "
             "(declared --eval-campaign-skip-slug)"} for name in ("one", "two")
        ])

    def test_unknown_slug_raises_even_without_a_harvest(self):
        with self.assertRaisesRegex(ValueError, "unknown evaluation campaign skip slug: typo"):
            bind_eval_campaign(Selection([]), self.root, self.campaign, [],
                               skip_slugs=["typo"])

    def test_unskipped_missing_run_still_raises(self):
        with self.assertRaisesRegex(ValueError, "expected one existing run, found 0"):
            bind_eval_campaign(Selection([]), self.root, self.campaign, [])

    def test_prepare_selection_persists_skip_notes_in_excluded(self):
        output = self.root / "inputs.json"
        with patch("scaldp.reporting.thesis.run_table_inputs.expert_records", return_value=[]):
            selection, notes = prepare_selection(
                self.root, output, eval_campaigns=[self.campaign, self.campaign],
                eval_campaign_skip_slugs=["h1a"])
        self.assertEqual(selection.runs, [])
        excluded = json.loads(output.read_text())["excluded"]
        self.assertEqual(excluded, notes)
        self.assertEqual(sum(n["reason"].startswith("eval grid skipped:") for n in excluded), 2)


def metadata(**overrides):
    fields = {
        "cohort": "final-42",
        "train_terrain": "mixed",
        "inputs_ablation": "none",
        "spawn_regime": "default",
    }
    fields.update(overrides)
    return fields


@unittest.skipUnless(pd is not None, "install the analysis extra")
class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _run(self, **table):
        run = GridFixture(self.root).run()
        run.raw = {"run_table": table}
        return run

    def test_manifest_metadata_fills_the_four_identity_columns(self):
        row = run_row(self._run(**metadata(family="mixed")))
        self.assertEqual({key: row[key] for key in metadata()}, metadata())
        frame = pd.DataFrame([row], columns=list(RUN_COLUMNS_V2))
        check_run_identity(frame)

    def test_manifest_display_metadata_survives_the_build(self):
        fixture = GridFixture(self.root)
        for directory, verified in fixture.attempts.items():
            (directory / "summary.json").write_text(json.dumps(verified.summary))
        run = fixture.run()
        run.label = "recorded label"
        run.raw = {
            "run_table": metadata(),
            "thesis_cell": {"cell": "kd1"},
            "gpu": "NVIDIA H100",
        }
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt",
            side_effect=fixture.verifier,
        ):
            frames = build_table(Selection([run]))
        row = frames["runs"].iloc[0]
        self.assertEqual(row["label"], "recorded label")
        self.assertEqual(row["cell"], "kd1")
        self.assertEqual(row["gpu"], "NVIDIA H100")
        run.raw.pop("gpu")
        self.assertIsNone(run_row(run)["gpu"])

    def test_missing_metadata_stays_null_and_the_null_rule_refuses(self):
        row = run_row(self._run())
        for column in NON_NULL_RUN_COLUMNS:
            self.assertIsNone(row[column])
        frame = pd.DataFrame([row], columns=list(RUN_COLUMNS_V2))
        with self.assertRaises(RequestError):
            check_run_identity(frame)

    def test_v2_columns_extend_v1_and_correction_is_typed(self):
        fixture = GridFixture(self.root, conditions=("stairs", "waves"))
        for directory, verified in fixture.attempts.items():
            (directory / "summary.json").write_text(json.dumps(verified.summary))
        run = fixture.run()
        run.raw = {"run_table": metadata()}
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt",
            side_effect=fixture.verifier,
        ):
            frames = build_table(Selection([run]))
        self.assertEqual(frames["runs"].attrs["schema_version"], RUN_TABLE_SCHEMA)
        self.assertEqual(list(frames["runs"].columns), list(RUN_COLUMNS_V2))
        self.assertEqual(list(frames["evals"].columns), list(EVAL_COLUMNS_V2))
        from scaldp.analysis.adapters.managed_grid import cell_condition_fingerprint

        for row in frames["evals"].to_dict("records"):
            verified = fixture.attempts[Path(row["summary_path"]).parent]
            self.assertEqual(
                row["condition_fingerprint"],
                cell_condition_fingerprint(verified.identity),
            )
        # This fixture admits no re-score, so every correction is null.
        self.assertEqual(
            set(frames["evals"]["correction"].map(type)), {type(None)}
        )


@unittest.skipUnless(pd is not None, "install the analysis extra")
class CorrectionTests(unittest.TestCase):
    """`correction` follows §3.1: record id where exposed, label id otherwise."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = GridFixture(self.root, conditions=("stairs", "waves"))
        for directory, verified in self.base.attempts.items():
            (directory / "summary.json").write_text(json.dumps(verified.summary))
        self.run = self.base.run()
        self.run.raw = {"run_table": metadata()}

    def _rescore(self, *, name="rescore-waves_surface_lift_v1", rule=CORRECTION):
        rescore = GridFixture(
            self.root, conditions=("waves",), name=name, scale=3.0
        )
        rescore.record.update(
            kind="rescore",
            scope={"conditions": ["waves"], "rows": list(ROWS)},
            spawn_rule={"id": rule},
        )
        rescore.write()
        for directory, verified in rescore.attempts.items():
            (directory / "summary.json").write_text(json.dumps(verified.summary))
        return rescore

    def _build(self, verifier):
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt", side_effect=verifier
        ):
            return build_table(Selection([self.run]))

    def test_overlay_cells_carry_the_recorded_spawn_rule(self):
        rescore = self._rescore()

        def verifier(directory, artifact_map=None):
            return {**self.base.attempts, **rescore.attempts}[Path(directory)]

        frames = self._build(verifier)
        waves = frames["evals"].query("condition == 'waves'")
        self.assertEqual(set(waves["correction"]), {CORRECTION})
        stairs = frames["evals"].query("condition == 'stairs'")
        self.assertTrue(stairs["correction"].isna().all())

    def test_correction_only_cells_use_the_reader_label(self):
        rescore = self._rescore()

        def verifier(directory, artifact_map=None):
            if "/managed-grid/128/" in str(directory):
                raise ValueError("original runtime mismatch")
            return {**self.base.attempts, **rescore.attempts}[Path(directory)]

        frames = self._build(verifier)
        early = frames["evals"].query("transitions == 128")
        self.assertEqual(set(early["condition"]), {"waves"})
        self.assertEqual(set(early["correction"]), {CORRECTION})
        self.assertEqual(set(early["source"]), {rescore.grid.name})
        self.assertEqual(frames["runs"].iloc[0]["evaluation_status"], "partial")

    def test_label_and_spawn_rule_disagreement_is_refused(self):
        rescore = self._rescore(name="rescore-other-rule", rule="other_rule")

        def verifier(directory, artifact_map=None):
            return {**self.base.attempts, **rescore.attempts}[Path(directory)]

        frames = self._build(verifier)
        self.assertEqual(len(frames["evals"].query("transitions == 128")), 0)
        refusal = next(
            item
            for item in frames["evals"].attrs["refusals"]
            if item["transitions"] == 128
        )
        self.assertIn("disagrees with spawn_rule.id", refusal["reason"])

    def test_managed_attempt_carries_the_record_spawn_rule(self):
        from scaldp.analysis.metrics import AdapterResult
        from scaldp.analysis.run_table import _attempt_rows

        directory, verified = next(iter(self.base.attempts.items()))
        (directory / "summary.json").write_text(json.dumps(verified.summary))
        attempt = asdict(verified)
        # Real VerifiedAttempt layout: evaluation exposure is on resolved
        # provenance; training provenance stays under policy.
        attempt["resolved"]["provenance"] = {
            "terrain_exposure": {"spawn_rule": {"id": CORRECTION}}
        }
        result = AdapterResult(source_id="teacher")
        result.typed_assets["verified_attempt"] = attempt
        source = SourceRef(
            "teacher",
            "managed_attempt",
            str(directory),
            None,
            "managed-attempt",
            {},
            self.root,
            resolved_path=directory,
        )
        with patch(
            "scaldp.analysis.run_table.read_source", return_value=result
        ):
            rows = _attempt_rows(self.run, source)
        self.assertEqual({row["correction"] for row in rows}, {CORRECTION})
        from scaldp.analysis.adapters.managed_grid import cell_condition_fingerprint

        self.assertEqual(
            {row["condition_fingerprint"] for row in rows},
            {cell_condition_fingerprint(verified.identity)},
        )


@unittest.skipUnless(pd is not None, "install the analysis extra")
class MetadataWriterTests(unittest.TestCase):
    def test_campaign_records_write_all_four_fields(self):
        from scaldp.reporting.thesis.run_table_inputs import campaign_records
        from tests.thesis_figures import fixtures as fx

        with tempfile.TemporaryDirectory() as tmp:
            fx.write_run(
                Path(tmp) / "runs",
                fx.run_name(),
                identity={"cell": "kd1", "kd_lambda": 0.01},
            )
            records, _ = campaign_records(Path(tmp) / "runs", [])
            self.assertEqual(records[0]["run_table"]["cohort"], "final-42")
            self.assertEqual(records[0]["run_table"]["train_terrain"], "mixed")
            self.assertEqual(records[0]["run_table"]["inputs_ablation"], "none")
            self.assertEqual(records[0]["run_table"]["spawn_regime"], "default")


@unittest.skipUnless(
    pd is not None and os.environ.get("SCALDP_RUN_TABLE"), "needs the real table"
)
class RealTableRegressionTests(unittest.TestCase):
    """The §2 F1 regression target against the 10-27 collection."""

    @classmethod
    def setUpClass(cls):
        from scaldp.analysis.results.scope import apply_scope, load_scope

        root = Path(__file__).resolve().parents[2]
        cls.frames = apply_scope(
            pd.read_pickle(os.environ["SCALDP_RUN_TABLE"]),
            load_scope(root / "configs/results/scopes/full.yaml"),
        )
        cls.baseline = Path(
            os.environ.get(
                "SCALDP_RESULTS_BASELINE",
                "/HOME_PLACEHOLDER/projects/uni/thesis/planning/reports",
            )
        )
        collection = cls.baseline / "2026-10-27-results-collection"
        if collection.is_dir():
            cls.baseline = collection
        cls.runs = cls.frames["runs"]
        cls.evals = cls.frames["evals"]

    def test_v2_schema_and_verified_final_cohort(self):
        for frame in self.frames.values():
            self.assertEqual(frame.attrs["schema_version"], RUN_TABLE_SCHEMA)
        final = self.runs.loc[self.runs["cohort"] == "final-42"]
        self.assertEqual(len(final), 42)
        self.assertTrue(set(final["evaluation_status"]) <= {"verified", "partial"})
        # Status describes all declared sources, including conditions outside
        # this scope. An auxiliary refusal must not invalidate verified full
        # cells, and it must not conceal a refusal from any full-scope source.
        for run_id in final.loc[final.evaluation_status.eq("partial"), "run_id"]:
            refusals = [item for item in self.evals.attrs["refusals"]
                        if item["run_id"] == run_id]
            self.assertTrue(refusals, run_id)
            self.assertEqual({item["source"] for item in refusals},
                             {"eval-mixed-noslopes"})
        for column in NON_NULL_RUN_COLUMNS:
            self.assertFalse(final[column].isna().any(), column)
        for column in ("label", "cell"):
            self.assertTrue(
                final[column].map(lambda value: isinstance(value, str)).all(), column
            )
        self.assertTrue(
            final["gpu"].map(lambda value: value is None or isinstance(value, str)).all()
        )
        self.assertEqual(set(final["train_terrain"]), {"mixed"})
        self.assertEqual(set(final["inputs_ablation"]), {"none"})
        self.assertEqual(set(final["spawn_regime"]), {"default"})

    def test_final_checkpoint_counts_and_exact_seed_values(self):
        from scaldp.analysis.run_table import compare_seed_values

        final = self.runs.loc[self.runs["cohort"] == "final-42"]
        keys = ["run_id", "transitions"]
        ends = final[keys].rename(columns={"transitions": "final_transitions"})
        cells = self.evals.merge(ends, on="run_id")
        cells = cells.loc[cells["transitions"] == cells["final_transitions"]]
        attempts = cells.drop_duplicates(
            subset=["run_id", "transitions", "condition", "terrain_row"]
        )
        self.assertEqual(len(attempts), 840)
        self.assertEqual(len(cells), 11760)
        # audit/verdict.md §2: corrected mixed-condition checkpoint attempts
        # (the A5 curve inputs; TruDi lacks one intermediate pair).
        corrected_cells = self.evals.merge(final[["run_id", "student"]], on="run_id")
        corrected_cells = corrected_cells.loc[
            (corrected_cells["condition"] == "mixed")
            & (corrected_cells["correction"] == CORRECTION)
        ].drop_duplicates(subset=["run_id", "transitions", "condition", "terrain_row"])
        self.assertEqual(
            corrected_cells["student"].value_counts().to_dict(),
            {"gaussian": 840, "trudi": 836},
        )
        corrected = attempts.loc[attempts["condition"].isin(["mixed", "waves"])]
        self.assertEqual(len(corrected), 336)
        self.assertEqual(set(corrected["correction"]), {CORRECTION})
        other = attempts.loc[~attempts["condition"].isin(["mixed", "waves"])]
        self.assertTrue(other["correction"].isna().all())
        result = compare_seed_values(
            self.frames, self.baseline / "seed-values.csv"
        )
        self.assertEqual(result["native_return_rows"], 210)
        self.assertTrue(result["exact_match"])

    def test_historical_pointers_are_declared_not_recorded(self):
        pointers = self.runs.loc[self.runs["cohort"] == "historical-pointer"]
        self.assertGreater(len(pointers), 0)
        for column in ("train_terrain", "inputs_ablation", "spawn_regime"):
            self.assertEqual(set(pointers[column]), {NOT_RECORDED})

    def test_teacher_reference_attempts_carry_the_required_correction(self):
        teachers = self.runs.loc[self.runs["cohort"] == "teacher-reference"]
        self.assertEqual(teachers["run_id"].tolist(), ["fwdscan_oracle"])
        cells = self.evals.loc[self.evals["run_id"] == "fwdscan_oracle"]
        required = cells.loc[cells["condition"].isin(["mixed", "waves"])]
        attempts = required.drop_duplicates(
            subset=["run_id", "transitions", "condition", "terrain_row"]
        )
        self.assertEqual(len(attempts), 8)
        self.assertEqual(set(attempts["correction"]), {CORRECTION})
        self.assertEqual(len(required), 8 * 14)
