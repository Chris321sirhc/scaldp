"""Contract acceptance tests 9, 10, and 11: absence never becomes zero,
duplicate/conflict handling never averages, and the frozen W&B adapter
never multiplies _step by num_envs.

Host-light: adapter- and merge-level probes run in-process on the plain
interpreter; the corrupt-JSON exit code goes through the CLI subprocess.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _analysis_support as support

from scaldp.analysis import adapters
from scaldp.analysis.analyses.base import merge_run_series
from scaldp.analysis.metrics import MetricFrame, resolve_duplicates
from scaldp.analysis.selector import load_manifest, resolve_record


def _manifest_selection(
    self: support.TempCase,
    run_id: str,
    sources: list[dict],
    input_roots: dict | None = None,
):
    run = self.tmp / run_id
    run.mkdir(exist_ok=True)
    manifest = support.write_manifest(
        self.tmp,
        [support.run_record(run, run_id, sources)],
        input_roots,
        name=f"{run_id}-selection.json",
    )
    selection = load_manifest(manifest)
    record = selection.runs[0]
    resolve_record(record, selection.input_roots)
    return record


def _prepared(
    self: support.TempCase,
    run_id: str,
    sources: list[dict],
    input_roots: dict | None = None,
):
    """A record plus its adapter results and a merge context, as the runner
    would hand them to an analysis."""
    record = _manifest_selection(self, run_id, sources, input_roots)
    results = {
        source.source_id: adapters.read_source(source, record)
        for source in record.sources
    }
    from scaldp.analysis.analyses.base import AnalysisContext

    ctx = AnalysisContext(
        spec=None,
        parameters={},
        runs=[record],
        prepared={record.run_id: dict(results)},
        output_dir=Path("."),
        options=None,
        req_hash="",
        generator={},
        helper_hashes={},
    )
    return record, results, ctx


class AbsenceNeverBecomesZeroTests(support.TempCase):
    def test_missing_field_is_a_coverage_record(self) -> None:
        run = self.tmp / "run-a"
        run.mkdir()
        (run / "evaluation_5000000.json").write_text(
            json.dumps(support.g1_eval_payload(5_000_000, fall_rate=None)),
            encoding="utf-8",
        )
        _, results, _ = _prepared(
            self, "run-a", [support.eval_source("evaluation_5000000.json", "eval-5m")]
        )
        result = results["eval-5m"]
        self.assertEqual(
            [f.raw_key for f in result.frames if f.raw_key == "fall_rate"], []
        )
        gaps = [gap for gap in result.coverage if gap.raw_key == "fall_rate"]
        self.assertEqual(len(gaps), 1)
        self.assertIn("missing or non-finite", gaps[0].reason)
        self.assertEqual(gaps[0].axis_value, 5_000_000)

    def test_sparse_nan_and_infinity_become_missing_coverage(self) -> None:
        # Python's JSON parser accepts NaN/Infinity literals; the adapter
        # must treat them as missing, never as values.
        run = self.tmp / "run-a"
        run.mkdir()
        payload = support.g1_eval_payload(5_000_000)
        payload["fall_rate"] = float("nan")
        payload["return_std"] = float("inf")
        (run / "evaluation_5000000.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        _, results, _ = _prepared(
            self, "run-a", [support.eval_source("evaluation_5000000.json", "eval-5m")]
        )
        result = results["eval-5m"]
        raw_keys = {frame.raw_key for frame in result.frames}
        self.assertNotIn("fall_rate", raw_keys)
        self.assertNotIn("return_std", raw_keys)
        self.assertIn("return_mean", raw_keys)
        gap_keys = {gap.raw_key for gap in result.coverage}
        self.assertIn("fall_rate", gap_keys)
        self.assertIn("return_std", gap_keys)

    def test_corrupt_json_is_exit_2_at_run_time(self) -> None:
        run = self.tmp / "run-a"
        run.mkdir()
        (run / "evaluation_5000000.json").write_text(
            '{"transitions": 5000000, "retu', encoding="utf-8"
        )
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "run-a",
                    [support.eval_source("evaluation_5000000.json", "eval-5m")],
                )
            ],
        )
        result = support.run_cli(
            "--analysis",
            "eval_curves",
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("corrupt JSON", result.stderr)

    def test_literal_zero_is_a_value_not_an_absence(self) -> None:
        run = self.tmp / "run-a"
        run.mkdir()
        payload = support.g1_eval_payload(5_000_000, fall_rate=0.0)
        payload["velocity_tracking_error_mean"] = None  # a genuine absence beside it
        (run / "evaluation_5000000.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        _, results, _ = _prepared(
            self, "run-a", [support.eval_source("evaluation_5000000.json", "eval-5m")]
        )
        result = results["eval-5m"]
        zero_frames = [f for f in result.frames if f.raw_key == "fall_rate"]
        self.assertEqual(len(zero_frames), 1)
        self.assertEqual(zero_frames[0].value, 0.0)
        gap_keys = {gap.raw_key for gap in result.coverage}
        self.assertIn("velocity_tracking_error_mean", gap_keys)

    def test_prefixed_records_keep_raw_key_and_condition_lineage(self) -> None:
        run = self.tmp / "run-a"
        run.mkdir()
        (run / "evaluation_prefixed.json").write_text(
            json.dumps(support.prefixed_eval_payload(5_000_000)), encoding="utf-8"
        )
        _, results, _ = _prepared(
            self,
            "run-a",
            [
                support.eval_source(
                    "evaluation_prefixed.json",
                    "eval-prefixed",
                    condition="play_headline",
                    schema="prefixed_trudi_runner",
                )
            ],
        )
        result = results["eval-prefixed"]
        returns = [
            f
            for f in result.frames
            if f.canonical_metric == "return" and f.statistic == "mean"
        ]
        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0].raw_key, "play_headline/return_mean")
        self.assertEqual(returns[0].condition_id, "play_headline")
        self.assertEqual(returns[0].protocol_id, "headline-v1")

    def test_stratified_rows_preserve_their_names_in_the_typed_asset(self) -> None:
        run = self.tmp / "run-a"
        run.mkdir()
        (run / "evaluation_stratified.json").write_text(
            json.dumps(support.stratified_payload(5_000_000, fall_rate=None)),
            encoding="utf-8",
        )
        _, results, _ = _prepared(
            self,
            "run-a",
            [
                support.eval_source(
                    "evaluation_stratified.json",
                    "eval-strat",
                    condition="stratified_v2",
                    schema="stratified_v2",
                )
            ],
        )
        result = results["eval-strat"]
        rows = result.typed_assets["stratified_rows"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["terrain_family"], "stairs")
        self.assertEqual(rows[0]["terrain_row"], 2)
        # adapter frames keep the terrain lineage too
        frame = next(f for f in result.frames if f.raw_key == "return_mean")
        self.assertEqual(frame.terrain_family, "stairs")
        self.assertEqual(frame.terrain_row, 2)
        self.assertEqual(frame.condition_id, "stratified_v2")
        # the missing fall_rate is coverage, never a zero
        self.assertEqual([f for f in result.frames if f.raw_key == "fall_rate"], [])
        self.assertIn("fall_rate", {g.raw_key for g in result.coverage})


class ConflictAndDuplicateTests(support.TempCase):
    def _two_eval_sources(self, second_return: float):
        run = self.tmp / "run-a"
        run.mkdir(exist_ok=True)
        first = support.g1_eval_payload(
            5_000_000,
            fall_rate=None,
            return_std=None,
            velocity_tracking_error_mean=None,
            velocity_tracking_error_yaw_mean=None,
        )
        second = dict(first, return_mean=second_return)
        (run / "evaluation_first.json").write_text(json.dumps(first), encoding="utf-8")
        (run / "evaluation_second.json").write_text(
            json.dumps(second), encoding="utf-8"
        )
        return [
            support.eval_source("evaluation_first.json", "eval-first"),
            support.eval_source("evaluation_second.json", "eval-second"),
        ]

    def _eval_curves_table(self, sources: list[dict]) -> dict:
        from scaldp.analysis.export import stable_name
        from scaldp.analysis.request import AnalysisRequest
        from scaldp.analysis.runner import build_analysis_bundle

        record = _manifest_selection(self, "run-a", sources)
        request = AnalysisRequest(
            analyses=["eval_curves"],
            selector=type(
                "S", (), {"runs": [record], "input_roots": {}, "manifest_path": None}
            )(),
            output_dir=self.tmp / "out",
        )
        result = build_analysis_bundle(request)
        assert result.exit_code in (0, 1), result.bundle
        table = (
            self.tmp
            / "out"
            / "eval_curves"
            / "tables"
            / stable_name(
                "eval_curves", "run-a", "play_headline", "eval-curves", "json"
            )
        )
        return support.load_json(table)

    def test_overlapping_sources_keep_both_values_never_the_mean(self) -> None:
        table = self._eval_curves_table(self._two_eval_sources(30.0))
        returns = support.find_frames(table["frames"], canonical="return")
        # the per-run table follows declaration order: the later source wins
        self.assertEqual([f["value"] for f in returns], [30.0])
        metrics_lines = [
            json.loads(line)
            for line in (self.tmp / "out" / "metrics.jsonl").read_text().splitlines()
        ]
        values = sorted(
            entry["value"]
            for entry in metrics_lines
            if entry["canonical_metric"] == "return"
        )
        self.assertEqual(values, [30.0])  # the mean (20.25) appears nowhere
        # the losing source is not erased: the table's provenance inputs
        # still list both files
        input_names = {
            Path(entry["resolved_path"]).name for entry in table["provenance"]["inputs"]
        }
        self.assertEqual(
            input_names, {"evaluation_first.json", "evaluation_second.json"}
        )

    def test_explicit_choice_selects_one_source(self) -> None:
        # selecting only the earlier source is the explicit choice; its
        # value is the evidence
        table = self._eval_curves_table(self._two_eval_sources(30.0)[:1])
        returns = support.find_frames(table["frames"], canonical="return")
        self.assertEqual([f["value"] for f in returns], [10.5])

    def test_exact_duplicate_records_keep_full_lineage(self) -> None:
        sources = self._two_eval_sources(30.0)  # both files carry the same values
        record, results, _ = _prepared(self, "run-a", sources)
        frames = [
            frame
            for result in results.values()
            for frame in result.frames
            if frame.raw_key == "return_mean"
        ]
        # two files are distinct segments, so both observations coexist
        # with full lineage
        self.assertEqual(
            sorted({f.segment_id for f in frames}),
            ["evaluation_first", "evaluation_second"],
        )
        # byte-identical lineage (same source, same segment) deduplicates
        duplicate = MetricFrame(**dict(frames[0].__dict__))
        kept, conflicts = resolve_duplicates([frames[0], duplicate])
        self.assertEqual(len(kept), 1)
        self.assertEqual(conflicts, [])
        self.assertEqual(kept[0].value, frames[0].value)
        # both input files stay in the merged adapter lineage
        inputs = sorted(
            entry["path"] for result in results.values() for entry in result.inputs
        )
        self.assertEqual(inputs, ["evaluation_first.json", "evaluation_second.json"])
        del record

    def test_conflicting_sources_require_an_explicit_choice(self) -> None:
        # the metric-layer contract: two sources covering the same slot with
        # identical context conflict unless the request selects one
        base = dict(
            run_id="r",
            raw_key="k",
            canonical_metric="m",
            unit="u",
            aggregation="mean",
            axis_kind="transitions",
            axis_value=5.0,
            source_row=None,
            segment_id=None,
        )
        first = MetricFrame(**base, source_id="eval-first", value=1.0)
        second = MetricFrame(**base, source_id="eval-second", value=2.0)
        kept, conflicts = resolve_duplicates([first, second])
        self.assertEqual(kept, [])
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["sources"], ["eval-first", "eval-second"])
        self.assertEqual(conflicts[0]["resolution"], "conflict")
        # never an average anywhere in the resolution
        self.assertNotIn(1.5, [entry.get("value") for entry in conflicts])
        # the explicit choice keeps only the chosen source's records
        kept, _ = resolve_duplicates([first, second], chosen_source_ids={"eval-first"})
        self.assertEqual([f.value for f in kept], [1.0])

    def test_same_source_distinct_lineage_stays_distinct(self) -> None:
        base = dict(
            run_id="r",
            source_id="a",
            raw_key="k",
            canonical_metric="m",
            unit="u",
            aggregation="mean",
            axis_kind="transitions",
            axis_value=5.0,
        )
        one = MetricFrame(**base, value=1.0, source_row=1)
        two = MetricFrame(**base, value=1.2, source_row=2)
        kept, conflicts = resolve_duplicates([one, two])
        self.assertEqual(conflicts, [])
        self.assertEqual(sorted(f.value for f in kept), [1.0, 1.2])

    def test_sparse_gaps_stay_gaps(self) -> None:
        rows = []
        for t in support.G1_TRANSITIONS:
            row = support.g1_trainer_row(t)
            if t == 10_000_000:
                del row["matching_penalty_mean"]  # a gap in the middle
            rows.append(row)
        run = self.tmp / "run-a"
        run.mkdir()
        (run / "training.out").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        record, _, ctx = _prepared(self, "run-a", [support.trainer_source()])
        merged = merge_run_series(ctx, record, ("trainer_log", "wandb_export"))
        column = merged["series"]["matching_penalty_mean"]
        self.assertEqual(column, [0.1, None, 0.1])  # the gap stays a gap


class WandbAdapterTests(support.TempCase):
    def _wandb_source(self, rows: list[dict], *, sampled=None, remote=None):
        (self.tmp / "wb-cache").mkdir(exist_ok=True)
        payload = {"id": "wb1", "name": "n", "rows": rows}
        if sampled is not None:
            payload["sampled"] = sampled
        (self.tmp / "wb-cache" / "kd-run.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return support.wandb_source(
            "kd-run.json",
            input_root="wb",
            remote=remote or "entity/project/runid",
        )

    def _merged(self, source: dict, run_id: str = "wb-run"):
        record, results, ctx = _prepared(
            self, run_id, [source], {"wb": str(self.tmp / "wb-cache")}
        )
        return record, merge_run_series(ctx, record, ("trainer_log", "wandb_export"))

    def test_unmapped_step_never_substitutes_or_multiplies(self) -> None:
        rows = [
            {"_step": 0, "train/num_envs": 4096, "train/task_reward_mean": 1.0},
            {"_step": 1, "train/num_envs": 4096, "train/task_reward_mean": 1.25},
        ]
        source = self._wandb_source(rows)
        record, merged = self._merged(source)
        self.assertIsNone(merged)  # no recorded transitions: no series at all
        result = adapters.read_source(record.sources[0], record)
        self.assertEqual(result.typed_assets["series"]["axis"]["values"], [])

    def test_recorded_transitions_stay_the_axis_regardless_of_num_envs(self) -> None:
        rows = [
            {
                "_step": 0,
                "train/transitions": 1_000_000,
                "train/num_envs": 4096,
                "train/task_reward_mean": 1.0,
            },
            {
                "_step": 1,
                "train/transitions": 2_000_000,
                "train/num_envs": 8192,
                "train/task_reward_mean": 1.5,
            },
            {
                "_step": 2,
                "train/transitions": 3_000_000,
                "train/num_envs": 8192,
                "train/task_reward_mean": 2.0,
            },
        ]
        source = self._wandb_source(rows)
        record, merged = self._merged(source)
        self.assertEqual(merged["axis_values"], [1_000_000, 2_000_000, 3_000_000])
        self.assertEqual(merged["series"]["task_reward_mean"], [1.0, 1.5, 2.0])
        # no num_envs multiplication anywhere in the merge
        self.assertNotIn(1_000_000 * 4096, merged["axis_values"])
        self.assertNotIn(3_000_000 * 8192, merged["axis_values"])

    def test_resumed_run_with_changed_num_envs_keeps_all_rows(self) -> None:
        resume_one = self._wandb_source(
            [
                {
                    "_step": 0,
                    "train/transitions": 1_000_000,
                    "train/num_envs": 4096,
                    "train/task_reward_mean": 1.0,
                },
                {
                    "_step": 1,
                    "train/transitions": 2_000_000,
                    "train/num_envs": 4096,
                    "train/task_reward_mean": 1.5,
                },
            ],
        )
        # a second source for the resume, overlapping at 2M with new values
        payload = {
            "id": "wb2",
            "name": "resume",
            "rows": [
                {
                    "_step": 0,
                    "train/transitions": 2_000_000,
                    "train/num_envs": 8192,
                    "train/task_reward_mean": 1.75,
                },
                {
                    "_step": 1,
                    "train/transitions": 3_000_000,
                    "train/num_envs": 8192,
                    "train/task_reward_mean": 2.0,
                },
            ],
        }
        (self.tmp / "wb-cache" / "kd-resume.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        resume_two = support.wandb_source(
            "kd-resume.json",
            sid="wandb-resume",
            input_root="wb",
            remote="entity/project/runid",
        )
        record = _manifest_selection(
            self, "wb-run", [resume_one, resume_two], {"wb": str(self.tmp / "wb-cache")}
        )
        from scaldp.analysis.analyses.base import AnalysisContext

        results = {
            source.source_id: adapters.read_source(source, record)
            for source in record.sources
        }
        ctx = AnalysisContext(
            spec=None,
            parameters={},
            runs=[record],
            prepared={record.run_id: dict(results)},
            output_dir=Path("."),
            options=None,
            req_hash="",
            generator={},
            helper_hashes={},
        )
        merged = merge_run_series(ctx, record, ("trainer_log", "wandb_export"))
        self.assertEqual(merged["axis_values"], [1_000_000, 2_000_000, 3_000_000])
        # the resume's row wins the overlap; nothing is dropped or rescaled
        self.assertEqual(merged["series"]["task_reward_mean"], [1.0, 1.75, 2.0])
        self.assertEqual(
            merged["sources"], ["wandb-metrics", "wandb-resume", "wandb-resume"]
        )

    def test_sampled_history_is_labeled_sampled(self) -> None:
        rows = [
            {"_step": 0, "train/transitions": 1_000_000, "train/task_reward_mean": 1.0},
            {"_step": 1, "train/transitions": 2_000_000, "train/task_reward_mean": 1.5},
        ]
        source = self._wandb_source(rows, sampled=True)
        record = _manifest_selection(
            self, "wb-run", [source], {"wb": str(self.tmp / "wb-cache")}
        )
        result = adapters.read_source(record.sources[0], record)
        self.assertTrue(result.producer["sampled"])
        self.assertTrue(any("sampled" in warning for warning in result.warnings))
        # unsampled exports are not labeled
        source_plain = self._wandb_source(rows, sampled=None)
        record2 = _manifest_selection(
            self, "wb-run2", [source_plain], {"wb": str(self.tmp / "wb-cache")}
        )
        result2 = adapters.read_source(record2.sources[0], record2)
        self.assertFalse(result2.producer["sampled"])
        self.assertFalse(any("sampled" in warning for warning in result2.warnings))

    def test_missing_cache_needs_fetch(self) -> None:
        (self.tmp / "wb-cache").mkdir(exist_ok=True)
        source = support.wandb_source(
            "kd-absent.json", input_root="wb", remote="entity/project/runid"
        )
        record = _manifest_selection(
            self, "wb-run", [source], {"wb": str(self.tmp / "wb-cache")}
        )
        from scaldp.analysis.errors import NeedsFetch

        with self.assertRaises(NeedsFetch) as ctx:
            adapters.read_source(record.sources[0], record)
        self.assertEqual(ctx.exception.remote, "entity/project/runid")


if __name__ == "__main__":
    unittest.main()
