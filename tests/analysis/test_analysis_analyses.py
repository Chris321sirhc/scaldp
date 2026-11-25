"""Contract acceptance tests 5, 6, 7, and 8: the five required analyses over
COMPLETE synthetic G1 and Ant-Flat fixtures, G1-only helper refusals,
profile metadata and overrides, and the four evaluation adapter shapes with
condition isolation.

Tests that render figures or need numpy math are gated with
REQUIRES_FULL_ENV; the refusal/override/table tests run host-light.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _analysis_support as support

ALL_FIVE = [
    "reward_composition",
    "term_sizes",
    "eval_curves",
    "run_comparison",
    "action_distributions",
]


@support.REQUIRES_FULL_ENV
class FiveAnalysesTests(support.TempCase):
    def test_all_required_analyses_run_on_complete_g1_fixture(self) -> None:
        a = support.make_g1_run(self.tmp, "g1-a")
        b = support.make_g1_run(self.tmp, "g1-b")
        (b / "evaluation_5000000.json").write_text(
            json.dumps(support.g1_eval_payload(5_000_000, return_mean=20.0)) + "\n",
            encoding="utf-8",
        )
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    a,
                    "g1-a",
                    [
                        support.trainer_source(),
                        *[
                            support.eval_source(f"evaluation_{t}.json", f"eval-{t}")
                            for t in support.G1_TRANSITIONS
                        ],
                        support.action_source(),
                    ],
                ),
                support.run_record(
                    b,
                    "g1-b",
                    [
                        support.eval_source("evaluation_5000000.json", "eval-5m"),
                    ],
                    label="second G1 run",
                ),
            ],
        )
        out = self.tmp / "out"
        args: list[str] = ["--output-dir", str(out), "--runs-json", str(manifest)]
        for name in ALL_FIVE:
            args = ["--analysis", name, *args]
        result = support.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)

        bundle = support.load_json(out / "analyses.json")
        self.assertEqual(
            sorted(entry["name"] for entry in bundle["analyses"]), sorted(ALL_FIVE)
        )
        for entry in bundle["analyses"]:
            self.assertEqual(entry["status"], "available", entry)
            for artifact in entry["artifacts"]:
                self.assertEqual(artifact["status"], "available", artifact)

        # observed-dimension checks: named joints come from the cell asset
        action_table = support.artifact_path(
            out, "action_distributions", "g1-a", None, "action-distributions", "json"
        )
        frames = support.load_json(action_table)["frames"]
        names = sorted({frame["joint"] for frame in frames})
        self.assertEqual(names, sorted(support.G1_JOINTS))
        self.assertEqual(len(names), 29)
        for frame in frames:
            self.assertEqual(frame["env_profile"], "g1_velocity")
            self.assertEqual(frame["task_id"], "Unitree-G1-Stairs")

        # the run_comparison table carries both runs within one environment
        comparison = support.artifact_path(
            out, "run_comparison", None, None, "run-comparison", "json"
        )
        comparison_payload = support.load_json(comparison)
        self.assertEqual(sorted(comparison_payload["run_ids"]), ["g1-a", "g1-b"])
        self.assertEqual(comparison_payload["metadata"]["env_profile"], "g1_velocity")

        # figures exist for every rendering analysis
        self.assertTrue(
            support.artifact_path(
                out, "eval_curves", "g1-a", "play_headline", "eval-curves", "png"
            ).is_file()
        )
        self.assertTrue(
            support.artifact_path(
                out, "term_sizes", "g1-a", None, "term-curves", "png"
            ).is_file()
        )
        self.assertTrue(
            support.artifact_path(
                out, "reward_composition", "g1-a", None, "reward-panels", "png"
            ).is_file()
        )
        self.assertTrue(
            support.artifact_path(
                out, "run_comparison", None, None, "run-comparison", "png"
            ).is_file()
        )
        self.assertTrue(
            support.artifact_path(
                out, "action_distributions", "g1-a", None, "action-violins", "png"
            ).is_file()
        )

    def test_ant_flat_fixture_with_typed_eight_joint_assets(self) -> None:
        run = support.make_ant_run(self.tmp, "ant-a")
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "ant-a",
                    [
                        support.trainer_source(),
                        support.eval_source("evaluation_5000000.json", "eval-5m"),
                        support.action_source(),
                    ],
                    meta=support.ANT_META,
                ),
            ],
        )
        out = self.tmp / "out"
        args: list[str] = ["--output-dir", str(out), "--runs-json", str(manifest)]
        for name in (
            "reward_composition",
            "term_sizes",
            "eval_curves",
            "action_distributions",
        ):
            args = ["--analysis", name, *args]
        result = support.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)

        action_table = support.artifact_path(
            out, "action_distributions", "ant-a", None, "action-distributions", "json"
        )
        frames = support.load_json(action_table)["frames"]
        names = sorted({frame["joint"] for frame in frames})
        self.assertEqual(names, sorted(support.ANT_JOINTS))
        self.assertEqual(len(names), 8)
        for frame in frames:
            self.assertEqual(frame["env_profile"], "ant_flat")
            self.assertEqual(frame["task_id"], "Ant-Flat")

    def test_g1_and_ant_artifacts_never_share_assets(self) -> None:
        g1 = support.make_g1_run(self.tmp, "g1-x", samples=0)
        ant = support.make_ant_run(self.tmp, "ant-x")
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(g1, "g1-x", [support.action_source()]),
                support.run_record(
                    ant, "ant-x", [support.action_source()], meta=support.ANT_META
                ),
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        bundle = support.load_json(out / "analyses.json")
        inputs_by_run = {
            run_entry["id"]: run_entry["run_dir"] for run_entry in bundle["runs"]
        }
        self.assertEqual(inputs_by_run["g1-x"], str(g1.resolve()))
        self.assertEqual(inputs_by_run["ant-x"], str(ant.resolve()))
        g1_table = support.load_json(
            support.artifact_path(
                out,
                "action_distributions",
                "g1-x",
                None,
                "action-distributions",
                "json",
            )
        )
        ant_table = support.load_json(
            support.artifact_path(
                out,
                "action_distributions",
                "ant-x",
                None,
                "action-distributions",
                "json",
            )
        )
        # each run's frames come purely from its own observed asset
        self.assertEqual(
            {f["joint"] for f in g1_table["frames"]}, set(support.G1_JOINTS)
        )
        self.assertEqual(
            {f["joint"] for f in ant_table["frames"]}, set(support.ANT_JOINTS)
        )
        # the ant frames never carry a G1 joint name
        self.assertFalse(
            {f["joint"] for f in ant_table["frames"]} & set(support.G1_JOINTS)
        )


class G1OnlyRefusalTests(support.TempCase):
    def test_action_distributions_refuses_29_joint_cell_for_ant(self) -> None:
        run = support.make_ant_run(self.tmp, "ant-bad")
        (run / "action_cell.json").write_text(
            json.dumps(support.action_cell(support.G1_JOINTS, task_id="Ant-Flat"))
            + "\n",
            encoding="utf-8",
        )
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run, "ant-bad", [support.action_source()], meta=support.ANT_META
                ),
            ],
        )
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("never relabeled as Ant", result.stderr)
        self.assertIn("action dimension is 8", result.stderr)

    def test_g1_monitor_occupancy_refuses_ant_flat(self) -> None:
        run = support.make_ant_run(self.tmp, "ant-mon")
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "ant-mon",
                    [
                        support.eval_source("evaluation_5000000.json", "eval-5m"),
                    ],
                    meta=support.ANT_META,
                ),
            ],
        )
        result = support.run_cli(
            "--analysis",
            "g1_monitor_occupancy",
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("ant_flat", result.stderr)
        self.assertIn("no terrain grid", result.stderr)


class ProfileMetadataTests(support.TempCase):
    def _cell_run(self, name: str, **overrides) -> dict:
        run = support.make_g1_run(self.tmp, name, samples=0)
        return support.run_record(
            run, name, [support.action_source()], label=f"{name} fixture", **overrides
        )

    def test_unknown_environment_profile_is_exit_2(self) -> None:
        record = self._cell_run("g1-u", env_profile="martian_lope")
        manifest = support.write_manifest(self.tmp, [record])
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown environment profile 'martian_lope'", result.stderr)

    def test_compatible_override_fills_missing_metadata_and_lands_in_provenance(
        self,
    ) -> None:
        record = self._cell_run("g1-override")
        record["env_profile"] = "<FILL: environment profile>"
        record["label"] = "<FILL: label>"
        record["state"] = "<FILL: state>"
        record["metadata_overrides"] = {
            "env_profile": "g1_velocity",
            "label": "Override fixture",
            "state": "terminal",
        }
        manifest = support.write_manifest(self.tmp, [record])
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        selected = support.load_json(out / "selected-runs.json")["runs"][0]
        self.assertEqual(selected["env_profile"], "g1_velocity")
        self.assertEqual(selected["label"], "Override fixture")
        self.assertEqual(selected["metadata_overrides"], record["metadata_overrides"])

        bundle = support.load_json(out / "analyses.json")
        self.assertEqual(
            bundle["metadata"]["metadata_overrides"]["g1-override"],
            record["metadata_overrides"],
        )
        table = support.artifact_path(
            out,
            "action_distributions",
            "g1-override",
            None,
            "action-distributions",
            "json",
        )
        payload = support.load_json(table)
        self.assertEqual(
            payload["provenance"]["metadata"]["metadata_overrides"]["g1-override"][
                "env_profile"
            ],
            "g1_velocity",
        )
        self.assertTrue(payload["frames"])
        self.assertEqual(payload["frames"][0]["env_profile"], "g1_velocity")

    def test_contradictory_override_is_exit_2(self) -> None:
        record = self._cell_run("g1-conflict")
        record["metadata_overrides"] = {"env_profile": "ant_flat"}
        manifest = support.write_manifest(self.tmp, [record])
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("contradicts declared", result.stderr)

    def test_unfilled_placeholder_is_exit_2_with_named_field(self) -> None:
        record = self._cell_run("g1-ph")
        record["task_id"] = "<FILL: task_id>"
        manifest = support.write_manifest(self.tmp, [record])
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("'task_id'", result.stderr)
        self.assertIn("<FILL: task_id>", result.stderr)


class EvalFixtureTests(support.TempCase):
    @support.REQUIRES_FULL_ENV
    def test_flat_prefixed_and_nested_monitor_each_behave(self) -> None:
        run = self.tmp / "g1-shapes"
        run.mkdir()
        # flat and prefixed carry full curve fields (drawable); the monitor
        # payload is not a curve and must contribute nothing
        (run / "evaluation_5000000.json").write_text(
            json.dumps(support.g1_eval_payload(5_000_000)) + "\n", encoding="utf-8"
        )
        (run / "evaluation_prefixed.json").write_text(
            json.dumps(support.prefixed_eval_payload(10_000_000)) + "\n",
            encoding="utf-8",
        )
        (run / "monitor_current_15000000.json").write_text(
            json.dumps(support.monitor_payload(15_000_000)) + "\n", encoding="utf-8"
        )
        sources = [
            support.eval_source("evaluation_5000000.json", "eval-flat"),
            support.eval_source(
                "evaluation_prefixed.json",
                "eval-prefixed",
                condition="play_headline",
                schema="prefixed_trudi_runner",
            ),
            support.eval_source(
                "monitor_current_15000000.json",
                "eval-monitor",
                schema="trudi-monitor-current",
            ),
        ]
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "g1-shapes", sources)]
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "eval_curves",
            "--analysis",
            "g1_monitor_occupancy",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        table = support.load_json(
            support.artifact_path(
                out, "eval_curves", "g1-shapes", "play_headline", "eval-curves", "json"
            )
        )
        # the checkpoint table draws from the prefix-stripped series assets:
        # flat and prefixed checkpoints both feed the same canonical keys
        raw_keys = {frame["raw_key"] for frame in table["frames"]}
        self.assertIn("return_mean", raw_keys)
        axis_values = {frame["axis_value"] for frame in table["frames"]}
        self.assertEqual(axis_values, {5_000_000, 10_000_000})  # flat + prefixed
        # the monitor payload contributed no curve rows
        self.assertNotIn("population", raw_keys)

        # the nested monitor record drives the G1 occupancy analysis
        occupancy = support.load_json(
            support.artifact_path(
                out,
                "g1_monitor_occupancy",
                "g1-shapes",
                None,
                "monitor-occupancy",
                "json",
            )
        )
        totals = support.find_frames(
            occupancy["frames"], canonical="monitor:source_occupancy_total"
        )
        self.assertEqual(len(totals), 1)
        self.assertEqual(totals[0]["value"], 4.0)
        sampled = support.find_frames(
            occupancy["frames"], canonical="monitor:sampled_occupancy_total"
        )
        self.assertEqual(sampled[0]["value"], 100.0)

    def test_two_conditions_are_never_pooled(self) -> None:
        run = self.tmp / "g1-conditions"
        run.mkdir()
        for condition, base in (("play_headline", 10.0), ("training_bridge", 40.0)):
            (run / f"evaluation_{condition}.json").write_text(
                json.dumps(
                    support.prefixed_eval_payload(
                        5_000_000,
                        condition,
                        return_mean=base,
                        fall_rate=None,
                        return_std=None,
                        velocity_tracking_error_mean=None,
                        velocity_tracking_error_yaw_mean=None,
                    )
                )
                + "\n",
                encoding="utf-8",
            )
        sources = [
            support.eval_source(
                "evaluation_play_headline.json",
                "eval-headline",
                condition="play_headline",
                schema="prefixed_trudi_runner",
            ),
            support.eval_source(
                "evaluation_training_bridge.json",
                "eval-bridge",
                condition="training_bridge",
                schema="prefixed_trudi_runner",
            ),
        ]
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "g1-conditions", sources)]
        )
        options = self.tmp / "options.json"
        options.write_text(
            json.dumps({"eval_curves": {"condition": "play_headline"}}),
            encoding="utf-8",
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "eval_curves",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        # exit 1: the sparse rows cannot feed the required PNG; the table
        # (and the isolation evidence) still land
        self.assertEqual(result.returncode, 1, result.stderr)
        table = support.load_json(
            support.artifact_path(
                out,
                "eval_curves",
                "g1-conditions",
                "play_headline",
                "eval-curves",
                "json",
            )
        )
        frames = table["frames"]
        self.assertTrue(frames)
        # the bridge condition contributed nothing: only the headline values
        self.assertEqual(
            {
                frame["value"]
                for frame in support.find_frames(frames, canonical="return")
            },
            {10.0},
        )
        self.assertNotIn(40.0, {frame["value"] for frame in frames})
        self.assertEqual(table["metadata"]["condition"], "play_headline")
        bundle = support.load_json(out / "analyses.json")
        joined = "\n".join(bundle["warnings"])
        self.assertIn("eval-bridge", joined)
        self.assertIn("contributing nothing", joined)

    def test_stratified_rows_preserve_names_and_never_zero_fill(self) -> None:
        run = self.tmp / "g1-stratified"
        run.mkdir()
        (run / "evaluation_stratified.json").write_text(
            json.dumps(support.stratified_payload(5_000_000, fall_rate=None)) + "\n",
            encoding="utf-8",
        )
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run,
                    "g1-stratified",
                    [
                        support.eval_source(
                            "evaluation_stratified.json",
                            "eval-stratified",
                            condition="stratified_v2",
                            schema="stratified_v2",
                        ),
                    ],
                ),
            ],
        )
        options = self.tmp / "options.json"
        options.write_text(
            json.dumps({"eval_curves": {"condition": "stratified_v2"}}),
            encoding="utf-8",
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "eval_curves",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        # exit 1 is correct here: the sparse stratified row cannot feed the
        # required eval-curves PNG; the table and its coverage still land
        self.assertEqual(result.returncode, 1, result.stderr)
        table = support.load_json(
            support.artifact_path(
                out,
                "eval_curves",
                "g1-stratified",
                "stratified_v2",
                "eval-curves",
                "json",
            )
        )
        frames = table["frames"]
        self.assertTrue(frames)
        self.assertEqual(table["metadata"]["condition"], "stratified_v2")
        returns = support.find_frames(frames, canonical="return")
        self.assertEqual([f["value"] for f in returns], [5.5])  # 5.0 + 5M/1e7
        # the missing fall_rate is a coverage record, never a zero
        self.assertEqual([f for f in frames if f["raw_key"] == "fall_rate"], [])
        fall_gaps = [
            gap for gap in table.get("coverage", []) if gap["raw_key"] == "fall_rate"
        ]
        self.assertTrue(fall_gaps)
        self.assertIn("not recorded", fall_gaps[0]["reason"])


if __name__ == "__main__":
    unittest.main()
