import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scaldp.eval.interfaces import EpisodeRecord, RunOutcome, TrialBatch
from scaldp.eval.results import ResultWriter, write_comparison


def record(i, value=1.0):
    return EpisodeRecord(
        "cell",
        i,
        0,
        i,
        3,
        7,
        value,
        2,
        False,
        True,
        True,
        {"fell_over": False},
        {"task_return_v1": {"value": value, "reason": None}},
    )


class ResultTests(unittest.TestCase):
    def test_stream_atomic_facts_and_complete_attempt_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "attempt-1"
            writer = ResultWriter(
                directory,
                requested={"id": "s"},
                resolved={"world": {"terrain": "x"}},
                policy={"sha": "a"},
                metric_ids=("task_return_v1",),
                requested_count=2,
                analysis_seed=5,
                bootstrap_replicates=100,
            )
            self.assertEqual(
                json.loads((directory / "status.json").read_text())["state"], "running"
            )
            writer.episode(record(0))
            writer.episode(record(1, 3.0))
            outcome = RunOutcome(
                "cell",
                "complete",
                2,
                (record(0), record(1, 3.0)),
                (TrialBatch(0, 0, 2, 3, 7),),
                None,
            )
            writer.outcome(outcome)
            status = json.loads((directory / "status.json").read_text())
            self.assertEqual(status["state"], "complete")
            self.assertEqual(status["actual_count"], 2)
            self.assertEqual(status["valid_counts"]["task_return_v1"], 2)
            self.assertEqual(
                len((directory / "episodes.jsonl").read_text().splitlines()), 2
            )
            self.assertIn(
                "input_hashes", json.loads((directory / "summary.json").read_text())
            )
            with self.assertRaises(FileExistsError):
                ResultWriter(directory, requested={}, resolved={}, policy={})
            with self.assertRaises(RuntimeError):
                writer.episode(record(2))

    def test_partial_failure_remains_failed_with_counts_and_partial_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "attempt"
            writer = ResultWriter(
                directory,
                requested={"id": "s"},
                resolved={},
                policy={},
                metric_ids=("task_return_v1",),
                requested_count=3,
            )
            writer.episode(record(0))
            writer.outcome(
                RunOutcome(
                    "cell",
                    "failed",
                    3,
                    (record(0),),
                    (TrialBatch(0, 0, 3, 3, 7),),
                    "RuntimeError: step",
                )
            )
            status = json.loads((directory / "status.json").read_text())
            self.assertEqual(status["state"], "failed")
            self.assertEqual(
                (status["requested_count"], status["actual_count"]), (3, 1)
            )
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["episodes_requested"], 3)
            self.assertEqual(summary["metrics"]["task_return_v1"]["requested_count"], 3)
            self.assertEqual(
                summary["metrics"]["task_return_v1"]["invalid_reasons"][
                    "episode_not_completed"
                ],
                2,
            )
            self.assertEqual(summary["failure_reason"], "RuntimeError: step")

    def test_short_population_is_incomplete_and_final_writer_failure_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "attempt"
            writer = ResultWriter(
                directory,
                requested={},
                resolved={},
                policy={},
                metric_ids=("task_return_v1",),
                requested_count=2,
            )
            writer.episode(record(0))
            writer.outcome(
                RunOutcome(
                    "cell",
                    "complete",
                    2,
                    (record(0),),
                    (TrialBatch(0, 0, 2, 0, 0),),
                    None,
                )
            )
            self.assertEqual(
                json.loads((directory / "status.json").read_text())["state"],
                "incomplete",
            )
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "attempt"
            writer = ResultWriter(
                directory,
                requested={},
                resolved={},
                policy={},
                metric_ids=("task_return_v1",),
            )
            with (
                patch(
                    "scaldp.eval.results.atomic_write_json",
                    side_effect=OSError("disk full"),
                ),
                self.assertRaises(OSError),
            ):
                writer.outcome(RunOutcome("cell", "complete", 0, (), (), None))
            self.assertNotEqual(
                json.loads((directory / "status.json").read_text())["state"], "complete"
            )

    def test_comparison_references_hashes_of_input_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, out = Path(tmp) / "a", Path(tmp) / "b", Path(tmp) / "comparison.json"
            for directory, value in ((a, 1.0), (b, 2.0)):
                writer = ResultWriter(
                    directory,
                    requested={},
                    resolved={},
                    policy={},
                    metric_ids=("task_return_v1",),
                    requested_count=1,
                )
                row = record(0, value)
                writer.episode(row)
                writer.outcome(
                    RunOutcome(
                        "cell",
                        "complete",
                        1,
                        (row,),
                        (TrialBatch(0, 0, 1, 3, 7),),
                        None,
                    )
                )
            write_comparison(out, {"eligible": True}, [a, b])
            payload = json.loads(out.read_text())
            self.assertEqual(
                {Path(x["path"]).parent.name for x in payload["inputs"]}, {"a", "b"}
            )
            self.assertTrue(all(len(x["sha256"]) == 64 for x in payload["inputs"]))

    def test_comparison_refuses_failed_incomplete_or_unstamped_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            failed = Path(tmp) / "failed"
            writer = ResultWriter(
                failed,
                requested={},
                resolved={},
                policy={},
                metric_ids=("task_return_v1",),
                requested_count=2,
            )
            writer.episode(record(0))
            writer.outcome(
                RunOutcome(
                    "cell",
                    "failed",
                    2,
                    (record(0),),
                    (TrialBatch(0, 0, 2, 3, 7),),
                    "step",
                )
            )
            with self.assertRaisesRegex(ValueError, "not complete"):
                write_comparison(Path(tmp) / "comparison.json", {}, [failed])
            incomplete = Path(tmp) / "incomplete"
            writer = ResultWriter(
                incomplete,
                requested={},
                resolved={},
                policy={},
                metric_ids=("task_return_v1",),
                requested_count=2,
            )
            row = record(0)
            writer.episode(row)
            writer.outcome(
                RunOutcome(
                    "cell", "complete", 2, (row,), (TrialBatch(0, 0, 2, 3, 7),), None
                )
            )
            with self.assertRaisesRegex(ValueError, "not complete"):
                write_comparison(
                    Path(tmp) / "comparison-incomplete.json", {}, [incomplete]
                )
            stale = Path(tmp) / "stale"
            stale.mkdir()
            (stale / "episodes.jsonl").write_text("old row\n")
            with self.assertRaises(FileExistsError):
                ResultWriter(stale, requested={}, resolved={}, policy={})
            with self.assertRaisesRegex(ValueError, "no run status"):
                write_comparison(Path(tmp) / "comparison2.json", {}, [stale])


if __name__ == "__main__":
    unittest.main()
