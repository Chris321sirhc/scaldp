"""AZ WP7: a failed training-time evaluation leaves evidence.

The record on disk, the cumulative trudi/diag/evaluation_status counters and the
evaluation_last_error note replace the console-line-only failure that used to
leave a run looking complete.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    from scaldp.runs.action_matching_runner import (
        ActionMatchingMjlabRunner,
    )
except (
    ImportError
) as error:  # Simulator dependencies are available in the sim container.
    raise unittest.SkipTest(
        "failed-evaluation tests run in unitree-rl-mjlab:latest"
    ) from error

from scaldp.training_eval.publish import record_failed_evaluation


class _CapturingLogger:
    enabled = True
    run_id = "run-eval-42"

    def __init__(self) -> None:
        self.payloads: list[tuple[str, dict, int]] = []
        self.notes: list[tuple[str, dict]] = []

    def log(self, metrics, *, prefix="", step=0):
        kept = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        self.payloads.append((prefix, kept, step))

    def note(self, name, payload):
        self.notes.append((name, dict(payload)))


class RecordFailedEvaluationTests(unittest.TestCase):
    def test_the_record_counters_and_note_all_land(self) -> None:
        logger = _CapturingLogger()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation_failed_5242880.json"
            status = record_failed_evaluation(
                logger,
                None,
                run_dir=Path(directory),
                transitions=5_242_880,
                condition="play_headline+training_bridge+sde_headline",
                error="cuda misbehaved",
                wandb_run_id="run-eval-42",
                step=5_242_880,
            )
            self.assertTrue(path.is_file())
            record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(status, {"attempts": 1, "completed": 0, "failed": 1})
        self.assertEqual(
            record,
            {
                "transitions": 5_242_880,
                "condition": "play_headline+training_bridge+sde_headline",
                "error": "cuda misbehaved",
                "wandb_run_id": "run-eval-42",
            },
        )
        prefix, scalars, step = logger.payloads[-1]
        self.assertEqual(prefix, "trudi/diag/evaluation_status")
        self.assertEqual(scalars, {"attempts": 1, "completed": 0, "failed": 1})
        self.assertEqual(step, 5_242_880)
        name, note = logger.notes[-1]
        self.assertEqual(name, "evaluation_last_error")
        self.assertEqual(note["error"], "cuda misbehaved")

    def test_the_error_is_truncated_to_2000_characters(self) -> None:
        logger = _CapturingLogger()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation_failed_1.json"
            record_failed_evaluation(
                logger,
                None,
                run_dir=Path(directory),
                transitions=1,
                condition=None,
                error="x" * 5000,
                wandb_run_id=None,
            )
            record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(record["error"]), 2000)
        self.assertEqual(logger.notes[-1][1]["error"], "x" * 2000)

    def test_a_failed_slice_gets_its_own_file_name(self) -> None:
        logger = _CapturingLogger()
        with tempfile.TemporaryDirectory() as directory:
            status = record_failed_evaluation(
                logger,
                {"attempts": 1, "completed": 1, "failed": 0},
                run_dir=Path(directory),
                transitions=7,
                condition="stairs_slice",
                error="oom",
                wandb_run_id=None,
                slice_failed=True,
            )
            self.assertTrue(Path(directory, "stairs_slice_failed_7.json").is_file())
        self.assertEqual(
            status,
            {"attempts": 2, "completed": 1, "failed": 1},
        )


class _TrainLoopHarness:
    """Drives the student's train loop for one iteration with a failing evaluator."""

    @staticmethod
    def _runner(directory: str, logger, *, slice_enabled: bool):
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)  # type: ignore[name-defined]
        runner.config = {
            "task_id": "Unitree-G1-Rough",
            "training": {
                "total_transitions": 10**9,
                "checkpoint_interval_transitions": 10**9,
                "evaluation_interval_transitions": 4096,
                "video_every_n_evaluations": 0,
                "critic_boundary_restart_threshold": 1.0,
                "max_boundary_restarts": 0,
            },
            "evaluation": {"episodes": 4},
            "monitor_current": {"enabled": False},
        }
        runner.stairs_slice = {
            "enabled": slice_enabled,
            "task_id": "Unitree-G1-Stairs",
            "episodes": 100,
            # The slice case isolates the slice: the mixed evaluation is
            # replaced, so only the slice's dispatch runs in this iteration.
            "interval_transitions": 10**9 if not slice_enabled else 4096,
            "replaces_mixed": slice_enabled,
        }
        runner.logger = logger
        runner.log_dir = Path(directory)
        runner.trainer = SimpleNamespace(
            global_transitions=0, iteration=0, support_restarts=0
        )
        runner._stop_requested = False
        return runner

    def run_one_iteration(self, *, slice_enabled: bool):
        logger = _CapturingLogger()
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(directory, logger, slice_enabled=slice_enabled)

            def collect_and_update():
                runner.trainer.iteration += 1
                runner.trainer.global_transitions += 4096
                return {"actor_loss": 0.1, "critic_boundary_fraction": 0.0}

            runner.collect_and_update = collect_and_update
            runner.save = lambda name=None: Path(directory) / (name or "model.pt")
            if slice_enabled:

                def raise_slice(_checkpoint):
                    raise RuntimeError("slice exploded")

                runner.evaluate_stairs_slice = raise_slice
                with patch(
                    "scaldp.runs.action_matching_runner.public_update_metrics",
                    return_value={},
                ):
                    runner.train(max_iterations=1)
                pattern = "stairs_slice_failed_*.json"
            else:

                def raise_eval(_episodes):
                    raise RuntimeError("evaluation exploded")

                runner.evaluate = raise_eval
                runner.task = SimpleNamespace(gridless=True, task_id="Unitree-G1-Rough")
                with patch(
                    "scaldp.runs.action_matching_runner.public_update_metrics",
                    return_value={},
                ):
                    runner.train(max_iterations=1)
                pattern = "evaluation_failed_*.json"
            failed = sorted(Path(directory).glob(pattern))
            # Read the record while the temporary directory still exists.
            record = (
                json.loads(failed[0].read_text(encoding="utf-8")) if failed else None
            )
            return logger, record


class TrainLoopFailureEvidenceTests(unittest.TestCase, _TrainLoopHarness):
    def test_a_failed_mixed_evaluation_leaves_the_record(self) -> None:
        logger, record = self.run_one_iteration(slice_enabled=False)
        self.assertIsNotNone(record)
        self.assertEqual(record["condition"], "own_env")
        self.assertEqual(record["error"], "evaluation exploded")
        self.assertEqual(record["wandb_run_id"], "run-eval-42")
        status_payloads = [
            payload
            for prefix, payload, _ in logger.payloads
            if prefix == "trudi/diag/evaluation_status"
        ]
        self.assertEqual(
            status_payloads, [{"attempts": 1, "completed": 0, "failed": 1}]
        )
        self.assertEqual(logger.notes[-1][0], "evaluation_last_error")

    def test_a_failed_slice_leaves_its_own_record(self) -> None:
        logger, record = self.run_one_iteration(slice_enabled=True)
        self.assertIsNotNone(record)
        self.assertEqual(record["condition"], "stairs_slice")
        status_payloads = [
            payload
            for prefix, payload, _ in logger.payloads
            if prefix == "trudi/diag/evaluation_status"
        ]
        self.assertEqual(
            status_payloads, [{"attempts": 1, "completed": 0, "failed": 1}]
        )


if __name__ == "__main__":
    unittest.main()
