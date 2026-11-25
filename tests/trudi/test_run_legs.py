from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast
from unittest.mock import patch

from scaldp.runs.legs import (
    ActiveLegError,
    InconsistentLegError,
    NoPendingLegError,
    finish_leg,
    list_legs,
    recover_pending_leg,
    start_leg,
)


class RunLegTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = TemporaryDirectory()
        self.run_dir = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_terminal_record_has_identity_and_units_and_is_ordered(self) -> None:
        first = start_leg(
            self.run_dir,
            start_transitions=0,
            start_iterations=0,
            target_transitions=100,
            target_iterations=10,
            job_id="1234",
            array_task_id="2",
            site="kit",
            source_commit="abc123",
        )
        self.assertEqual(first["leg"], 1)
        self.assertEqual(first["schema_version"], 1)
        self.assertFalse((self.run_dir / "legs.jsonl").exists())
        finished = finish_leg(
            self.run_dir,
            ended="complete",
            end_transitions=100,
            end_iterations=10,
            slurm_log="slurm-1234_2.out",
        )
        self.assertEqual(finished["ended"], "complete")
        second = start_leg(
            self.run_dir,
            start_transitions=100,
            start_iterations=10,
            target_transitions=None,
            target_iterations=None,
        )
        finish_leg(
            self.run_dir,
            ended="stopped",
            end_transitions=None,
            end_iterations=None,
        )
        rows = list_legs(self.run_dir)
        self.assertEqual([row["leg"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["job_id"], "1234")
        self.assertEqual(rows[0]["array_task_id"], "2")
        self.assertEqual(rows[0]["site"], "kit")
        self.assertEqual(rows[0]["source_commit"], "abc123")
        self.assertEqual(rows[0]["target_transitions"], 100)
        self.assertEqual(rows[0]["start_transitions"], 0)
        self.assertEqual(rows[0]["end_transitions"], 100)
        self.assertEqual(rows[0]["start_iterations"], 0)
        self.assertEqual(rows[0]["end_iterations"], 10)
        self.assertEqual(rows[0]["slurm_log_path"], "slurm-1234_2.out")
        self.assertEqual(rows[0]["schema_version"], 1)
        self.assertIsNone(second["target_transitions"])
        self.assertIsNone(rows[1]["slurm_log_path"])
        for row in rows:
            self.assertIn("start_transitions", row)
            self.assertIn("end_transitions", row)
            self.assertIn("start_iterations", row)
            self.assertIn("end_iterations", row)

    def test_competing_start_rejected_while_owner_is_alive(self) -> None:
        start_leg(self.run_dir, start_transitions=0, start_iterations=0)
        with self.assertRaises(ActiveLegError):
            start_leg(self.run_dir, start_transitions=0, start_iterations=0)
        self.assertEqual(list_legs(self.run_dir), [])

    def test_stale_pending_recovers_once_without_inventing_end_values(self) -> None:
        start_leg(
            self.run_dir,
            start_transitions=17,
            start_iterations=3,
            target_transitions=100,
            target_iterations=20,
            slurm_log_path="/logs/slurm-123.out",
        )
        pending_path = self.run_dir / "leg_pending.json"
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        pending["owner_pid"] = 2**30  # guaranteed absent on this test host
        pending_path.write_text(json.dumps(pending), encoding="utf-8")

        recovered = recover_pending_leg(self.run_dir)
        assert recovered is not None
        self.assertEqual(recovered["ended"], "failed")
        self.assertEqual(recovered["start_transitions"], 17)
        self.assertEqual(recovered["start_iterations"], 3)
        self.assertIsNone(recovered["end_transitions"])
        self.assertIsNone(recovered["end_iterations"])
        self.assertEqual(recovered["slurm_log_path"], "/logs/slurm-123.out")
        self.assertFalse(pending_path.exists())
        self.assertIsNone(recover_pending_leg(self.run_dir))
        rows = list_legs(self.run_dir)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["leg"], 1)
        self.assertEqual(rows[0]["schema_version"], 1)
        self.assertEqual(rows[0]["slurm_log_path"], "/logs/slurm-123.out")

    def test_normal_finish_preserves_start_log_path_when_not_overridden(self) -> None:
        start_leg(
            self.run_dir,
            start_transitions=0,
            start_iterations=0,
            slurm_log_path="/logs/slurm-456.out",
        )
        finished = finish_leg(
            self.run_dir,
            ended="complete",
            end_transitions=100,
            end_iterations=10,
        )
        self.assertEqual(finished["schema_version"], 1)
        self.assertEqual(finished["slurm_log_path"], "/logs/slurm-456.out")
        self.assertEqual(list_legs(self.run_dir), [finished])

    def test_finish_rejects_a_different_log_path_than_the_pending_leg(self) -> None:
        start_leg(
            self.run_dir,
            start_transitions=0,
            start_iterations=0,
            slurm_log_path="/logs/slurm-original.out",
        )
        with self.assertRaises(InconsistentLegError):
            finish_leg(
                self.run_dir,
                ended="failed",
                end_transitions=None,
                end_iterations=None,
                slurm_log="/logs/slurm-other.out",
            )
        pending = json.loads((self.run_dir / "leg_pending.json").read_text())
        self.assertEqual(pending["slurm_log_path"], "/logs/slurm-original.out")

    def test_recovery_append_is_idempotent_if_crash_happened_after_append(self) -> None:
        start_leg(self.run_dir, start_transitions=5, start_iterations=1)
        pending_path = self.run_dir / "leg_pending.json"
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        pending["owner_pid"] = 2**30
        pending_path.write_text(json.dumps(pending), encoding="utf-8")
        first = recover_pending_leg(self.run_dir)
        pending_path.write_text(json.dumps(pending), encoding="utf-8")
        repeated = recover_pending_leg(self.run_dir)
        assert first is not None
        assert repeated is not None
        self.assertEqual(first, repeated)
        self.assertEqual(len(list_legs(self.run_dir)), 1)

    def test_unverified_cross_host_owner_is_preserved_until_confirmed(self) -> None:
        with patch.dict(os.environ, {"SLURM_JOB_ID": "old-job"}):
            start_leg(
                self.run_dir,
                start_transitions=12,
                start_iterations=4,
                job_id="old-job",
                site="kit",
                source_commit="commit-old",
            )
        pending_path = self.run_dir / "leg_pending.json"
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        pending["owner_pid"] = os.getpid()
        pending_path.write_text(json.dumps(pending), encoding="utf-8")

        # A changed Slurm job ID does not prove that a same-host PID died.
        with patch.dict(os.environ, {"SLURM_JOB_ID": "new-job"}):
            with self.assertRaises(ActiveLegError):
                recover_pending_leg(self.run_dir)
        self.assertTrue(pending_path.exists())
        self.assertEqual(list_legs(self.run_dir), [])

        pending["owner_host"] = "another-compute-node"
        pending_path.write_text(json.dumps(pending), encoding="utf-8")

        with patch.dict(os.environ, {"SLURM_JOB_ID": "new-job"}):
            with self.assertRaises(ActiveLegError):
                recover_pending_leg(self.run_dir)
        self.assertTrue(pending_path.exists())
        self.assertEqual(list_legs(self.run_dir), [])

        # Human/operator confirmation is the explicit cross-host recovery path.
        with patch.dict(os.environ, {"SLURM_JOB_ID": "new-job"}):
            recovered = recover_pending_leg(self.run_dir, confirm_owner_terminated=True)
        assert recovered is not None
        self.assertEqual(recovered["ended"], "failed")
        self.assertEqual(recovered["source_commit"], "commit-old")
        self.assertEqual(recovered["site"], "kit")
        self.assertIsNone(recovered["end_transitions"])
        self.assertIsNone(recovered["end_iterations"])
        self.assertIsNone(recovered["slurm_log_path"])

    def test_divergent_duplicate_leg_record_is_rejected(self) -> None:
        start_leg(
            self.run_dir,
            start_transitions=5,
            start_iterations=1,
            site="kit",
            source_commit="original",
        )
        pending_path = self.run_dir / "leg_pending.json"
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
        pending["owner_pid"] = 2**30
        pending_path.write_text(json.dumps(pending), encoding="utf-8")
        recover_pending_leg(self.run_dir)

        pending["site"] = "changed"
        pending_path.write_text(json.dumps(pending), encoding="utf-8")
        with self.assertRaises(InconsistentLegError):
            recover_pending_leg(self.run_dir)
        self.assertTrue(pending_path.exists())

    def test_finish_requires_a_pending_leg_and_rejects_unknown_state(self) -> None:
        with self.assertRaises(NoPendingLegError):
            finish_leg(
                self.run_dir,
                ended="complete",
                end_transitions=None,
                end_iterations=None,
            )
        start_leg(self.run_dir, start_transitions=None, start_iterations=None)
        with self.assertRaises(ValueError):
            finish_leg(
                self.run_dir,
                ended=cast(Literal["complete", "stopped", "failed"], "unknown"),
                end_transitions=None,
                end_iterations=None,
            )
        self.assertTrue((self.run_dir / "leg_pending.json").exists())


if __name__ == "__main__":
    unittest.main()
