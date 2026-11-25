from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scaldp.runs.telemetry import RunLogger, run_provenance, write_provenance


class FakeLogger:
    """Captures note() payloads the way RunLogger routes them into the config."""

    def __init__(self) -> None:
        self.notes: dict[str, dict] = {}

    def note(self, name: str, payload: dict) -> None:
        self.notes[name] = payload


class RunProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._environ_patches: dict[str, str | None] = {}

    def tearDown(self) -> None:
        for key, value in self._environ_patches.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def patch_env(self, values: dict[str, str | None]) -> None:
        for key, value in values.items():
            self._environ_patches[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_environment_values_are_recorded_and_missing_ones_stay_null(self) -> None:
        self.patch_env(
            {
                "SCALDP_WORKING_COMMIT": "abc1234",
                "SCALDP_COMMIT": "def5678",
                "SLURM_JOB_ID": "7203987",
                "SLURM_ARRAY_JOB_ID": "7203987",
                "SLURM_ARRAY_TASK_ID": "0",
                "RUN_SITE": "kit",
                "RUN_CAMPAIGN": "he28",
                "CAMPAIGN": None,
            }
        )
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            config_path = run_dir / "resolved_config.yaml"
            config_path.write_text("task_id: Unitree-G1-Stairs\n", encoding="utf-8")
            provenance = run_provenance(
                run_dir, config_path, entry_point="this-test.py"
            )
        self.assertEqual(provenance["source_commit"], "abc1234")
        self.assertEqual(provenance["slurm_job_id"], "7203987")
        self.assertEqual(provenance["slurm_array_job_id"], "7203987")
        self.assertEqual(provenance["slurm_array_task_id"], "0")
        self.assertEqual(provenance["site"], "kit")
        self.assertEqual(provenance["campaign"], "he28")
        self.assertEqual(provenance["entry_point"], "this-test.py")

    def test_missing_environment_values_are_null_never_invented(self) -> None:
        self.patch_env(
            {
                "SCALDP_WORKING_COMMIT": None,
                "SCALDP_COMMIT": None,
                "SLURM_JOB_ID": None,
                "SLURM_ARRAY_JOB_ID": None,
                "SLURM_ARRAY_TASK_ID": None,
                "RUN_SITE": None,
                "RUN_CAMPAIGN": None,
                "CAMPAIGN": None,
            }
        )
        with TemporaryDirectory() as directory:
            provenance = run_provenance(
                Path(directory), None, entry_point="this-test.py"
            )
        for field in (
            "source_commit",
            "slurm_job_id",
            "slurm_array_job_id",
            "slurm_array_task_id",
            "site",
            "campaign",
        ):
            self.assertIsNone(provenance[field], field)

    def test_working_commit_wins_over_commit(self) -> None:
        self.patch_env({"SCALDP_WORKING_COMMIT": "work", "SCALDP_COMMIT": "base"})
        with TemporaryDirectory() as directory:
            provenance = run_provenance(
                Path(directory), None, entry_point="this-test.py"
            )
        self.assertEqual(provenance["source_commit"], "work")

    def test_campaign_falls_back_to_campaign_var(self) -> None:
        self.patch_env({"RUN_CAMPAIGN": None, "CAMPAIGN": "he28"})
        with TemporaryDirectory() as directory:
            provenance = run_provenance(
                Path(directory), None, entry_point="this-test.py"
            )
        self.assertEqual(provenance["campaign"], "he28")

    def test_config_hash_is_the_file_sha256(self) -> None:
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            config_path = run_dir / "resolved_config.yaml"
            config_path.write_bytes(b"task_id: Unitree-G1-Stairs\n")
            provenance = run_provenance(run_dir, config_path)
            expected = hashlib.sha256(config_path.read_bytes()).hexdigest()
        self.assertEqual(provenance["resolved_config_sha256"], expected)

    def test_dict_config_hashes_canonical_json(self) -> None:
        resolved = {"task_id": "Unitree-G1-Stairs", "seed": 0}
        with TemporaryDirectory() as directory:
            provenance = run_provenance(
                Path(directory), None, resolved_config=resolved, entry_point="t.py"
            )
            expected = hashlib.sha256(
                json.dumps(resolved, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
        self.assertEqual(provenance["resolved_config_sha256"], expected)

    def test_note_and_file_carry_the_same_object(self) -> None:
        logger = FakeLogger()
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            provenance = run_provenance(run_dir, None, entry_point="this-test.py")
            logger.note("provenance", provenance)
            written = write_provenance(run_dir / "provenance.json", provenance)
            on_disk = json.loads(written.read_text(encoding="utf-8"))
        self.assertEqual(logger.notes["provenance"], on_disk)
        self.assertEqual(on_disk["run_dir"], str(run_dir))

    def test_disabled_logger_still_leaves_the_file(self) -> None:
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            logger = RunLogger(
                False, project="p", run_name="n", config={}, log_root=run_dir
            )
            logger.note("provenance", {"source_commit": None})
            provenance = run_provenance(run_dir, None, entry_point="this-test.py")
            write_provenance(run_dir / "provenance.json", provenance)
            self.assertTrue((run_dir / "provenance.json").is_file())


if __name__ == "__main__":
    unittest.main()
