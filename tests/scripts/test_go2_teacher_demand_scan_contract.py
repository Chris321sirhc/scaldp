"""A 388-input scan teacher must use its selected manifest and exact task gate."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts import go2_teacher_demand as demand


class ScanTeacherDemandContractTests(unittest.TestCase):
    def test_fwdscan_requires_explicit_manifest_and_overlay_before_env_import(self):
        with self.assertRaises(SystemExit):
            demand.main(
                [
                    "--task",
                    "Unitree-Go2-Stairs-G1Cmd-FwdScan",
                    "--condition",
                    "play_headline",
                    "--output",
                    "unused.json",
                ]
            )

    def test_selected_manifest_uses_declared_width_and_checkpoint_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            checkpoint.write_bytes(b"checkpoint fixture")
            task = "Unitree-Go2-Stairs-G1Cmd-FwdScan"
            record = SimpleNamespace(
                task_id=task,
                normalizer_epsilon=0.01,
                sha256=demand.sha256(checkpoint),
                resolve=lambda root: checkpoint,
            )
            with (
                patch.object(
                    demand, "load_teacher_records", return_value={"stairs": record}
                ) as records,
                patch(
                    "scaldp.supervision.ppo.load_ppo_teacher", return_value="teacher"
                ) as loader,
            ):
                result = demand._load_teacher(
                    "cpu",
                    "stairs",
                    manifest=Path("selected.json"),
                    expected_contract=(388, 12),
                    expected_task=task,
                )
            records.assert_called_once_with(
                Path("selected.json"), require_all_families=False
            )
            loader.assert_called_once_with(
                checkpoint, device="cpu", expected_contract=(388, 12),
                normalizer_epsilon=0.01,
            )
            self.assertEqual(result[0], "teacher")

    def test_wrong_task_rejected_before_loading_teacher(self):
        record = SimpleNamespace(task_id="Unitree-Go2-Stairs-G1Cmd")
        with patch.object(
            demand, "load_teacher_records", return_value={"stairs": record}
        ):
            with self.assertRaisesRegex(SystemExit, "teacher task mismatch"):
                demand._load_teacher(
                    "cpu",
                    "stairs",
                    manifest=Path("selected.json"),
                    expected_contract=(388, 12),
                    expected_task="new-task",
                )


if __name__ == "__main__":
    unittest.main()
