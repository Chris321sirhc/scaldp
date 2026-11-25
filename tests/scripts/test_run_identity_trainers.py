from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scaldp.runs import identity as run_identity
from scaldp.runs.legs import ActiveLegError, finish_leg, list_legs, start_leg


def config(*, budget: int = 100, lr: float = 0.1) -> dict:
    return {"training": {"total_transitions": budget, "lr": lr}, "seed": 7}


class RunIdentityTrainerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def new_run(self, name: str = "original") -> Path:
        return self.root / name

    def prepare_and_persist(
        self, path: Path, cfg: dict, *, name: str = "original"
    ) -> dict:
        prepared = run_identity.prepare_run(path, cfg, requested_name=name)
        start_leg(
            path,
            start_transitions=prepared["start_transitions"],
            start_iterations=prepared["start_iterations"],
            target_transitions=cfg["training"]["total_transitions"],
        )
        run_identity.persist_run(prepared["identity"], path)
        finish_leg(path, ended="stopped", end_transitions=None, end_iterations=None)
        return prepared

    def test_non_budget_config_change_refuses_in_place(self):
        path = self.new_run()
        self.prepare_and_persist(path, config())
        with self.assertRaisesRegex(RuntimeError, "new warmstart"):
            run_identity.prepare_run(
                path, config(budget=200, lr=0.2), requested_name="other"
            )

    def test_budget_extension_keeps_original_name_and_records_target(self):
        path = self.new_run()
        self.prepare_and_persist(path, config())
        with patch.object(run_identity, "_progress", return_value=(40, 4)):
            (path / "model_40.pt").touch()
            extended = run_identity.prepare_run(
                path, config(budget=200), requested_name="changed-name"
            )
        self.assertTrue(extended["resume"])
        self.assertEqual(extended["run_name"], "original")
        self.assertEqual(extended["start_transitions"], 40)
        identity_path = path / "run_identity.json"
        self.assertEqual(
            json.loads(identity_path.read_text())["target_history"][-1][
                "target_transitions"
            ],
            100,
        )
        run_identity.persist_run(extended["identity"], path)
        self.assertEqual(
            json.loads(identity_path.read_text())["target_history"][-1][
                "target_transitions"
            ],
            200,
        )

    def test_auto_resume_selects_highest_numeric_checkpoint(self):
        path = self.new_run()
        self.prepare_and_persist(path, config())
        with patch.object(
            run_identity,
            "_progress",
            side_effect=lambda checkpoint: (int(checkpoint.stem[6:]), 5),
        ):
            (path / "model_20.pt").touch()
            (path / "model_80.pt").touch()
            (path / "model_final.pt").touch()
            prepared = run_identity.prepare_run(
                path, config(), requested_name="original"
            )
        self.assertEqual(prepared["checkpoint"].name, "model_80.pt")

    def test_completed_target_refuses_unchanged_or_lower_before_mutation(self):
        path = self.new_run()
        self.prepare_and_persist(path, config())
        (path / "model_100.pt").touch()
        (path / "run_complete.json").write_text(json.dumps({"target_transitions": 100}))
        identity_path = path / "run_identity.json"
        before = identity_path.read_bytes()
        with patch.object(run_identity, "_progress", return_value=(100, 10)):
            for target in (100, 90):
                with self.subTest(target=target):
                    with self.assertRaisesRegex(
                        RuntimeError, "increase training.total_transitions"
                    ):
                        run_identity.prepare_run(
                            path, config(budget=target), requested_name="original"
                        )
                    self.assertEqual(identity_path.read_bytes(), before)
            self.assertEqual(
                run_identity.prepare_run(
                    path, config(budget=200), requested_name="original"
                )["start_transitions"],
                100,
            )

    def test_active_leg_cannot_change_any_existing_artifact(self):
        path = self.new_run()
        self.prepare_and_persist(path, config())
        (path / "model_40.pt").touch()
        for filename in ("resolved_config.yaml", "provenance.json"):
            (path / filename).write_bytes(b"old bytes\n")
        start_leg(
            path, start_transitions=40, start_iterations=4, target_transitions=200
        )
        names = ("resolved_config.yaml", "provenance.json", "run_identity.json")
        before = {name: (path / name).read_bytes() for name in names}
        with patch.object(run_identity, "_progress", return_value=(40, 4)):
            prepared = run_identity.prepare_run(
                path, config(budget=200), requested_name="original"
            )
        with self.assertRaises(ActiveLegError):
            start_leg(
                path,
                start_transitions=prepared["start_transitions"],
                start_iterations=prepared["start_iterations"],
                target_transitions=200,
            )
        self.assertEqual({name: (path / name).read_bytes() for name in names}, before)
        finish_leg(path, ended="failed", end_transitions=None, end_iterations=None)

    def test_both_trainers_reserve_before_wandb_and_artifact_writes(self):
        scripts = Path(__file__).resolve().parents[2] / "src/scaldp/runs"
        for script in ("launch_base.py", "launch_action_matching.py"):
            with self.subTest(script=script):
                tree = ast.parse((scripts / script).read_text())
                main = next(
                    node
                    for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "main"
                )
                calls = [
                    (node.func.id, node.lineno)
                    for node in ast.walk(main)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                ]
                reserved = next(line for name, line in calls if name == "start_leg")
                self.assertLess(
                    reserved,
                    next(line for name, line in calls if name == "persist_run"),
                )
                logger_call = next(
                    node
                    for node in ast.walk(main)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "RunSession"
                    and node.func.attr == "open"
                )
                self.assertLess(reserved, logger_call.lineno)
                start_call = next(
                    node
                    for node in ast.walk(main)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "start_leg"
                )
                log_keyword = next(
                    keyword
                    for keyword in start_call.keywords
                    if keyword.arg == "slurm_log_path"
                )
                self.assertIsInstance(log_keyword.value, ast.Call)
                self.assertEqual(log_keyword.value.func.id, "slurm_log_path")

    def test_new_directory_must_match_name_and_legacy_keeps_path(self):
        with self.assertRaisesRegex(RuntimeError, "basename"):
            run_identity.prepare_run(
                self.root / "timestamp_s7", config(), requested_name="section-4-name"
            )
        path = self.root / "timestamp_s7"
        path.mkdir()
        (path / "resolved_config.yaml").write_text(
            "training:\n  total_transitions: 100\n  lr: 0.1\nseed: 7\n"
        )
        (path / "model_40.pt").touch()
        with patch.object(run_identity, "_progress", return_value=(40, 4)):
            prepared = run_identity.prepare_run(
                path, config(budget=200), requested_name="legacy-name"
            )
        self.assertEqual(prepared["run_name"], "legacy-name")
        self.assertEqual(path.name, "timestamp_s7")

    def test_foreign_resume_final_only_and_missing_completion_refuse(self):
        path = self.new_run()
        self.prepare_and_persist(path, config())
        other = self.root / "other"
        other.mkdir()
        (other / "model_40.pt").touch()
        with self.assertRaisesRegex(RuntimeError, "inside --run-dir"):
            run_identity.prepare_run(
                path,
                config(),
                requested_name="original",
                explicit_resume=str(other / "model_40.pt"),
            )
        (path / "model_final.pt").touch()
        with self.assertRaisesRegex(RuntimeError, "no numbered"):
            run_identity.prepare_run(path, config(), requested_name="original")
        (path / "model_100.pt").touch()
        with patch.object(run_identity, "_progress", return_value=(100, 10)):
            with self.assertRaisesRegex(RuntimeError, "completion evidence"):
                run_identity.prepare_run(
                    path, config(budget=200), requested_name="original"
                )

    def test_leg_close_records_both_units_and_failed_status(self):
        with patch.dict(
            "os.environ",
            {
                "SLURM_JOB_ID": "123",
                "RUN_SITE": "kit",
                "SCALDP_WORKING_COMMIT": "abc123",
            },
        ):
            start_leg(
                self.root,
                start_transitions=10,
                start_iterations=1,
                target_transitions=100,
                target_iterations=10,
            )
            finish_leg(
                self.root,
                ended="failed",
                end_transitions=20,
                end_iterations=2,
                slurm_log="slurm-123.out",
            )
        row = list_legs(self.root)[0]
        self.assertEqual(row["ended"], "failed")
        self.assertEqual((row["start_transitions"], row["end_transitions"]), (10, 20))
        self.assertEqual((row["start_iterations"], row["end_iterations"]), (1, 2))
        self.assertEqual((row["job_id"], row["site"]), ("123", "kit"))
        self.assertEqual(
            (row["source_commit"], row["slurm_log_path"]), ("abc123", "slurm-123.out")
        )


if __name__ == "__main__":
    unittest.main()
