from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

try:
    from scaldp.runs.launch_action_matching import parser as student_parser
    from scaldp.runs.launch_base import (
        expected_training_iterations,
        parser,
        require_complete_run,
    )
    from scaldp.runs.complete import RUN_COMPLETE_SCHEMA_V2
except (
    ImportError
) as error:  # Simulator dependencies are available in the sim container.
    raise unittest.SkipTest(
        "completion tests run in unitree-rl-mjlab:latest"
    ) from error

# The environment fields the marker records, pinned so the exact-dict assertion
# below cannot drift with the submitting shell.
PROVENANCE_ENV = {
    "SLURM_JOB_ID": "7203987",
    "SLURM_ARRAY_JOB_ID": "7203987",
    "SLURM_ARRAY_TASK_ID": "0",
    "SCALDP_WORKING_COMMIT": "aa0f912",
    "SCALDP_COMMIT": "0000000",
}


def _provenance_env() -> dict[str, str]:
    """Pinned env with the fields the marker reads but the shell may not set."""
    env = {key: value for key, value in os.environ.items() if key not in PROVENANCE_ENV}
    env.update(PROVENANCE_ENV)
    return env


class CompletionContractTests(unittest.TestCase):
    def test_complete_run_writes_v2_marker_with_progress_and_identity(self) -> None:
        config = {
            "training": {
                "total_transitions": 25,
                "rollout_steps": 4,
                "evaluation_interval_transitions": 12,
            }
        }
        self.assertEqual(expected_training_iterations(config, 3), 3)
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, _provenance_env(), clear=True),
        ):
            run_dir = Path(directory)
            final = run_dir / "model_final.pt"
            final.touch()
            prior_target = {
                "target_transitions": 12,
                "expected_iterations": 1,
                "actual_transitions": 12,
                "actual_iterations": 1,
            }
            (run_dir / "run_complete.json").write_text(
                json.dumps(
                    {
                        "schema_version": RUN_COMPLETE_SCHEMA_V2,
                        **prior_target,
                        "target_history": [prior_target],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # A full run at this cadence owes floor(25/12) = 2 evaluations; both
            # are on disk with episodes, plus one clip.
            for transitions in (12, 24):
                (run_dir / f"evaluation_{transitions}.json").write_text(
                    json.dumps({"episodes": 4}) + "\n", encoding="utf-8"
                )
            (run_dir / "videos").mkdir()
            (run_dir / "videos" / "clip_12.mp4").write_bytes(b"clip")
            runner = SimpleNamespace(
                trainer=SimpleNamespace(global_transitions=36, iteration=3),
                _stop_requested=False,
            )

            marker_path = require_complete_run(
                run_dir,
                runner,
                final,
                stop_requested=False,
                target_transitions=config["training"]["total_transitions"],
                expected_iterations=expected_training_iterations(config, 3),
                task="Unitree-G1-Stairs",
                profile="canonical_reverse_base",
                seed=7,
                algorithm="ctrudi",
                wandb_run_id="h8otkead",
                wandb_project="scaldp-trudi",
                resolved_config_sha256="a" * 64,
                config=config,
            )

            self.assertEqual(marker_path, run_dir / "run_complete.json")
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            self.assertEqual(
                marker,
                {
                    "schema_version": RUN_COMPLETE_SCHEMA_V2,
                    "task": "Unitree-G1-Stairs",
                    "profile": "canonical_reverse_base",
                    "seed": 7,
                    "target_transitions": 25,
                    "actual_transitions": 36,
                    "expected_iterations": 3,
                    "actual_iterations": 3,
                    "final_checkpoint": str(final),
                    "algorithm": "ctrudi",
                    "wandb_run_id": "h8otkead",
                    "wandb_project": "scaldp-trudi",
                    "slurm_job_id": "7203987",
                    "slurm_array_task_id": "0",
                    "source_commit": "aa0f912",
                    "resolved_config_sha256": "a" * 64,
                    "evaluations_expected": 2,
                    "evaluations_written": 2,
                    "evaluations_failed": 0,
                    "clips_written": 1,
                    "target_history": [
                        prior_target,
                        {
                            "target_transitions": 25,
                            "expected_iterations": 3,
                            "actual_transitions": 36,
                            "actual_iterations": 3,
                        },
                    ],
                },
            )
            marker_path = require_complete_run(
                run_dir,
                runner,
                final,
                stop_requested=False,
                target_transitions=config["training"]["total_transitions"],
                expected_iterations=expected_training_iterations(config, 3),
                task="Unitree-G1-Stairs",
                profile="canonical_reverse_base",
                seed=7,
                algorithm="ctrudi",
                wandb_run_id="h8otkead",
                wandb_project="scaldp-trudi",
                resolved_config_sha256="a" * 64,
                config=config,
            )
            self.assertEqual(
                json.loads(marker_path.read_text(encoding="utf-8"))["target_history"],
                marker["target_history"],
            )

    def test_incomplete_or_signal_stops_fail_without_marker(self) -> None:
        config = {
            "training": {
                "total_transitions": 25,
                "rollout_steps": 4,
                "evaluation_interval_transitions": 100,
            }
        }
        cases = (
            (12, False, "model_final.pt"),
            (25, True, "model_final.pt"),
            (25, False, "model_25.pt"),
        )
        for transitions, stopped, checkpoint_name in cases:
            with (
                self.subTest(transitions=transitions, stopped=stopped),
                TemporaryDirectory() as directory,
                patch.dict(os.environ, _provenance_env(), clear=True),
            ):
                run_dir = Path(directory)
                final = run_dir / checkpoint_name
                final.touch()
                runner = SimpleNamespace(
                    trainer=SimpleNamespace(
                        global_transitions=transitions, iteration=2
                    ),
                    _stop_requested=False,
                )
                with self.assertRaises(SystemExit) as raised:
                    require_complete_run(
                        run_dir,
                        runner,
                        final,
                        stop_requested=stopped,
                        target_transitions=25,
                        expected_iterations=2,
                        task="Unitree-G1-Stairs",
                        profile="canonical_reverse_base",
                        seed=0,
                        algorithm="ctrudi",
                        wandb_run_id=None,
                        wandb_project="scaldp-trudi",
                        resolved_config_sha256=None,
                        config=config,
                    )
                self.assertEqual(raised.exception.code, 1)
                self.assertFalse((run_dir / "run_complete.json").exists())

    def test_missing_evaluations_fail_the_gate(self) -> None:
        config = {
            "training": {
                "total_transitions": 25,
                "rollout_steps": 4,
                "evaluation_interval_transitions": 12,
            }
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, _provenance_env(), clear=True),
        ):
            run_dir = Path(directory)
            final = run_dir / "model_final.pt"
            final.touch()
            (run_dir / "evaluation_12.json").write_text(
                json.dumps({"episodes": 4}) + "\n", encoding="utf-8"
            )
            runner = SimpleNamespace(
                trainer=SimpleNamespace(global_transitions=25, iteration=3),
                _stop_requested=False,
            )
            with self.assertRaises(SystemExit) as raised:
                require_complete_run(
                    run_dir,
                    runner,
                    final,
                    stop_requested=False,
                    target_transitions=25,
                    expected_iterations=3,
                    task="Unitree-G1-Stairs",
                    profile="canonical_reverse_base",
                    seed=0,
                    algorithm="ctrudi",
                    wandb_run_id=None,
                    wandb_project="scaldp-trudi",
                    resolved_config_sha256=None,
                    config=config,
                )
            self.assertEqual(raised.exception.code, 1)
            self.assertFalse((run_dir / "run_complete.json").exists())

    def test_zero_episode_evaluations_do_not_count_as_written(self) -> None:
        config = {
            "training": {
                "total_transitions": 25,
                "rollout_steps": 4,
                "evaluation_interval_transitions": 100,
            }
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, _provenance_env(), clear=True),
        ):
            run_dir = Path(directory)
            final = run_dir / "model_final.pt"
            final.touch()
            (run_dir / "evaluation_24.json").write_text(
                json.dumps({"episodes": 0}) + "\n", encoding="utf-8"
            )
            runner = SimpleNamespace(
                trainer=SimpleNamespace(global_transitions=25, iteration=3),
                _stop_requested=False,
            )
            marker_path = require_complete_run(
                run_dir,
                runner,
                final,
                stop_requested=False,
                target_transitions=25,
                expected_iterations=2,
                task="Unitree-G1-Stairs",
                profile="canonical_reverse_base",
                seed=0,
                algorithm="ctrudi",
                wandb_run_id=None,
                wandb_project="scaldp-trudi",
                resolved_config_sha256=None,
                config=config,
            )
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        self.assertEqual(marker["evaluations_written"], 0)
        self.assertEqual(marker["evaluations_expected"], 0)

    def test_failed_evaluation_evidence_fails_the_gate(self) -> None:
        # AZ WP7 landed after WP2: a run whose evaluation attempt left a
        # failure record is not a complete run, whatever the counters say.
        config = {
            "training": {
                "total_transitions": 25,
                "rollout_steps": 4,
                "evaluation_interval_transitions": 100,
            }
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, _provenance_env(), clear=True),
        ):
            run_dir = Path(directory)
            final = run_dir / "model_final.pt"
            final.touch()
            (run_dir / "evaluation_failed_24.json").write_text(
                json.dumps({"transitions": 24, "error": "oom"}) + "\n", encoding="utf-8"
            )
            runner = SimpleNamespace(
                trainer=SimpleNamespace(global_transitions=25, iteration=3),
                _stop_requested=False,
            )
            with self.assertRaises(SystemExit) as raised:
                require_complete_run(
                    run_dir,
                    runner,
                    final,
                    stop_requested=False,
                    target_transitions=25,
                    expected_iterations=2,
                    task="Unitree-G1-Stairs",
                    profile="canonical_reverse_base",
                    seed=0,
                    algorithm="ctrudi",
                    wandb_run_id=None,
                    wandb_project="scaldp-trudi",
                    resolved_config_sha256=None,
                    config=config,
                )
            self.assertEqual(raised.exception.code, 1)
            self.assertFalse((run_dir / "run_complete.json").exists())

    def test_require_complete_is_opt_in_for_legacy_invocations(self) -> None:
        args = parser().parse_args(["Unitree-G1-Stairs", "--config", "config.yaml"])
        self.assertFalse(args.require_complete)


class StudentCompletionContractTests(unittest.TestCase):
    """The student gate mirrors the Base one: same marker, same fail-closed rule."""

    def test_complete_student_run_writes_the_v2_marker(self) -> None:
        from scaldp.runs.complete import enforce_complete_run

        config = {
            "task_id": "Unitree-G1-Rough",
            "training": {
                "total_transitions": 25,
                "rollout_steps": 4,
                "evaluation_interval_transitions": 12,
            },
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, _provenance_env(), clear=True),
        ):
            run_dir = Path(directory)
            final = run_dir / "model_final.pt"
            final.touch()
            for transitions in (12, 24):
                (run_dir / f"evaluation_{transitions}.json").write_text(
                    json.dumps({"episodes": 4}) + "\n", encoding="utf-8"
                )
            (run_dir / "videos").mkdir()
            (run_dir / "videos" / "clip_24.mp4").write_bytes(b"clip")
            runner = SimpleNamespace(
                trainer=SimpleNamespace(global_transitions=25, iteration=3),
                _stop_requested=False,
            )
            marker_path = enforce_complete_run(
                run_dir,
                config,
                runner,
                final,
                stop_requested=False,
                target_transitions=25,
                expected_iterations=expected_training_iterations(config, 4),
                task="Unitree-G1-Rough",
                profile=None,
                seed=0,
                algorithm="trudi-action-matching",
                wandb_run_id="hgnff6o5",
                wandb_project="mjlab",
                resolved_config_sha256="b" * 64,
            )
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        self.assertEqual(marker["schema_version"], RUN_COMPLETE_SCHEMA_V2)
        self.assertEqual(marker["algorithm"], "trudi-action-matching")
        self.assertIsNone(marker["profile"])
        self.assertEqual(marker["wandb_run_id"], "hgnff6o5")
        self.assertEqual(marker["evaluations_written"], 2)
        self.assertEqual(marker["clips_written"], 1)

    def test_incomplete_student_run_fails_without_marker(self) -> None:
        from scaldp.runs.complete import enforce_complete_run

        config = {
            "task_id": "Unitree-G1-Rough",
            "training": {
                "total_transitions": 25,
                "rollout_steps": 4,
                "evaluation_interval_transitions": 12,
            },
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, _provenance_env(), clear=True),
        ):
            run_dir = Path(directory)
            final = run_dir / "model_final.pt"
            final.touch()
            (run_dir / "evaluation_12.json").write_text(
                json.dumps({"episodes": 4}) + "\n", encoding="utf-8"
            )
            runner = SimpleNamespace(
                trainer=SimpleNamespace(global_transitions=25, iteration=3),
                _stop_requested=False,
            )
            with self.assertRaises(SystemExit) as raised:
                enforce_complete_run(
                    run_dir,
                    config,
                    runner,
                    final,
                    stop_requested=False,
                    target_transitions=25,
                    expected_iterations=3,
                    task="Unitree-G1-Rough",
                    profile=None,
                    seed=0,
                    algorithm="trudi-action-matching",
                    wandb_run_id=None,
                    wandb_project="mjlab",
                    resolved_config_sha256=None,
                )
            self.assertEqual(raised.exception.code, 1)
            self.assertFalse((run_dir / "run_complete.json").exists())

    def test_require_complete_is_opt_in_for_the_student_too(self) -> None:
        args = student_parser().parse_args(["--config", "config.yaml"])
        self.assertFalse(args.require_complete)
        args = student_parser().parse_args(
            ["--config", "config.yaml", "--require-complete"]
        )
        self.assertTrue(args.require_complete)


if __name__ == "__main__":
    unittest.main()
