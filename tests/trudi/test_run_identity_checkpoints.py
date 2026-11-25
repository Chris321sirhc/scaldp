"""Checkpoint lifecycle contracts independent of simulator construction."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scaldp.runs.complete import enforce_complete_run, write_completion_marker

try:
    import torch
    from scaldp.checkpoints.io import (
        load_checkpoint,
        publish_final_checkpoint,
        save_numbered_checkpoint,
    )
except ImportError:
    torch = None


class MarkerTests(unittest.TestCase):
    def test_extension_keeps_targets_and_both_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = {
                "schema_version": "trudi-run-complete/v2",
                "target_transitions": 100,
                "expected_iterations": 10,
                "actual_transitions": 100,
                "actual_iterations": 10,
            }
            write_completion_marker(root, first)
            second = dict(
                first,
                target_transitions=200,
                expected_iterations=20,
                actual_transitions=200,
                actual_iterations=20,
            )
            write_completion_marker(root, second)
            marker = json.loads((root / "run_complete.json").read_text())
            self.assertEqual(
                marker["target_history"],
                [
                    {
                        "target_transitions": 100,
                        "expected_iterations": 10,
                        "actual_transitions": 100,
                        "actual_iterations": 10,
                    },
                    {
                        "target_transitions": 200,
                        "expected_iterations": 20,
                        "actual_transitions": 200,
                        "actual_iterations": 20,
                    },
                ],
            )
            self.assertEqual(
                (marker["actual_transitions"], marker["actual_iterations"]), (200, 20)
            )

    def test_completion_gate_uses_transitions_not_iterations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "training": {
                    "total_transitions": 100,
                    "evaluation_interval_transitions": 0,
                }
            }
            runner = SimpleNamespace(
                trainer=SimpleNamespace(global_transitions=100, iteration=2),
                _stop_requested=False,
            )
            final = root / "model_final.pt"
            args = dict(
                stop_requested=False,
                target_transitions=100,
                expected_iterations=10,
                task="task",
                profile=None,
                seed=1,
                algorithm="trudi-base",
                wandb_run_id=None,
                wandb_project="project",
                resolved_config_sha256=None,
            )
            enforce_complete_run(root, config, runner, final, **args)
            marker = json.loads((root / "run_complete.json").read_text())
            self.assertEqual(marker["actual_iterations"], 2)
            runner.trainer.global_transitions = 99
            with self.assertRaises(SystemExit):
                enforce_complete_run(root, config, runner, final, **args)


@unittest.skipIf(torch is None, "torch unavailable on host; run in sim container")
class NumberedCheckpointTests(unittest.TestCase):
    def test_immutable_numbered_and_final_is_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_100.pt"
            original = {
                "actor": torch.tensor([1]),
                "storage": {"cursor": 0},
                "actor_optimizer": {"step": 3},
                "rng": {"torch": torch.get_rng_state()},
            }
            save_numbered_checkpoint(path, original)
            with self.assertRaises(FileExistsError):
                save_numbered_checkpoint(path, {"actor": torch.tensor([2])})
            final = publish_final_checkpoint(path)
            self.assertEqual(final.read_bytes(), path.read_bytes())
            self.assertNotEqual(final.stat().st_ino, path.stat().st_ino)
            later = Path(directory) / "model_200.pt"
            save_numbered_checkpoint(
                later, {"actor": torch.tensor([3]), "storage": {"cursor": 0}}
            )
            publish_final_checkpoint(later)
            self.assertEqual(final.read_bytes(), later.read_bytes())
            self.assertEqual(load_checkpoint(path)["actor"].item(), 1)

    def test_slim_storage_and_legacy_load(self):
        from scaldp.trainers.storage.rollout import RolloutStorage

        storage = RolloutStorage(2, 2, 3, 3, 1, "cpu")
        legacy = storage.state_dict()
        storage.load_checkpoint_state_dict(legacy)
        self.assertEqual(storage.checkpoint_state_dict(), {"cursor": 0})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_4.pt"
            save_numbered_checkpoint(path, {"storage": storage.checkpoint_state_dict()})
            self.assertEqual(set(load_checkpoint(path)["storage"]), {"cursor"})

    def test_both_runners_save_on_stop_and_only_complete_at_target(self):
        from scaldp.runs.runner import CTrudiMjlabRunner
        from scaldp.runs.action_matching_runner import (
            ActionMatchingMjlabRunner,
        )

        for runner_type in (CTrudiMjlabRunner, ActionMatchingMjlabRunner):
            for transitions, stopped, expected_name in (
                (0, True, "model_0.pt"),
                (40, False, "model_40.pt"),
                (100, False, "model_final.pt"),
            ):
                with self.subTest(
                    runner=runner_type.__name__,
                    transitions=transitions,
                    stopped=stopped,
                ):
                    with tempfile.TemporaryDirectory() as directory:
                        root = Path(directory)
                        runner = object.__new__(runner_type)
                        runner.log_dir = root
                        runner.trainer = SimpleNamespace(
                            global_transitions=transitions, iteration=4
                        )
                        runner.config = {
                            "training": {
                                "total_transitions": 100,
                                "checkpoint_interval_transitions": 20,
                                "evaluation_interval_transitions": 20,
                            }
                        }
                        runner._stop_requested = stopped
                        runner.stairs_slice = {"enabled": False}
                        runner.close = lambda: None
                        saved = []

                        def save(name=None):
                            path = root / (
                                name or f"model_{runner.trainer.global_transitions}.pt"
                            )
                            path.write_bytes(b"checkpoint")
                            saved.append(path)
                            return path

                        runner.save = save
                        result = runner.train(max_iterations=4)
                        self.assertEqual(result.name, expected_name)
                        self.assertEqual(saved, [root / f"model_{transitions}.pt"])
                        self.assertEqual(
                            (root / "model_final.pt").exists(), transitions == 100
                        )

    def test_both_runners_reuse_valid_checkpoint_when_stopped_immediately_after_load(
        self,
    ):
        from scaldp.supervision.action_matching_config import (
            ACTION_MATCHING_MODE,
            ACTION_MATCHING_OBJECTIVE,
        )
        from scaldp.runs.runner import CTrudiMjlabRunner
        from scaldp.runs.action_matching_runner import (
            ActionMatchingMjlabRunner,
        )

        for runner_type in (CTrudiMjlabRunner, ActionMatchingMjlabRunner):
            with (
                self.subTest(runner=runner_type.__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                runner = object.__new__(runner_type)
                runner.log_dir = root
                runner.config = {
                    "task_id": "task",
                    "training": {
                        "total_transitions": 100,
                        "checkpoint_interval_transitions": 20,
                        "evaluation_interval_transitions": 20,
                    },
                }
                policy_state = {"weight": torch.tensor([3.0])}
                runner.trainer = SimpleNamespace(
                    global_transitions=40,
                    iteration=2,
                    PROFILE_NAME="test-profile",
                    actor=SimpleNamespace(state_dict=lambda: policy_state),
                    critic=SimpleNamespace(state_dict=lambda: policy_state),
                )
                runner._stop_requested = True
                runner.close = lambda: None
                runner.save = lambda: self.fail(
                    "must reuse the checkpoint loaded at startup"
                )
                payload = {
                    "actor": policy_state,
                    "critic": policy_state,
                    "storage": {},
                    "rng": {},
                    "global_transitions": 40,
                    "iteration": 2,
                    "metadata": {"task_id": "task"},
                    "profile": "test-profile",
                }
                if runner_type is ActionMatchingMjlabRunner:
                    runner.stairs_slice = {"enabled": False}
                    payload["training_mode"] = ACTION_MATCHING_MODE
                    payload["objective"] = ACTION_MATCHING_OBJECTIVE
                    payload["metadata"].update(
                        training_mode=ACTION_MATCHING_MODE,
                        objective=ACTION_MATCHING_OBJECTIVE,
                    )
                path = root / "model_40.pt"
                save_numbered_checkpoint(path, payload)
                original_bytes = path.read_bytes()

                result = runner.train()

                self.assertEqual(result, path)
                self.assertEqual(path.read_bytes(), original_bytes)

    def test_both_runners_refuse_to_reuse_checkpoint_with_wrong_payload(self):
        from scaldp.supervision.action_matching_config import (
            ACTION_MATCHING_MODE,
            ACTION_MATCHING_OBJECTIVE,
        )
        from scaldp.runs.runner import CTrudiMjlabRunner
        from scaldp.runs.action_matching_runner import (
            ActionMatchingMjlabRunner,
        )

        for runner_type in (CTrudiMjlabRunner, ActionMatchingMjlabRunner):
            with (
                self.subTest(runner=runner_type.__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                runner = object.__new__(runner_type)
                runner.log_dir = root
                runner.config = {
                    "task_id": "task",
                    "training": {
                        "total_transitions": 100,
                        "checkpoint_interval_transitions": 20,
                        "evaluation_interval_transitions": 20,
                    },
                }
                policy_state = {"weight": torch.tensor([3.0])}
                stale_policy_state = {"weight": torch.tensor([99.0])}
                runner.trainer = SimpleNamespace(
                    global_transitions=40,
                    iteration=2,
                    PROFILE_NAME="test-profile",
                    actor=SimpleNamespace(state_dict=lambda: policy_state),
                    critic=SimpleNamespace(state_dict=lambda: policy_state),
                )
                runner._stop_requested = True
                runner.close = lambda: None
                if runner_type is ActionMatchingMjlabRunner:
                    runner.stairs_slice = {"enabled": False}
                path = root / "model_40.pt"
                payload = {
                    "actor": stale_policy_state,
                    "critic": stale_policy_state,
                    "storage": {},
                    "rng": {},
                    "global_transitions": 40,
                    "iteration": 2,
                    "metadata": {"task_id": "task"},
                    "profile": "test-profile",
                }
                if runner_type is ActionMatchingMjlabRunner:
                    payload["training_mode"] = ACTION_MATCHING_MODE
                    payload["objective"] = ACTION_MATCHING_OBJECTIVE
                    payload["metadata"].update(
                        training_mode=ACTION_MATCHING_MODE,
                        objective=ACTION_MATCHING_OBJECTIVE,
                    )
                save_numbered_checkpoint(path, payload)
                runner.save = lambda: save_numbered_checkpoint(path, {"new": True})

                with self.assertRaises(FileExistsError):
                    runner.train()


if __name__ == "__main__":
    unittest.main()
