from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scaldp.checkpoints import action_matching
from scaldp.trainers import action_matching as matching_trainer
from scaldp.runs.action_matching_runner import (
    ActionMatchingMjlabRunner,
)
from scripts import record_trudi_action_matching_clip as clip_worker


FAMILIES = ["stairs", "slopes", "rough", "waves"]


class ClipSnapshotTests(unittest.TestCase):
    def _trainer(self) -> SimpleNamespace:
        return SimpleNamespace(
            base=SimpleNamespace(
                actor=torch.nn.Linear(2, 2),
                actor_normalizer=torch.nn.BatchNorm1d(2),
            )
        )

    def _metadata(self) -> dict:
        return {
            "shaping_contract": {"teacher_families": list(FAMILIES)},
            "shaping_contract_sha256": "test-contract",
        }

    def test_snapshot_contains_only_clip_policy_and_contract_state(self) -> None:
        trainer = self._trainer()
        config = {"student": {"families": list(FAMILIES)}}
        with patch.object(action_matching, "validate_shaping_contract"):
            snapshot = action_matching.action_matching_clip_snapshot(
                trainer, config, self._metadata(), 123
            )

        self.assertEqual(snapshot["format"], "trudi-action-matching-clip-snapshot/v1")
        self.assertEqual(snapshot["global_transitions"], 123)
        self.assertEqual(snapshot["resolved_config"], config)
        self.assertEqual(
            snapshot["metadata"]["shaping_contract"],
            self._metadata()["shaping_contract"],
        )
        self.assertEqual(
            snapshot["actor"].keys(), trainer.base.actor.state_dict().keys()
        )
        self.assertEqual(
            snapshot["actor_normalizer"].keys(),
            trainer.base.actor_normalizer.state_dict().keys(),
        )
        self.assertNotIn("critic", snapshot)
        self.assertNotIn("storage", snapshot)
        self.assertNotIn("rng", snapshot)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            action_matching.action_matching_clip_snapshot(
                trainer, config, self._metadata(), -1
            )

    def test_worker_invocation_loads_snapshot_and_checks_step_and_families(
        self,
    ) -> None:
        config = {"student": {"families": list(FAMILIES)}}
        trainer = self._trainer()
        metadata = self._metadata()
        with patch.object(action_matching, "validate_shaping_contract"):
            snapshot = action_matching.action_matching_clip_snapshot(
                trainer, config, metadata, 123
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot_path = root / "clip.snapshot.pt"
            output = root / "clip.mp4"
            torch.save(snapshot, snapshot_path)
            args = SimpleNamespace(
                perturbed=False,
                checkpoint=str(snapshot_path),
                output=str(output),
                device="cpu",
                seconds=1.0,
                fps=30,
                expected_transitions=123,
                terrain_row=1,
                terrain_column=2,
                terrain_count=1,
                terrain_total=1,
            )

            def capture(
                loaded_trainer,
                loaded_config,
                device,
                partial,
                *,
                families,
                terrain_row,
                terrain_column,
                seconds,
                fps,
            ):
                self.assertEqual(
                    loaded_trainer.base.actor.state_dict().keys(),
                    trainer.base.actor.state_dict().keys(),
                )
                self.assertEqual(loaded_config, config)
                self.assertEqual(device, "cpu")
                self.assertEqual(families, tuple(FAMILIES))
                self.assertEqual((terrain_row, terrain_column), (1, 2))
                partial.write_bytes(b"video")

            with (
                patch.object(
                    matching_trainer,
                    "ActionMatchingTrainer",
                    side_effect=lambda *a, **k: trainer,
                ),
                patch.object(action_matching, "validate_shaping_contract"),
                patch.object(
                    clip_worker,
                    "parser",
                    return_value=SimpleNamespace(parse_args=lambda: args),
                ),
                patch.object(
                    clip_worker, "record_action_matching_clip", side_effect=capture
                ),
            ):
                clip_worker.main()

            self.assertEqual(output.read_bytes(), b"video")
            self.assertFalse(output.with_name("clip.partial.mp4").exists())

            args.expected_transitions = 124
            with (
                patch.object(
                    matching_trainer,
                    "ActionMatchingTrainer",
                    side_effect=lambda *a, **k: trainer,
                ),
                patch.object(action_matching, "validate_shaping_contract"),
                patch.object(
                    clip_worker,
                    "parser",
                    return_value=SimpleNamespace(parse_args=lambda: args),
                ),
                patch.object(
                    clip_worker, "record_action_matching_clip"
                ) as capture_mock,
            ):
                with self.assertRaisesRegex(ValueError, "transitions"):
                    clip_worker.main()
            capture_mock.assert_not_called()

    def test_runner_uses_snapshot_without_checkpoint_and_cleans_it_after_worker_failure(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
            runner.logger = SimpleNamespace(enabled=True)
            runner.trainer = SimpleNamespace(global_transitions=123)
            runner.log_dir = root
            runner.repo_root = root
            runner.config = {"student": {"families": list(FAMILIES)}}
            runner.action_contract = {}
            runner.families = tuple(FAMILIES)

            def failed_worker(checkpoint, snapshot_path):
                self.assertIsNone(checkpoint)
                self.assertTrue(snapshot_path.is_file())
                return None

            with (
                patch(
                    "scaldp.media.schedule.action_matching_metadata",
                    return_value=self._metadata(),
                ),
                patch(
                    "scaldp.media.schedule.action_matching_clip_snapshot",
                    return_value={"actor": {"w": torch.ones(1)}},
                ),
                patch.object(
                    runner, "_record_clip_from_snapshot", side_effect=failed_worker
                ),
            ):
                self.assertIsNone(runner._record_clip(None))

            self.assertFalse((root / "videos/clip_123.snapshot.pt").exists())


if __name__ == "__main__":
    unittest.main()
