"""T32: a resume under a different action-bounds box warns legibly and continues.

The box is deliberately registered on the actor with ``persistent=False``, so a
resume always runs under the box the current config resolves. These tests pin the
three behaviours Chris decided on (warn, never refuse): a mismatch names both boxes
and the one in force; a pre-W-0g payload with no recorded box says so instead of
claiming a match; a match stays silent.
"""

from __future__ import annotations

import copy
import unittest
import warnings as warnings_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.trainers.base.reverse import (
    ReverseBaseTrainer as CTrudiTrainer,
)
from scaldp.config import load_config
from scaldp.runs.telemetry import RunLogger

ROOT = Path(__file__).resolve().parents[2]


def _config(action_bounds=None) -> dict:
    config = load_config(ROOT / "configs/trudi/stairs.yaml")
    config["network"].update(
        actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4
    )
    config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
    if action_bounds is None:
        config["diffusion"].pop("action_bounds", None)
    else:
        config["diffusion"]["action_bounds"] = action_bounds
    return config


def _trained_payload(action_bounds) -> dict:
    torch.manual_seed(0)
    trainer = CTrudiTrainer(_config(action_bounds), 1, "cpu")
    trainer.add_transition(
        torch.zeros(1, 285),
        torch.zeros(1, 300),
        torch.zeros(1, 285),
        torch.zeros(1, 300),
        torch.zeros(1, 29),
        torch.tensor([1.0]),
        terminated=torch.tensor([False]),
        truncated=torch.tensor([False]),
        value=torch.zeros(1),
        bootstrap_value=torch.zeros(1),
        episode_length=torch.zeros(1, dtype=torch.long),
    )
    trainer.update()
    return trainer.checkpoint_payload()


def _load(payload: dict):
    warnings = []
    torch.manual_seed(1)
    trainer = CTrudiTrainer(_config(), 1, "cpu")  # identity box, the current config
    with warnings_module.catch_warnings(record=True) as caught:
        warnings_module.simplefilter("always")
        trainer.load_checkpoint_payload(copy.deepcopy(payload), restore_rng=False)
    warnings = [str(item.message) for item in caught]
    return trainer, warnings


class ActionBoundsResumeWarningTests(unittest.TestCase):
    def test_mismatch_warns_names_both_boxes_and_continues(self) -> None:
        payload = _trained_payload(action_bounds=2.0)
        trainer, messages = _load(payload)
        mismatch = [m for m in messages if "ACTION-BOUNDS MISMATCH" in m]
        self.assertEqual(len(mismatch), 1)
        self.assertIn("2", mismatch[0])
        self.assertIn("1", mismatch[0])
        self.assertIn("in force", mismatch[0])
        self.assertIn("T32", mismatch[0])
        note = trainer.action_bounds_note
        self.assertEqual(note["status"], "mismatch")
        # The warning replaces silence; the resume itself proceeds under the
        # current config's box, and the weights are restored regardless.
        self.assertEqual(float(trainer.actor.action_bounds.scalar), 1.0)
        state = trainer.actor.state_dict()
        self.assertEqual(sorted(state), sorted(payload["actor"]))
        self.assertTrue(
            all(
                torch.equal(state[key], value)
                for key, value in payload["actor"].items()
            )
        )

    def test_unrecorded_box_says_so_instead_of_claiming_a_match(self) -> None:
        payload = _trained_payload(action_bounds=2.0)
        payload.pop("action_bounds")
        payload["resolved_config"]["diffusion"].pop("action_bounds", None)
        trainer, messages = _load(payload)
        unrecorded = [m for m in messages if "RECORDS NO ACTION-BOUNDS BOX" in m]
        self.assertEqual(len(unrecorded), 1)
        self.assertIn("unknown", unrecorded[0])
        self.assertEqual(trainer.action_bounds_note["status"], "unrecorded")

    def test_matching_boxes_stay_silent(self) -> None:
        payload = _trained_payload(action_bounds=1.0)
        _, messages = _load(payload)
        self.assertNotIn("ACTION-BOUNDS MISMATCH", " ".join(messages))
        self.assertNotIn("RECORDS NO ACTION-BOUNDS BOX", " ".join(messages))

    def test_per_joint_box_mismatch_is_named_as_per_joint(self) -> None:
        # Varying c stays a mapping; resolve_action_bounds collapses a constant-c
        # vector to the uniform scalar form by design.
        per_joint = {"b": [0.0] * 29, "c": [0.5] * 15 + [0.6] * 14}
        payload = _trained_payload(action_bounds=per_joint)
        trainer, messages = _load(payload)
        mismatch = [m for m in messages if "ACTION-BOUNDS MISMATCH" in m]
        self.assertEqual(len(mismatch), 1)
        self.assertIn("per-joint", mismatch[0])
        self.assertEqual(trainer.action_bounds_note["status"], "mismatch")


class NoteMetadataTests(unittest.TestCase):
    def test_note_lands_in_the_wandb_config_panel(self) -> None:
        logger = object.__new__(RunLogger)
        logger.enabled = True
        updates = []

        class _FakeConfig:
            def update(self, payload, allow_val_change=False):
                updates.append((dict(payload), allow_val_change))

        logger.run = SimpleNamespace(config=_FakeConfig())
        logger.note("action_bounds_resume", {"status": "mismatch"})
        self.assertEqual(
            updates[0][0], {"action_bounds_resume": {"status": "mismatch"}}
        )
        self.assertTrue(updates[0][1])

    def test_note_is_inert_without_a_run(self) -> None:
        logger = object.__new__(RunLogger)
        logger.enabled = True
        logger.run = None
        logger.note("action_bounds_resume", {"status": "mismatch"})  # must not raise


if __name__ == "__main__":
    unittest.main()
