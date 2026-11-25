import copy
import unittest
from pathlib import Path

import torch

from scaldp.trainers.base import (
    create_base_trainer,
    create_base_trainer_from_checkpoint,
)
from scaldp.config import load_config

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"


def _config(lambda_):
    name = (
        "candidate_a_go2_depth_stairs_kd001.yaml"
        if lambda_
        else "candidate_a_go2_depth_stairs_kd0.yaml"
    )
    config = load_config(ROOT / "configs/trudi" / name)
    config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8, critic_width=8, auxiliary_feature_dim=4, critic_atoms=5
    )
    config["guided_distillation"]["smoothing_std"] = 0.1
    return config


def _fill(trainer):
    for step in range(trainer.storage.rollout_steps):
        packed = torch.zeros(2, 5093)
        packed[:, :47] = step / 10
        packed[:, 47:] = 0.1 + step / 10
        next_packed = packed.clone()
        next_packed[:, :47] += 0.01
        next_packed[:, 47:] += 0.01
        critic_raw = torch.full((2, 1222), step / 10)
        actor, critic = trainer.normalize_collection(packed, critic_raw)
        next_actor, next_critic = trainer.normalize_collection(
            next_packed, critic_raw + 0.01
        )
        columns = None
        if trainer.guided_kd is not None:
            columns = {
                "teacher_actions": torch.full((2, 12), 0.2 + step / 10),
                "teacher_valid": torch.tensor([True, False]),
            }
        trainer.add_transition(
            actor,
            critic,
            next_actor,
            next_critic,
            torch.zeros(2, 12),
            torch.ones(2),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2, dtype=torch.long),
            guided_kd_columns=columns,
        )


def _equal_state(test, left, right, label):
    a, b = left.state_dict(), right.state_dict()
    test.assertEqual(a.keys(), b.keys())
    for key in a:
        test.assertTrue(torch.equal(a[key], b[key]), f"{label}.{key}")


class Go2DepthStairsResumeTests(unittest.TestCase):
    def _roundtrip_update(self, lambda_):
        torch.manual_seed(41)
        source = create_base_trainer(_config(lambda_), 2, "cpu")
        source.global_transitions, source.iteration = 22, 3
        payload = source.checkpoint_payload()
        self.assertEqual(payload["global_transitions"], 22)
        self.assertEqual(payload["iteration"], 3)
        # Each restore resets the global RNG; build the resumed twin only after the
        # baseline's update consumed it (tests/trudi/test_go2_depth_checkpoint.py:85-103).
        baseline, _ = create_base_trainer_from_checkpoint(
            payload, 2, "cpu", restore_rng=True, load_training_state=True
        )
        _fill(baseline)
        baseline.update()
        resumed, returned = create_base_trainer_from_checkpoint(
            payload, 2, "cpu", restore_rng=True, load_training_state=True
        )
        self.assertEqual(returned["global_transitions"], resumed.global_transitions)
        self.assertEqual(returned["iteration"], resumed.iteration)
        self.assertEqual(resumed.config["task_id"], TASK)
        if lambda_ == 0:
            self.assertIsNone(source.guided_kd)
            self.assertIsNone(resumed.guided_kd)
            self.assertNotIn("guided_kd", payload)
            self.assertFalse(hasattr(source.storage, "teacher_actions"))
            self.assertFalse(hasattr(resumed.storage, "teacher_actions"))
        else:
            self.assertIsNotNone(resumed.guided_kd)
            _equal_state(self, source.guided_kd, resumed.guided_kd, "guided_kd")
            self.assertIn("guided_kd", payload)
        _fill(resumed)
        if lambda_:
            self.assertTrue(
                torch.equal(
                    resumed.storage.teacher_actions[0], torch.full((2, 12), 0.2)
                )
            )
            self.assertTrue(
                torch.equal(
                    resumed.storage.teacher_valid[0], torch.tensor([True, False])
                )
            )
        resumed.update()
        for name in (
            "actor",
            "reference_actor",
            "critic",
            "actor_normalizer",
            "critic_normalizer",
        ):
            _equal_state(self, getattr(baseline, name), getattr(resumed, name), name)
        self.assertEqual(
            (baseline.global_transitions, baseline.iteration),
            (resumed.global_transitions, resumed.iteration),
        )
        obs = torch.zeros(2, 5093)
        generator = torch.Generator().manual_seed(17)
        expected = baseline.actor.sample(obs, generator=generator)
        generator.manual_seed(17)
        self.assertTrue(
            torch.equal(expected, resumed.actor.sample(obs, generator=generator))
        )

    def test_kd_zero_resume_keeps_the_next_update_and_action(self):
        self._roundtrip_update(0.0)

    def test_kd_point_01_resume_restores_loss_rng_and_next_update(self):
        self._roundtrip_update(0.01)

    def test_resume_refuses_payload_with_rough_task_identity(self):
        payload = create_base_trainer(_config(0.0), 2, "cpu").checkpoint_payload()
        wrong_task = copy.deepcopy(payload)
        wrong_task["resolved_config"]["task_id"] = "Unitree-Go2-Rough-G1Cmd-Depth"
        with self.assertRaises(ValueError):
            create_base_trainer_from_checkpoint(
                wrong_task, 2, "cpu", load_training_state=True
            )
