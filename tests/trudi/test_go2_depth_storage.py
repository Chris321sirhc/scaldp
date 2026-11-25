from __future__ import annotations

import unittest

import torch

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM
from scaldp.trainers.storage.depth import (
    DepthGuidedRolloutStorage,
    DepthRolloutStorage,
    DepthRoutedGuidedRolloutStorage,
)


def transition(
    batch: int, critic_dim: int = 5, action_dim: int = 2
) -> dict[str, torch.Tensor]:
    return {
        "actor_observations": torch.randn(batch, TRANSPORT_DIM),
        "critic_observations": torch.randn(batch, critic_dim),
        "next_actor_observations": torch.randn(batch, TRANSPORT_DIM),
        "next_critic_observations": torch.randn(batch, critic_dim),
        "actions": torch.randn(batch, action_dim),
        "rewards": torch.randn(batch),
        "terminated": torch.zeros(batch, dtype=torch.bool),
        "truncated": torch.zeros(batch, dtype=torch.bool),
        "values": torch.randn(batch),
        "bootstrap_values": torch.randn(batch),
        "episode_lengths": torch.zeros(batch, dtype=torch.long),
    }


class DepthStorageAllocationTests(unittest.TestCase):
    def test_allocates_separate_fp32_camera_columns_without_packed_copy(self) -> None:
        storage = DepthRolloutStorage(2, 3, PROPRIO_DIM, 5, 2, "cpu")
        self.assertEqual(tuple(storage.actor_observations.shape), (2, 3, 47))
        self.assertEqual(tuple(storage.next_actor_observations.shape), (2, 3, 47))
        self.assertEqual(
            tuple(storage.camera_observations.shape), (2, 3, *CAMERA_SHAPE)
        )
        self.assertEqual(
            tuple(storage.next_camera_observations.shape), (2, 3, *CAMERA_SHAPE)
        )
        self.assertEqual(storage.camera_observations.dtype, torch.float32)
        allocated = [
            value for value in vars(storage).values() if torch.is_tensor(value)
        ]
        self.assertEqual(
            sum(value.numel() * value.element_size() for value in allocated), 244_932
        )
        self.assertFalse(
            any(value.shape == (2, 3, TRANSPORT_DIM) for value in allocated)
        )

    def test_add_splits_owned_detached_rows_and_rejects_bad_or_missing_columns(
        self,
    ) -> None:
        storage = DepthRolloutStorage(1, 2, 47, 5, 2, "cpu")
        row = transition(2)
        packed = row["next_actor_observations"].requires_grad_()
        expected_camera = packed[:, PROPRIO_DIM:].reshape(2, *CAMERA_SHAPE).clone()
        row["next_actor_observations"] = packed
        storage.add(**row)
        with torch.no_grad():
            packed.add_(1)
        self.assertTrue(
            torch.equal(storage.next_camera_observations[0], expected_camera)
        )
        self.assertFalse(storage.next_actor_observations.requires_grad)

        missing_camera = transition(2)
        missing_camera["actor_observations"] = torch.zeros(2, PROPRIO_DIM)
        with self.assertRaisesRegex(ValueError, "actor_observations"):
            DepthRolloutStorage(1, 2, 47, 5, 2, "cpu").add(**missing_camera)

        guided = DepthGuidedRolloutStorage(1, 2, 47, 5, 2, "cpu")
        with self.assertRaisesRegex(ValueError, "transition keys differ"):
            guided.add(**transition(2))
        routed = DepthRoutedGuidedRolloutStorage(1, 2, 47, 5, 2, "cpu")
        missing_teacher = transition(2)
        missing_teacher.update(
            teacher_actions=torch.zeros(2, 2),
            teacher_valid=torch.ones(2, dtype=torch.bool),
        )
        with self.assertRaisesRegex(ValueError, "transition keys differ"):
            routed.add(**missing_teacher)


class DepthStorageBatchTests(unittest.TestCase):
    def _filled(self) -> DepthRoutedGuidedRolloutStorage:
        storage = DepthRoutedGuidedRolloutStorage(2, 2, 47, 5, 2, "cpu")
        for step in range(2):
            row = transition(2)
            ids = torch.arange(step * 2, step * 2 + 2, dtype=torch.float32) + 10
            row["actor_observations"].zero_()
            row["actor_observations"][:, 0] = ids
            row["actor_observations"][:, PROPRIO_DIM:] = (ids + 100)[:, None]
            row["next_actor_observations"].zero_()
            row["next_actor_observations"][:, 0] = ids + 1000
            row["next_actor_observations"][:, PROPRIO_DIM:] = (ids + 2000)[:, None]
            row["teacher_actions"] = (ids + 3000)[:, None].expand(2, 2).clone()
            row["teacher_valid"] = torch.ones(2, dtype=torch.bool)
            row["teacher_labels"] = ids.long()
            storage.add(**row)
        return storage

    def test_one_permutation_keeps_camera_and_teacher_rows_aligned(self) -> None:
        storage = self._filled()
        batches = list(storage.batches(2, 1, torch.Generator().manual_seed(7)))
        for batch in batches:
            self.assertEqual(tuple(batch.actor_observations.shape), (2, TRANSPORT_DIM))
            self.assertTrue(
                torch.equal(
                    batch.actor_observations[:, PROPRIO_DIM:],
                    batch.camera_observations.flatten(start_dim=1),
                )
            )
            self.assertTrue(
                torch.equal(
                    batch.next_actor_observations[:, PROPRIO_DIM:],
                    batch.next_camera_observations.flatten(start_dim=1),
                )
            )
            ids = batch.actor_observations[:, 0]
            self.assertTrue(
                torch.equal(batch.camera_observations[:, 0, 0, 0], ids + 100)
            )
            self.assertTrue(
                torch.equal(batch.next_actor_observations[:, 0], ids + 1000)
            )
            self.assertTrue(torch.equal(batch.teacher_actions[:, 0], ids + 3000))
            self.assertTrue(torch.equal(batch.teacher_labels, ids.long()))
        self.assertFalse(
            any(
                value.shape == (2, 2, TRANSPORT_DIM)
                for value in vars(storage).values()
                if torch.is_tensor(value)
            )
        )

    def test_full_roundtrip_slim_checkpoint_and_clear_retain_allocations(self) -> None:
        storage = self._filled()
        state = storage.state_dict()
        self.assertIn("camera_observations", state)
        self.assertIn("next_camera_observations", state)
        clone = DepthRoutedGuidedRolloutStorage(2, 2, 47, 5, 2, "cpu")
        clone.load_state_dict(state)
        self.assertEqual(clone.cursor, 2)
        self.assertTrue(
            torch.equal(clone.camera_observations, storage.camera_observations)
        )
        with self.assertRaisesRegex(RuntimeError, "non-empty storage"):
            storage.checkpoint_state_dict()
        pointers = (
            storage.camera_observations.data_ptr(),
            storage.next_camera_observations.data_ptr(),
        )
        storage.clear()
        self.assertEqual(storage.checkpoint_state_dict(), {"cursor": 0})
        self.assertEqual(
            pointers,
            (
                storage.camera_observations.data_ptr(),
                storage.next_camera_observations.data_ptr(),
            ),
        )
