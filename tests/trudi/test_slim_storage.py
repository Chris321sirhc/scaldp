from __future__ import annotations

import unittest

import torch

from scaldp.trainers.storage.rollout import RolloutStorage, StudentRolloutStorage


class SlimStorageCheckpointTests(unittest.TestCase):
    def _storage_variants(self):
        return (
            ("base", RolloutStorage(4, 3, 8, 10, 2, "cpu")),
            ("student", StudentRolloutStorage(4, 3, 8, 10, 2, "cpu")),
        )

    def test_slim_checkpoint_is_cursor_only_and_full_runtime_state_remains_available(
        self,
    ) -> None:
        for name, storage in self._storage_variants():
            with self.subTest(storage=name):
                full = storage.state_dict()
                tensor_bytes = sum(
                    value.numel() * value.element_size()
                    for value in full.values()
                    if isinstance(value, torch.Tensor)
                )

                slim = storage.checkpoint_state_dict()

                self.assertEqual(slim, {"cursor": 0})
                self.assertGreater(tensor_bytes, 0)
                self.assertEqual(
                    sum(
                        value.numel() * value.element_size()
                        for value in slim.values()
                        if isinstance(value, torch.Tensor)
                    ),
                    0,
                )
                self.assertGreater(len(full), 1)

                # Only the storage value changes when the caller installs this
                # representation in an otherwise ordinary checkpoint payload.
                unaffected = {"model": {"weight": torch.ones(2)}}
                payload = {**unaffected, "storage": slim}
                self.assertIs(payload["model"], unaffected["model"])
                self.assertEqual(set(payload), {"model", "storage"})

    def test_slim_save_rejects_nonempty_storage(self) -> None:
        for name, storage in self._storage_variants():
            with self.subTest(storage=name):
                storage.cursor = 1
                with self.assertRaisesRegex(
                    RuntimeError, r"non-empty storage \(cursor=1\)"
                ):
                    storage.checkpoint_state_dict()

    def test_loads_slim_and_legacy_empty_checkpoint_without_touching_rows(self) -> None:
        for name, storage in self._storage_variants():
            with self.subTest(storage=name):
                for key, value in storage.state_dict().items():
                    if isinstance(value, torch.Tensor):
                        getattr(storage, key).zero_()
                rows_before = {
                    key: value.clone()
                    for key, value in storage.state_dict().items()
                    if isinstance(value, torch.Tensor)
                }
                storage.load_checkpoint_state_dict({"cursor": 0})
                self.assertEqual(storage.cursor, 0)

                # Simulate the old full-row checkpoint format. Loading it through
                # the checkpoint API must not copy those rows into fresh storage.
                legacy = {"cursor": 0}
                for key, value in storage.state_dict().items():
                    if isinstance(value, torch.Tensor):
                        legacy[key] = torch.full_like(value, 7)
                storage.load_checkpoint_state_dict(legacy)
                self.assertEqual(storage.cursor, 0)
                for key, value in rows_before.items():
                    self.assertTrue(torch.equal(getattr(storage, key), value), key)

    def test_load_rejects_nonempty_cursor(self) -> None:
        for name, storage in self._storage_variants():
            with self.subTest(storage=name):
                with self.assertRaisesRegex(
                    ValueError, r"non-empty storage \(cursor=2\)"
                ):
                    storage.load_checkpoint_state_dict({"cursor": 2})


if __name__ == "__main__":
    unittest.main()
