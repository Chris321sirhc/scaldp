"""KISSKI's UUID adapter must preserve the scheduler's assigned devices."""

import unittest
from scaldp.runs.ppo_uuid import uuid_selection


class UUIDSelectionTests(unittest.TestCase):
    def test_preserves_mig_uuid_for_default_single_gpu(self):
        uuid = "MIG-139df2cf-09af-562b-8fdb-1b99bcc41fe7"
        self.assertEqual(uuid_selection([0], uuid), ([uuid], 1))

    def test_selects_only_within_allocated_mask(self):
        self.assertEqual(uuid_selection([1], "GPU-abcd,GPU-ef01"), (["GPU-ef01"], 1))
        with self.assertRaises(IndexError):
            uuid_selection([1], "MIG-abcd")

    def test_cpu_and_all_modes(self):
        self.assertEqual(uuid_selection(None, "MIG-abcd"), (None, 0))
        self.assertEqual(uuid_selection("all", "MIG-abcd"), (["MIG-abcd"], 1))

    def test_rejects_mixed_or_invalid_masks(self):
        for value in ["", "0", "MIG-abcd,1", "MIG-nope"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                uuid_selection([0], value)
