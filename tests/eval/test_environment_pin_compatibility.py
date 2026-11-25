"""Current launch-only nested commit preserves all frozen environment facts."""

import unittest
from dataclasses import replace
from scaldp.eval.adapters import describe_policy
from scaldp.eval.resolve import resolve_cell, EXPECTED_PIN, REVIEWED_ENV_PINS
from .test_adapters import PINS, make_cell
from .test_adapters_real import real_ref

CURRENT = "63905a61e8ea2346f4b39a590ac5b7bd3288f4a5"
PRIVILEGED = "e1d51830985c626fb58e2ea1df2a25623397b95e"
FWDSCAN = "e220d92b26d74d3d7b7ea4aae6d7858235b93134"
FWDSCAN_MERGE = "5a44d26bd288d61a62e639821fbebb80450d4137"
SLOPES = "89fb59398e3a01cc1d47bd70be469acf993ea973"


class EnvironmentPinCompatibilityTests(unittest.TestCase):
    def test_reviewed_pins_are_exactly_the_audited_commits(self):
        self.assertEqual(
            REVIEWED_ENV_PINS,
            {
                EXPECTED_PIN,
                CURRENT,
                PRIVILEGED,
                FWDSCAN,
                FWDSCAN_MERGE,
                SLOPES,
            },
        )

    def test_published_slopes_merge_keeps_reviewed_scan_and_depth_facts(self):
        # 89fb593 changes only the Go2 slopes train factories (progress
        # curriculum); the depth and blind students' factories must resolve
        # identically under the old and the new pin label.
        for name in ("scan", "depth"):
            with self.subTest(policy=name):
                ref = real_ref(name)
                desc = describe_policy(ref)
                cell = make_cell(ref)
                old = resolve_cell(cell, desc, replace(PINS, env_commit=FWDSCAN_MERGE))
                new = resolve_cell(cell, desc, replace(PINS, env_commit=SLOPES))
                for field in ("world", "observation", "action", "capabilities", "provenance", "batches"):
                    self.assertEqual(getattr(old, field), getattr(new, field), field)

    def test_published_forward_merge_keeps_reviewed_scan_and_depth_facts(self):
        for name in ("scan", "depth"):
            with self.subTest(policy=name):
                ref = real_ref(name)
                desc = describe_policy(ref)
                cell = make_cell(ref)
                old = resolve_cell(cell, desc, replace(PINS, env_commit=FWDSCAN))
                new = resolve_cell(cell, desc, replace(PINS, env_commit=FWDSCAN_MERGE))
                for field in ("world", "observation", "action", "capabilities", "provenance", "batches"):
                    self.assertEqual(getattr(old, field), getattr(new, field), field)

    def test_real_scan_and_depth_facts_are_unchanged_for_current_pin(self):
        for name in ("scan", "depth"):
            with self.subTest(policy=name):
                ref = real_ref(name)
                desc = describe_policy(ref)
                cell = make_cell(ref)
                old = resolve_cell(cell, desc, PINS)
                new = resolve_cell(cell, desc, replace(PINS, env_commit=CURRENT))
                for field in (
                    "world",
                    "observation",
                    "action",
                    "capabilities",
                    "provenance",
                    "batches",
                ):
                    self.assertEqual(getattr(old, field), getattr(new, field), field)

    def test_real_scan_and_depth_facts_are_unchanged_for_privileged_pin(self):
        for name in ("scan", "depth"):
            with self.subTest(policy=name):
                ref = real_ref(name)
                desc = describe_policy(ref)
                cell = make_cell(ref)
                old = resolve_cell(cell, desc, replace(PINS, env_commit=CURRENT))
                new = resolve_cell(cell, desc, replace(PINS, env_commit=PRIVILEGED))
                for field in (
                    "world",
                    "observation",
                    "action",
                    "capabilities",
                    "provenance",
                    "batches",
                ):
                    self.assertEqual(getattr(old, field), getattr(new, field), field)

    def test_real_scan_and_depth_facts_are_unchanged_for_forward_scan_pin(self):
        for name in ("scan", "depth"):
            with self.subTest(policy=name):
                ref = real_ref(name)
                desc = describe_policy(ref)
                cell = make_cell(ref)
                old = resolve_cell(cell, desc, replace(PINS, env_commit=PRIVILEGED))
                new = resolve_cell(cell, desc, replace(PINS, env_commit=FWDSCAN))
                for field in ("world", "observation", "action", "capabilities", "provenance", "batches"):
                    self.assertEqual(getattr(old, field), getattr(new, field), field)

    def test_unreviewed_pin_still_refuses_before_policy_access(self):
        with self.assertRaisesRegex(ValueError, "reviewed environment pin"):
            resolve_cell(None, None, replace(PINS, env_commit="f" * 40))
