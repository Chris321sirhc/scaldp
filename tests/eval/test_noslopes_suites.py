"""H-R3 contract checks for the no-slopes suites and the ratified suites' hashes."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from scaldp.eval.spec import load_suite


ROOT = Path(__file__).resolve().parents[2]
NOSLOPES = ROOT / "eval/configs/suites/go2-depth-noslopes-v1.yaml"
NOSLOPES_FWDSCAN = ROOT / "eval/configs/suites/go2-fwdscan-noslopes-v1.yaml"
DEPTH_FINAL = ROOT / "eval/configs/suites/go2-depth-final-v1.yaml"
FWDSCAN_FINAL = ROOT / "eval/configs/suites/go2-fwdscan-final-v1.yaml"
# The training intents pin these; any change breaks every existing checkpoint.
DEPTH_FINAL_SHA256 = (
    "603dcfb83a48dea6b700c3351e89f928145999a3d1c5322895b042ddd7af864c"
)
FAMILIES = ("stairs", "rough", "waves")


def _suite_fields(condition):
    """Everything a no-slopes condition must share with its four-family twin."""
    return {
        key: getattr(condition, key)
        for key in (
            "robot",
            "factory_profile",
            "observation_profiles",
            "protocol",
            "rows",
            "episodes",
            "batch_envs",
            "control_hz",
            "horizon_steps",
            "seeds",
            "row_weights",
            "metrics",
        )
    }


class NoslopesSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.depth = load_suite(NOSLOPES)
        cls.fwdscan = load_suite(NOSLOPES_FWDSCAN)
        cls.depth_mixed = load_suite(DEPTH_FINAL).conditions["mixed"]
        cls.fwdscan_mixed = load_suite(FWDSCAN_FINAL).conditions["mixed"]

    def test_depth_noslopes_condition_is_mixed_minus_slopes(self):
        self.assertEqual(tuple(self.depth.conditions), ("mixed-noslopes",))
        self.assertEqual(self.depth.id, "go2-depth-noslopes-v1")
        condition = self.depth.conditions["mixed-noslopes"]
        self.assertEqual(condition.terrain["families"], FAMILIES)
        self.assertEqual(condition.observation_profiles["depth"]["task_id"], "Unitree-Go2-Rough-G1Cmd-Depth")
        twin = dict(_suite_fields(condition))
        expected = dict(_suite_fields(self.depth_mixed))
        self.assertEqual(twin, expected)
        for key in ("num_rows", "num_cols", "difficulty_range", "family_allocation", "restrict_to_teacher_subterrains"):
            self.assertEqual(condition.terrain[key], self.depth_mixed.terrain[key], key)

    def test_fwdscan_noslopes_condition_is_mixed_minus_slopes(self):
        self.assertEqual(tuple(self.fwdscan.conditions), ("mixed-noslopes",))
        self.assertEqual(self.fwdscan.id, "go2-fwdscan-noslopes-v1")
        condition = self.fwdscan.conditions["mixed-noslopes"]
        self.assertEqual(condition.terrain["families"], FAMILIES)
        self.assertEqual(condition.factory_profile, "go2-g1cmd-fwdscan-mixed-v1")
        self.assertEqual(
            condition.observation_profiles["depth"]["diagnostic_teacher"],
            "fwdscan_actor",
        )
        twin = dict(_suite_fields(condition))
        expected = dict(_suite_fields(self.fwdscan_mixed))
        self.assertEqual(twin, expected)

    def test_suite_files_declare_empty_comparison_rules(self):
        import yaml

        for path in (NOSLOPES, NOSLOPES_FWDSCAN):
            with self.subTest(suite=path.name):
                self.assertEqual(yaml.safe_load(path.read_text())["comparison_rules"], {})

    def test_ratified_final_suites_are_unchanged(self):
        # The intents pin the depth suite's hash; a hash drift breaks every
        # existing checkpoint's pinned-intent verification.
        self.assertEqual(
            hashlib.sha256(DEPTH_FINAL.read_bytes()).hexdigest(), DEPTH_FINAL_SHA256
        )
        intent = ROOT / "configs/trudi/managed_go2_depth_mixed_trudi_intent.yaml"
        pinned = json.loads(intent.read_text()[intent.read_text().index("{"):])
        self.assertEqual(pinned["suite"]["sha256"], DEPTH_FINAL_SHA256)
        self.assertNotIn("mixed-noslopes", pinned["conditions"])


if __name__ == "__main__":
    unittest.main()
