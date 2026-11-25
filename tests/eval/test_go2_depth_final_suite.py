"""Focused D6 contract checks for the final Go2 depth suite and intents."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from scaldp.eval.spec import load_suite


ROOT = Path(__file__).resolve().parents[2]
SUITE_PATH = ROOT / "eval/configs/suites/go2-depth-final-v1.yaml"
OLD_SUITE_PATH = ROOT / "eval/configs/suites/go2-terrain-transfer-v1.yaml"
OLD_SUITE_SHA256 = (
    "ff6d9534091e642b3d88c00fc454f078c364878c9f64f5c352238b36f4c7ac3d"
)
FAMILIES = ("stairs", "slopes", "rough", "waves")
CONDITIONS = ("mixed", *FAMILIES)
EXPECTED_PROFILES = {
    "managed_go2_depth_mixed_trudi_intent.yaml": "canonical_reverse_base",
    "managed_go2_depth_mixed_gaussian_intent.yaml": "gaussian_reverse_base",
    "managed_go2_depth_mixed_trudi_am_intent.yaml": "canonical_reverse_base",
    "managed_go2_depth_mixed_gaussian_am_intent.yaml": "gaussian_reverse_base",
}
PROMISES = ["training_task_id", "input_schema", "action", "normalization", "suite"]


def _read_intent(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.loads(text[text.index("{") :])


class Go2DepthFinalSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = load_suite(SUITE_PATH)
        cls.suite_sha256 = hashlib.sha256(SUITE_PATH.read_bytes()).hexdigest()

    def test_ratified_suite_contract(self):
        self.assertEqual(self.suite.id, "go2-depth-final-v1")
        self.assertEqual(tuple(self.suite.conditions), CONDITIONS)
        for name in CONDITIONS:
            condition = self.suite.conditions[name]
            with self.subTest(condition=name):
                self.assertEqual(condition.robot, "go2")
                self.assertEqual(condition.factory_profile, "go2-g1cmd-mixed-v1")
                self.assertEqual(condition.observation_profiles["depth"]["task_id"], "Unitree-Go2-Rough-G1Cmd-Depth")
                self.assertEqual(condition.observation_profiles["depth"]["schema"], 2)
                self.assertEqual(condition.rows, (0, 3, 6, 9))
                self.assertEqual(condition.episodes, 200)
                self.assertEqual(condition.control_hz, 50)
                self.assertEqual(condition.horizon_steps, 1000)
                self.assertEqual(dict(condition.seeds), {"terrain": 0, "command": 0, "sensor": 0, "actor": 0})
                self.assertEqual(condition.row_weights, (0.25, 0.25, 0.25, 0.25))
                self.assertEqual(condition.scoring_reward, "native_go2_g1cmd_v1")
                self.assertIsNotNone(condition.terrain)
                if name == "mixed":
                    self.assertEqual(condition.protocol, "mixed_grid_v1")
                    self.assertEqual(condition.terrain["families"], FAMILIES)
                    self.assertEqual(condition.terrain["num_rows"], 10)
                    self.assertEqual(condition.terrain["num_cols"], 20)
                    self.assertEqual(condition.terrain["difficulty_range"], (0.0, 1.0))
                    self.assertEqual(condition.terrain["family_allocation"], "uniform")
                    self.assertTrue(condition.terrain["restrict_to_teacher_subterrains"])
                else:
                    self.assertEqual(condition.protocol, "terrain_subset_v1")
                    self.assertEqual(condition.terrain["families"], (name,))

    def test_all_intents_pin_exact_new_suite_hash(self):
        intents = ROOT / "configs/trudi"
        for filename, profile in EXPECTED_PROFILES.items():
            path = intents / filename
            with self.subTest(intent=filename):
                intent = _read_intent(path)
                self.assertEqual(intent["schema"], "training-intent/v1")
                self.assertEqual(intent["suite"]["path"], "../../eval/configs/suites/go2-depth-final-v1.yaml")
                self.assertEqual(intent["suite"]["sha256"], self.suite_sha256)
                self.assertEqual(intent["conditions"], list(CONDITIONS))
                self.assertEqual(intent["metadata_promises"], PROMISES)
                self.assertEqual(intent["actor"]["family"], "go2_depth_trudi")
                self.assertEqual(intent["actor"]["profile"], profile)
                self.assertEqual(intent["actor"]["observation_profile"], "depth")
                self.assertEqual(intent["actor"]["robot"], "go2")
                self.assertEqual(intent["actor"]["control_hz"], 50)
                self.assertEqual(intent["actor"]["schema_version"], 2)

        for student in ("trudi", "gaussian"):
            base = _read_intent(intents / f"managed_go2_depth_mixed_{student}_intent.yaml")
            am = _read_intent(intents / f"managed_go2_depth_mixed_{student}_am_intent.yaml")
            self.assertEqual(am["actor"], base["actor"])
            self.assertEqual(am["conditions"], base["conditions"])
            self.assertEqual(am["suite"], base["suite"])

    def test_original_transfer_suite_hash_is_unchanged(self):
        self.assertEqual(hashlib.sha256(OLD_SUITE_PATH.read_bytes()).hexdigest(), OLD_SUITE_SHA256)

    def test_cpu_managed_preflight_for_kd_and_am_overlays(self):
        paths = (
            ROOT / "configs/trudi/final_go2_depth_mixed_trudi_kd2.yaml",
            ROOT / "configs/trudi/final_go2_depth_mixed_trudi_am2.yaml",
        )
        absent = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
        if absent:
            self.skipTest("final overlays not available: " + ", ".join(absent))

        from scaldp.config import load_config
        from scaldp.eval.preflight import prepare_trudi

        for path in paths:
            with self.subTest(overlay=path.name):
                record = prepare_trudi(load_config(path))
                self.assertEqual(record["mode"], "managed")
                self.assertEqual(record["suite"]["id"], "go2-depth-final-v1")
                self.assertEqual(record["suite"]["sha256"], self.suite_sha256)
                self.assertEqual(record["conditions"], list(CONDITIONS))


if __name__ == "__main__":
    unittest.main()
