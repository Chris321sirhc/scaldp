from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "tracking_error_table.py"


def _module():
    spec = importlib.util.spec_from_file_location(
        "tracking_error_table_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MotionlessNullTests(unittest.TestCase):
    def test_pinned_lateral_null_is_the_mean_forward_command_less_the_standing_envs(
        self,
    ):
        # E|vx| over U(0,1) is 0.5, and 5% of envs are commanded to stand still, so a
        # robot with zero body velocity scores 0.475. Anything above that is worse
        # than not moving at all.
        module = _module()
        lin, yaw = module.motionless_null(module.LATERAL_PINNED)
        self.assertAlmostEqual(lin, 0.475, places=2)
        self.assertAlmostEqual(yaw, 0.475, places=2)

    def test_bare_play_lateral_raises_the_null(self):
        # play widens lin_vel_y to +-0.5, so the commanded twist is longer and a
        # motionless robot is scored further from it. Reading a bare-play number
        # against the pinned null would flatter the policy by about 20%.
        module = _module()
        wide, _ = module.motionless_null(module.LATERAL_BARE_PLAY)
        pinned, _ = module.motionless_null(module.LATERAL_PINNED)
        self.assertAlmostEqual(wide, 0.563, places=2)
        self.assertGreater(wide, pinned)

    def test_null_is_deterministic(self):
        module = _module()
        self.assertEqual(
            module.motionless_null(module.LATERAL_PINNED),
            module.motionless_null(module.LATERAL_PINNED),
        )

    def test_gap_closed_is_negative_when_the_policy_is_worse_than_standing_still(self):
        module = _module()
        self.assertLess(module.gap_closed(0.521, 0.475), 0.0)
        self.assertGreater(module.gap_closed(0.376, 0.475), 0.0)
        self.assertAlmostEqual(module.gap_closed(0.0, 0.475), 1.0)


class RecordReadingTests(unittest.TestCase):
    def _run_dir(self, root: Path, name: str, payload: dict, filename: str) -> Path:
        run = root / name
        run.mkdir()
        (run / filename).write_text(json.dumps(payload), encoding="utf-8")
        return run

    def test_flat_keys_are_read_as_bare_play(self):
        # W0e-era runs carried no evaluation.conditions, so their headline was the
        # bare play build with lateral left open. The null has to follow.
        module = _module()
        with tempfile.TemporaryDirectory() as temp:
            run = self._run_dir(
                Path(temp),
                "w0e",
                {
                    "return_mean": 45.3,
                    "episode_length_mean": 943.1,
                    "fall_rate": 0.13,
                    "velocity_tracking_error_mean": 0.426,
                    "velocity_tracking_error_yaw_mean": 0.297,
                },
                "evaluation_250085376.json",
            )
            rows = module.read_records(run, None)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["condition"], "bare_play")
        self.assertEqual(rows[0]["lateral"], module.LATERAL_BARE_PLAY)
        self.assertEqual(rows[0]["transitions"], 250085376)

    def test_slash_joined_keys_select_the_named_condition(self):
        module = _module()
        payload = {
            "play_headline/return_mean": 49.1,
            "play_headline/velocity_tracking_error_mean": 0.413,
            "training_bridge/return_mean": 30.0,
            "training_bridge/velocity_tracking_error_mean": 0.480,
        }
        with tempfile.TemporaryDirectory() as temp:
            run = self._run_dir(
                Path(temp), "identity", payload, "evaluation_100139008.json"
            )
            module_rows = module.read_records(run, "training_bridge")
        self.assertEqual(module_rows[0]["condition"], "training_bridge")
        self.assertEqual(module_rows[0]["velocity_tracking_error_mean"], 0.480)
        self.assertEqual(module_rows[0]["lateral"], module.LATERAL_PINNED)

    def test_an_absent_condition_is_refused_rather_than_silently_substituted(self):
        module = _module()
        payload = {"play_headline/return_mean": 49.1}
        with tempfile.TemporaryDirectory() as temp:
            run = self._run_dir(
                Path(temp), "identity", payload, "evaluation_100139008.json"
            )
            with self.assertRaises(SystemExit):
                module.read_records(run, "sde_headline")

    def test_monitor_current_metrics_are_unwrapped_and_read_as_training_conditions(
        self,
    ):
        module = _module()
        payload = {
            "sampler": "ode",
            "metrics": {
                "return_mean": 54.5,
                "episode_length_mean": 983.7,
                "fall_rate": 0.03,
                "velocity_tracking_error_mean": 0.376,
                "velocity_tracking_error_yaw_mean": 0.208,
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            run = self._run_dir(
                Path(temp), "cell", payload, "monitor_current_100139008.json"
            )
            rows = module.read_records(run, None)
        self.assertEqual(rows[0]["condition"], "monitor_current")
        self.assertEqual(rows[0]["lateral"], module.LATERAL_PINNED)
        self.assertEqual(rows[0]["velocity_tracking_error_mean"], 0.376)

    def test_an_empty_run_directory_fails_loudly(self):
        module = _module()
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "empty"
            run.mkdir()
            with self.assertRaises(SystemExit):
                module.read_records(run, None)

    def test_a_task_without_twist_metrics_is_rendered_as_absent_not_as_zero(self):
        module = _module()
        payload = {
            "return_mean": 10.0,
            "episode_length_mean": 500.0,
            "fall_rate": None,
            "velocity_tracking_error_mean": None,
            "velocity_tracking_error_yaw_mean": None,
        }
        with tempfile.TemporaryDirectory() as temp:
            run = self._run_dir(Path(temp), "ant", payload, "evaluation_1024.json")
            lines = module.format_run(run, module.read_records(run, None))
        self.assertTrue(any("absent" in line for line in lines))
        self.assertFalse(any("0.000" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
