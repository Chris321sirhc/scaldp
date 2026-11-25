from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(
        "launch profile tests run in the simulation container"
    ) from error

from scaldp.runs.launch_base import load_profile_config


ROOT = Path(__file__).resolve().parents[2]


class TruDiLaunchProfileTests(unittest.TestCase):
    def test_forward_overlay_preserves_each_terrain_source(self) -> None:
        for family in ("stairs", "slopes", "rough", "waves"):
            config = load_profile_config(
                ROOT / f"configs/trudi/{family}.yaml", "forward_trajectory_kl_base"
            )
            self.assertEqual(config["algorithm_profile"], "forward_trajectory_kl_base")
            self.assertEqual(config["terrain_family"], family)
            self.assertEqual(config["teacher"], family)
            self.assertEqual(config["diffusion"]["kl_action_rep"], 1)

    def test_explicit_yaml_profile_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(SystemExit, "profile mismatch"):
            load_profile_config(
                ROOT / "configs/trudi/forward.yaml", "canonical_reverse_base"
            )

    def test_local_multi_terrain_dry_run_is_side_effect_free_and_profile_explicit(
        self,
    ) -> None:
        environment = dict(os.environ, PROFILE="forward_trajectory_kl_base")
        result = subprocess.run(
            ["bash", "scripts/train_trudi_four.sh", "--dry-run", "stairs", "rough"],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("profile=forward_trajectory_kl_base", result.stdout)
        self.assertIn("checkpoint_format=4", result.stdout)
        self.assertIn("sampler=ode", result.stdout)
        self.assertNotIn("python -u", result.stdout)

    def test_kit_wrapper_dry_run_does_not_enter_apptainer(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "containers/kit-trudi-run.sh",
                "--dry-run",
                "--profile",
                "canonical_reverse_base",
                "stairs",
            ],
            cwd=ROOT,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("profile=canonical_reverse_base", result.stdout)
        self.assertIn("checkpoint_format=3", result.stdout)
        self.assertNotIn("apptainer exec", result.stdout)

    def test_kit_wrapper_dry_run_forwards_zero_video_cadence(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "containers/kit-trudi-run.sh",
                "--dry-run",
                "--profile",
                "canonical_reverse_base",
                "stairs",
            ],
            cwd=ROOT,
            env=dict(os.environ, VIDEO="0"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("video=0", result.stdout)

    def test_kit_wrapper_rejects_invalid_video_cadence(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "containers/kit-trudi-run.sh",
                "--dry-run",
                "--profile",
                "canonical_reverse_base",
                "stairs",
            ],
            cwd=ROOT,
            env=dict(os.environ, VIDEO="invalid"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-negative integer", result.stderr)


if __name__ == "__main__":
    unittest.main()
