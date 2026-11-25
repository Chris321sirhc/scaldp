from __future__ import annotations

import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class DepthDaggerLoggerDispatchTests(unittest.TestCase):
    def test_entry_point_is_known_and_emits_no_cli_flags(self) -> None:
        command = (
            "source containers/kit-launch-common.sh; "
            "WANDB_MODE=offline WANDB_PROJECT=mjlab; "
            "kit_log_args train_go2_depth_dagger.py; "
            'printf "argc=%s\\n" "${#KIT_LOG_ARGS[@]}"'
        )
        result = subprocess.run(
            ["bash", "-c", command], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "argc=0")

    def test_launch_common_parses(self) -> None:
        result = subprocess.run(
            ["bash", "-n", str(ROOT / "containers/kit-launch-common.sh")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
