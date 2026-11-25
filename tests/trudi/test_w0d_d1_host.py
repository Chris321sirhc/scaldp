from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

try:
    import yaml
except ImportError as error:
    raise unittest.SkipTest("host-light D1 tests require PyYAML") from error

from scaldp.runs.launch_base import (
    D1_RANGE,
    D1_PARENT_BASELINE_COMMIT,
    D1_SUBMODULE_PIN,
    D1_TASK,
    D1_RUN_NAME,
    resolve_training_difficulty_range,
    validate_d1_gate,
)
from scaldp.runs.metadata import _git_commit


ROOT = Path(__file__).resolve().parents[2]


class W0dD1HostTests(unittest.TestCase):
    def test_config_diff_has_only_the_intended_range(self) -> None:
        shared = yaml.safe_load((ROOT / "configs/trudi/shared.yaml").read_text())
        baseline = dict(shared)
        baseline.update(
            yaml.safe_load((ROOT / "configs/trudi/slopes.yaml").read_text())
        )
        diagnostic = dict(shared)
        diagnostic.update(
            yaml.safe_load(
                (ROOT / "configs/campaigns/2026-08-24-d1-slopes.yaml").read_text()
            )
        )
        self.assertEqual(diagnostic.pop("training_difficulty_range"), list(D1_RANGE))
        self.assertEqual(diagnostic, baseline)

    def test_override_is_reserved_to_the_d1_contract(self) -> None:
        with self.assertRaisesRegex(
            SystemExit, "reserved for the W-0d D1 Slopes contract"
        ):
            resolve_training_difficulty_range(
                {"task_id": D1_TASK, "training_difficulty_range": [0.0, 0.5]}, None
            )
        with self.assertRaisesRegex(
            SystemExit, "reserved for the W-0d D1 Slopes contract"
        ):
            resolve_training_difficulty_range(
                {"task_id": "Unitree-G1-Stairs"}, [0.0, 0.6]
            )

    def test_d1_gate_passes_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            progress = [
                {
                    "iteration": iteration,
                    "terrain_level_mean": 0.34 if iteration == 48 else 0.0,
                    "resets": 1.0,
                    "replay_consistency": 1.0,
                }
                for iteration in range(1, 49)
            ]
            (run_dir / "d1_progress.jsonl").write_text(
                "\n".join(json.dumps(row) for row in progress) + "\n"
            )
            (run_dir / "curriculum_audit_summary.json").write_text(
                json.dumps({"reset_count": 1, "replay_consistency_count": 1})
            )
            self.assertTrue(validate_d1_gate(run_dir)["passed"])
            progress[-1]["iteration"] = 47
            (run_dir / "d1_progress.jsonl").write_text(
                "\n".join(json.dumps(row) for row in progress) + "\n"
            )
            failed = validate_d1_gate(run_dir)
            self.assertFalse(failed["passed"])
            self.assertTrue((run_dir / "d1_gate.json").is_file())

    def test_parent_and_submodule_provenance_overrides_are_independent(self) -> None:
        with patch.dict(
            os.environ,
            {"SCALDP_COMMIT": "parent", "SCALDP_SUBMODULE_COMMIT": "submodule"},
            clear=False,
        ):
            self.assertEqual(_git_commit(ROOT, override_env="SCALDP_COMMIT"), "parent")
            self.assertEqual(
                _git_commit(
                    ROOT / "unitree_rl_mjlab", override_env="SCALDP_SUBMODULE_COMMIT"
                ),
                "submodule",
            )

    def test_campaign_env_and_dry_run_are_hard_locked(self) -> None:
        # Batch D (plan 06-code) migrated the one-off kit-trudi-d1-slopes.sbatch to the
        # 2026-08-24-d1-slopes campaign, run through the shared containers/kit/train.sbatch.
        # The launcher's fragments are now .env values; the trainer's own --d1-gate (not a
        # launcher guard) enforces the format-1 pin and refuses a commit-provenance
        # mismatch, which the dry-run below still exercises directly.
        self.assertFalse((ROOT / "containers/kit-trudi-d1-slopes.sbatch").exists())
        env = (ROOT / "containers/kit/campaigns/2026-08-24-d1-slopes.env").read_text()
        self.assertIn('export RUN_ALGO="ctrudi"', env)
        for fragment in (
            'CAMPAIGN="2026-08-24-d1-slopes"',
            'ENTRY_POINT="train_trudi_mjlab.py"',
            'CONFIG="configs/campaigns/2026-08-24-d1-slopes.yaml"',
            f'TASK="{D1_TASK}"',
            'NUM_ENVS="2048"',
            'SEED="0"',
            "--max-iterations 48",
            "--difficulty-range 0.0 0.6",
            "--curriculum-audit --d1-gate",
            "--stop-on-signal",
            f'SCALDP_BASELINE_COMMIT="{D1_PARENT_BASELINE_COMMIT}"',
            f'SCALDP_SUBMODULE_COMMIT="{D1_SUBMODULE_PIN}"',
        ):
            self.assertIn(fragment, env)
        environment = dict(
            os.environ,
            SCALDP_BASELINE_COMMIT=D1_PARENT_BASELINE_COMMIT,
            SCALDP_WORKING_COMMIT="worktree-31d4d8d",
            SCALDP_SUBMODULE_COMMIT=D1_SUBMODULE_PIN,
        )
        result = subprocess.run(
            [
                sys.executable,
                "scripts/train_trudi_mjlab.py",
                D1_TASK,
                "--config",
                "configs/campaigns/2026-08-24-d1-slopes.yaml",
                "--num-envs",
                "2048",
                "--seed",
                "0",
                "--max-iterations",
                "48",
                "--difficulty-range",
                "0.0",
                "0.6",
                "--curriculum-audit",
                "--d1-gate",
                "--run-name",
                D1_RUN_NAME,
                "--dry-run",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("checkpoint_format: 1", result.stdout)
        self.assertIn(
            f"parent_baseline_commit: {D1_PARENT_BASELINE_COMMIT}", result.stdout
        )
        self.assertIn(f"unitree_rl_mjlab_pin: {D1_SUBMODULE_PIN}", result.stdout)
        self.assertNotIn("capacity preflight", result.stdout)


if __name__ == "__main__":
    unittest.main()
