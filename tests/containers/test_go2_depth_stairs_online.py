"""Online identity setup for future Go2 depth stairs KIT recipes."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "containers/kit-go2-depth-stairs-common.sh"
LAUNCH = ROOT / "containers/kit-launch-common.sh"
NAMING = ROOT / "containers/kit-naming.sh"
SENTINEL = "SYNTHETIC_WANDB_SENTINEL_PR18"


class DepthStairsOnlineTests(unittest.TestCase):
    def run_setup(self, *, mode="online", key=SENTINEL, scenario="forward"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "receipts").mkdir()
        repo = Path(tmp.name) / "repo"
        containers = repo / "containers"
        containers.mkdir(parents=True)
        shutil.copy2(LAUNCH, containers / LAUNCH.name)
        shutil.copy2(ROOT / "containers/site-profile.sh", containers / "site-profile.sh")
        shutil.copy2(NAMING, containers / NAMING.name)
        (containers / "kit-env.sh").write_text(
            '. "$(dirname "${BASH_SOURCE[0]}")/kit-naming.sh"\n'
            f'LOGS="{tmp.name}/logs"; CACHE="{tmp.name}/cache"\n'
            'WANDB_PROJECT="fake-project"; WANDB_ENTITY="fake-entity"; '
            f'WANDB_API_KEY="{key}"; TRUDI_WANDB_PROJECT="$WANDB_PROJECT"\n'
            f"kit_wandb_effective_mode() {{ printf %s {mode}; }}\n"
        )
        (containers / "kit-preflight.sh").write_text("#!/bin/bash\nexit 0\n")
        action = {
            "forward": (
                'seen=no; for arg in "${KIT_WANDB_ENV[@]}"; do '
                '[ "$arg" = "WANDB_API_KEY=$WANDB_API_KEY" ] && seen=yes; done; '
                'printf "mode=%s\\ngroup=%s\\ntags=%s\\nkey_forwarded=%s\\n" '
                '"$WANDB_MODE" "$WANDB_RUN_GROUP" "$WANDB_TAGS" "$seen"; '
                'kit_go2_depth_stairs_log_command apptainer exec "${KIT_WANDB_ENV[@]}" python train.py'
            ),
            "missing": (
                "KIT_WANDB_ENV=(--env WANDB_MODE=online); "
                'kit_go2_depth_stairs_require_env WANDB_API_KEY "$WANDB_API_KEY"'
            ),
            "dry-run": (
                'command=(apptainer exec "${KIT_WANDB_ENV[@]}" python train.py); '
                'kit_go2_depth_stairs_log_command "${command[@]}"; '
                'seen=no; for arg in "${command[@]}"; do '
                '[ "$arg" = "WANDB_API_KEY=$WANDB_API_KEY" ] && seen=yes; done; '
                'printf "execution_key=%s\\n" "$seen"; '
                '! grep -R -F -q "$WANDB_API_KEY" "$LOGS" "'
                + str(Path(tmp.name) / "receipts")
                + '" 2>/dev/null'
            ),
            "unsupported": (
                'for value in "OTHER=x,WANDB_API_KEY=$WANDB_API_KEY" '
                '"WANDB_API_KEY2=$WANDB_API_KEY"; do '
                'command=(apptainer exec --env "$value" python train.py); '
                'if kit_go2_depth_stairs_log_command "${command[@]}"; then exit 9; '
                "else status=$?; fi; "
                '[ "$status" -eq 2 ] && [ "${command[3]}" = "$value" ] || exit 8; '
                'done; printf "execution_key_preserved=yes\\n"; '
                '! grep -R -F -q "$WANDB_API_KEY" "$LOGS" "'
                + str(Path(tmp.name) / "receipts")
                + '" 2>/dev/null'
            ),
        }[scenario]
        command = (
            f'source "{HELPER}"; REPO="{repo}"; RUN_ALGO=trudi-base; SEED=0; '
            "kit_go2_depth_stairs_init Unitree-Go2-Stairs-G1Cmd-Depth "
            "train_trudi_mjlab.py mjlab.tasks trudi.runs.runner || exit $?; " + action
        )
        env = {**os.environ, "REPO": str(repo), "WANDB_MODE": "offline"}
        return subprocess.run(
            ["bash", "-c", command], env=env, text=True, capture_output=True
        )

    def test_online_mode_and_depth_identity_are_forwarded(self):
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mode=online", result.stdout)
        self.assertIn("group=go2-depth-trudi-base-stairs-uniformnoise", result.stdout)
        self.assertIn("robot:go2-depth", result.stdout)
        self.assertIn("profile:go2-depth", result.stdout)
        self.assertIn("task:Unitree-Go2-Stairs-G1Cmd-Depth", result.stdout)
        self.assertIn("key_forwarded=yes", result.stdout)
        self.assertNotIn(SENTINEL, result.stdout + result.stderr)

    def test_missing_forwarding_names_variable_without_value(self):
        result = self.run_setup(scenario="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("WANDB_API_KEY", result.stderr)
        self.assertNotIn(SENTINEL, result.stdout + result.stderr)

    def test_dry_run_redacts_log_and_preserves_execution_argument(self):
        result = self.run_setup(scenario="dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WANDB_API_KEY=REDACTED", result.stdout)
        self.assertIn("execution_key=yes", result.stdout)
        self.assertNotIn(SENTINEL, result.stdout + result.stderr)

    def test_unsupported_secret_env_values_fail_closed_without_mutation(self):
        result = self.run_setup(scenario="unsupported")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unsupported WANDB_API_KEY argument form", result.stderr)
        self.assertIn("execution_key_preserved=yes", result.stdout)
        self.assertNotIn(SENTINEL, result.stdout + result.stderr)

    def test_non_online_mode_still_fails_closed(self):
        result = self.run_setup(mode="offline")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("online W&B credentials", result.stderr)
        self.assertNotIn(SENTINEL, result.stdout + result.stderr)
