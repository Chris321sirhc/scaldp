"""KISSKI site, identity, resource, and replay contract for forward-scan PPO."""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-19-go2-fwdscan-experts-kisski"
CAMPAIGN = ROOT / "containers/kit/campaigns" / f"{SLUG}.env"
SMOKE_SLUG = f"{SLUG}-smoke"
SMOKE_CAMPAIGN = ROOT / "containers/kit/campaigns" / f"{SMOKE_SLUG}.env"
SUBMIT = ROOT / "containers/kit/submit.sh"
FAMILIES = (
    ("stairs", "Unitree-Go2-Stairs-G1Cmd-FwdScan"),
    ("slopes", "Unitree-Go2-Slopes-G1Cmd-FwdScan"),
    ("rough", "Unitree-Go2-Rough-G1Cmd-FwdScan"),
    ("waves", "Unitree-Go2-Waves-G1Cmd-FwdScan"),
)


def _clean_env(**extra: str) -> dict[str, str]:
    env = {"PATH": os.defpath, "HOME": "/tmp/fwdscan-kisski-campaign-test"}
    env.update(extra)
    return env


class ForwardScanKisskiCampaignTests(unittest.TestCase):
    def test_campaign_has_site_identity_budget_and_no_workspace_lookup(self) -> None:
        text = CAMPAIGN.read_text(encoding="utf-8")
        self.assertNotIn("ws_find", text)
        code = '''set -euo pipefail
source "$CAMPAIGN"
printf '%s\\n' "$CAMPAIGN|$PARTITION|$TIME|$ARRAY|$TERRAINS|$SEEDS|$NUM_ENVS|$RUN_ALGO|$RUN_PROFILE|$RUN_SITE|$ROBOT|$WANDB_MODE|$WANDB_KEY_FILE|$KISSKI_ACCOUNT|$KISSKI_GRES|$KISSKI_CPUS|$RUN_CAMPAIGN|$ARGS"
'''
        result = subprocess.run(
            ["bash", "-c", code],
            env=_clean_env(CAMPAIGN=str(CAMPAIGN)),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        fields = result.stdout.strip().split("|")
        self.assertEqual(fields[:17], [
            SLUG,
            "kisski",
            "12:00:00",
            "0-11",
            " ".join(task for _, task in FAMILIES),
            "0 1 2",
            "4096",
            "ppo",
            "go2-fwdscan",
            "kisski",
            "go2",
            "offline",
            "/dev/null",
            "kisski-agxcave",
            "gpu:A100:1",
            "16",
            SLUG,
        ])
        self.assertEqual(
            fields[17],
            "--eval-preflight configs/trudi/managed_go2_fwdscan_stairs_ppo_intent.yaml "
            "--agent.max-iterations=5087 --agent.save-interval=509",
        )
        self.assertIn("5.5 h", text)
        self.assertIn("11.88 h", text)

    def test_each_array_cell_replays_kit_family_and_seed_cadence(self) -> None:
        for cell in range(12):
            with self.subTest(cell=cell):
                family, seed = divmod(cell, 3)
                expected_family, expected_task = FAMILIES[family]
                code = '''set -euo pipefail
source "$CAMPAIGN"
. "$NAMING"
read -r -a tasks <<< "$TERRAINS"
read -r -a seeds <<< "$SEEDS"
TASK="${tasks[$((SLURM_ARRAY_TASK_ID / ${#seeds[@]}))]}"
SEED="${seeds[$((SLURM_ARRAY_TASK_ID % ${#seeds[@]}))]}"
printf '%s|%s|%s|%s|%s\\n' "$TASK" "$SEED" "$ARGS" "$RUN_CAMPAIGN" "$(kit_run_name "$TASK")"
'''
                result = subprocess.run(
                    ["bash", "-c", code],
                    env=_clean_env(
                        CAMPAIGN=str(CAMPAIGN),
                        NAMING=str(ROOT / "containers/kit-naming.sh"),
                        SLURM_ARRAY_JOB_ID="424242",
                        SLURM_ARRAY_TASK_ID=str(cell),
                    ),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                task, actual_seed, args, run_campaign, run_name = result.stdout.strip().split("|")
                self.assertEqual(task, expected_task)
                self.assertEqual(actual_seed, str(seed))
                self.assertIn(f"managed_go2_fwdscan_{expected_family}_ppo_intent.yaml", args)
                self.assertTrue(args.endswith("--agent.max-iterations=5087 --agent.save-interval=509"))
                self.assertEqual(run_campaign, SLUG)
                self.assertTrue(run_name.endswith(f"-kisski-job424242-{cell}"))
                self.assertNotEqual(run_name, run_name.replace("-kisski-job", "-job"))

    def test_kisski_dry_run_renders_a100_account_wall_and_unique_run_slug(self) -> None:
        result = subprocess.run(
            [str(SUBMIT), SLUG, "ppo", "--dry-run"],
            cwd=ROOT,
            env=_clean_env(SITE="kisski", PROJECT="/tmp/fwdscan-kisski-project"),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--array=0-11", result.stdout)
        self.assertIn("--partition=kisski", result.stdout)
        self.assertIn("--time=12:00:00", result.stdout)
        self.assertIn("--gres=gpu:A100:1", result.stdout)
        self.assertIn("--account=kisski-agxcave", result.stdout)
        self.assertIn(f"ppo-{SLUG}", result.stdout)
        self.assertNotIn("2026-10-18-go2-fwdscan-experts", result.stdout)

    def test_smoke_replay_and_dry_run_render_the_bounded_mig_cell(self) -> None:
        replay = '''set -euo pipefail
source "$CAMPAIGN"
printf '%s\\n' "$CAMPAIGN|$RUN_CAMPAIGN|$RUN_SITE|$PARTITION|$KISSKI_GRES|$TIME|$ARRAY|$NUM_ENVS|$RUN_PURPOSE|$VIDEO|$ARGS"
'''
        result = subprocess.run(
            ["bash", "-c", replay],
            env=_clean_env(CAMPAIGN=str(SMOKE_CAMPAIGN)),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        fields = result.stdout.strip().split("|")
        self.assertEqual(fields[:10], [
            SMOKE_SLUG,
            SMOKE_SLUG,
            "kisski",
            "grete:interactive",
            "gpu:3g.40gb:1",
            "00:30:00",
            "0-0",
            "64",
            "smoke",
            "True",
        ])
        self.assertEqual(
            fields[10],
            "--eval-preflight configs/trudi/managed_go2_fwdscan_stairs_ppo_intent.yaml "
            "--agent.max-iterations=3 --agent.save-interval=1 --video-length=24",
        )

        dry_run = subprocess.run(
            [str(SUBMIT), SMOKE_SLUG, "ppo", "--dry-run"],
            cwd=ROOT,
            env=_clean_env(SITE="kisski", PROJECT="/tmp/fwdscan-kisski-project"),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(dry_run.returncode, 0, dry_run.stderr)
        self.assertIn("--partition=grete:interactive", dry_run.stdout)
        self.assertIn("--gres=gpu:3g.40gb:1", dry_run.stdout)
        self.assertIn("--time=00:30:00", dry_run.stdout)
        self.assertIn("--array=0-0", dry_run.stdout)
        self.assertIn(f"ppo-{SMOKE_SLUG}", dry_run.stdout)


if __name__ == "__main__":
    unittest.main()
