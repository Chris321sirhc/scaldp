"""H-E158 campaign: the six waves cells of selection 7837634, re-run under the spawn rule."""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "containers/kit/campaigns"
SLUG = "2026-10-22-go2-fwdscan-experts-waves-rescore"
SELECTION = "2026-10-18-go2-fwdscan-experts-selection"


def _env(**extra):
    env = {"PATH": os.defpath, "HOME": "/tmp/fwdscan-waves-rescore-test"}
    env.update(extra)
    return env


def _cell(slug, cell, name):
    code = f'set -euo pipefail\nsource "{CAMPAIGNS / (slug + ".env")}"\nv=CELL_{cell}_{name}\nprintf "%s" "${{!v}}"\n'
    result = subprocess.run(["bash", "-c", code], env=_env(), capture_output=True, text=True, check=False)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout


class FwdscanWavesRescoreCampaignTests(unittest.TestCase):
    def test_cells_repeat_the_selection_waves_cells_into_a_new_output_dir(self):
        for cell in range(6):
            with self.subTest(cell=cell):
                old = _cell(SELECTION, 18 + cell, "ARGS")
                new = _cell(SLUG, cell, "ARGS")
                self.assertIn(f"--output logs/{SLUG}/", new)
                self.assertEqual(new.replace(" --wandb --step 500072448 --training-iteration 5086", "").replace(SLUG, SELECTION), old)
                self.assertEqual(new.count("--wandb"), 1)
                self.assertEqual(new.count("--step 500072448"), 1)
                self.assertEqual(new.count("--training-iteration 5086"), 1)
                self.assertEqual(_cell(SLUG, cell, "TASK"), "go2_waves_g1cmd_fwdscan")

    def test_dry_run_renders_the_short_partition(self):
        result = subprocess.run(
            [str(ROOT / "containers/kit/submit.sh"), SLUG, "eval", "--dry-run"],
            cwd=ROOT, env=_env(SITE="kit", BASE="/tmp/fwr-base"),
            capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--partition=gpu_h100_short", "--time=00:30:00", "--array=0-5", f"eval-{SLUG}"):
            self.assertIn(flag, result.stdout)


if __name__ == "__main__":
    unittest.main()
