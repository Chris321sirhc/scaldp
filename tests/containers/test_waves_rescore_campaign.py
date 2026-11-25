"""H-E157 re-score campaigns: bounded short-partition jobs over the 42 final runs, two per job."""

from __future__ import annotations

import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBMIT = ROOT / "containers/kit/submit.sh"
SITES = {
    "kisski": ("2026-10-22-go2-depth-final-waves-rescore", range(21, 42), 16783128),
    "kit": ("2026-10-22-go2-depth-final-waves-rescore-kit", range(0, 21), 7840267),
}
RUN = re.compile(
    r"/workspace/logs/2026-10-17-go2-depth-final-mixed/go2-depth\.g1cmd\."
    r"(trudi-base|trudi-action-matching)-mixed-uniformnoise-s(\d)-job(\d+)-(\d+)$"
)


def _env(**extra):
    env = {"PATH": os.defpath, "HOME": "/tmp/waves-rescore-campaign-test"}
    env.update(extra)
    return env


def _source(slug, expression):
    code = f'set -euo pipefail\nsource "$CAMPAIGN_FILE"\nprintf "%s\\n" {expression}\n'
    result = subprocess.run(
        ["bash", "-c", code],
        env=_env(CAMPAIGN_FILE=str(ROOT / "containers/kit/campaigns" / f"{slug}.env")),
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout.strip()


class WavesRescoreCampaignTests(unittest.TestCase):
    def test_each_site_covers_its_design_cells_two_runs_per_job(self):
        for site, (slug, cells, job) in SITES.items():
            with self.subTest(site=site):
                fields = _source(
                    slug, '"$CAMPAIGN|$RUN_CAMPAIGN|$TASK|$ENTRY_POINT|$RUN_PURPOSE|$RUN_SITE|$TIME|$ARRAY"'
                ).split("|")
                self.assertEqual(fields, [
                    slug, slug, "Unitree-Go2-Rough-G1Cmd-Depth", "eval_waves_rescore.py",
                    "repair", site, "00:30:00", "0-10",
                ])
                seen = []
                for array_cell in range(11):
                    args = _source(slug, f'"$CELL_{array_cell}_ARGS"').split()
                    runs = args[1::2]
                    # 8 cells a run at <= 73 s (KISSKI 16782154_1): two runs fit 00:30:00.
                    self.assertEqual(args[0::2], ["--run-dir"] * (1 if array_cell == 10 else 2))
                    for run in runs:
                        algo, seed, run_job, cell = RUN.search(run).groups()
                        cell = int(cell)
                        self.assertEqual(int(run_job), job)
                        self.assertEqual(int(seed), cell % 3)
                        am = cell % 21 >= 12
                        self.assertEqual(algo, "trudi-action-matching" if am else "trudi-base")
                        seen.append(cell)
                self.assertEqual(seen, list(cells))

    def test_kisski_runs_on_the_receipted_kit_provenance_sif(self):
        slug = SITES["kisski"][0]
        self.assertEqual(
            _source(slug, '"$SIF"'),
            "/mnt/vast-kisski/projects/kisski-agxcave/scaldp/unitree-rl-mjlab-cu126-kit-884d534d.sif",
        )

    def test_dry_runs_render_the_short_partitions(self):
        expected = {
            "kisski": ("--partition=kisski", "--gres=gpu:A100:1", "--cpus-per-task=16"),
            "kit": ("--partition=gpu_h100_short", "--gres=gpu:1"),
        }
        for site, (slug, _, _) in SITES.items():
            with self.subTest(site=site):
                extra = {"SITE": site}
                extra.update({"PROJECT": "/tmp/wr-project"} if site == "kisski" else {"BASE": "/tmp/wr-base"})
                result = subprocess.run(
                    [str(SUBMIT), slug, "eval", "--dry-run"], cwd=ROOT, env=_env(**extra),
                    capture_output=True, text=True, check=False, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                for flag in expected[site] + ("--time=00:30:00", "--array=0-10"):
                    self.assertIn(flag, result.stdout)
                # grete:interactive does not mount $PROJECT; no MIG slice either.
                self.assertNotIn("grete", result.stdout)
                self.assertNotIn("3g.40gb", result.stdout)
                self.assertIn(f"eval-{slug}", result.stdout)


if __name__ == "__main__":
    unittest.main()
