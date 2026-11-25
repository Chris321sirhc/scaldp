"""H-E157 re-score of the 9 earlier grid checkpoints, design cells 21-41 on KISSKI."""

from __future__ import annotations

import re
import subprocess
import unittest

from tests.containers.test_waves_rescore_campaign import ROOT, SUBMIT, _env, _source

SLUG = "2026-10-22-go2-depth-final-waves-rescore-earlier"
EARLIER = (15204352, 30146560, 45088768, 60030976, 75235328, 90177536, 105119744, 120061952, 135004160)
JOBS = 48
RUN = re.compile(
    r"^/workspace/logs/2026-10-17-go2-depth-final-mixed/go2-depth\.g1cmd\."
    r"(trudi-base|trudi-action-matching)-mixed-uniformnoise-s(\d)-job16783128-(\d+)$"
)


class EarlierRescoreCampaignTests(unittest.TestCase):
    def pairs(self, array_cell):
        args = _source(SLUG, f'"$CELL_{array_cell}_ARGS"').split()
        self.assertEqual(args[0::4], ["--run-dir"] * (len(args) // 4))
        self.assertEqual(args[2::4], ["--checkpoints"] * (len(args) // 4))
        out = []
        for run, checkpoints in zip(args[1::4], args[3::4]):
            algo, seed, cell = RUN.search(run).groups()
            cell = int(cell)
            self.assertEqual(int(seed), cell % 3)
            self.assertEqual(algo, "trudi-action-matching" if cell % 21 >= 12 else "trudi-base")
            out += [(cell, int(t)) for t in checkpoints.split(",")]
        return out

    def test_every_earlier_checkpoint_of_cells_21_to_41_once_16_cells_a_job(self):
        fields = _source(
            SLUG, '"$CAMPAIGN|$RUN_CAMPAIGN|$TASK|$ENTRY_POINT|$RUN_PURPOSE|$RUN_SITE|$TIME|$ARRAY|$PARTITION|$KISSKI_GRES|$KISSKI_CPUS"'
        ).split("|")
        self.assertEqual(fields, [
            SLUG, SLUG, "Unitree-Go2-Rough-G1Cmd-Depth", "eval_waves_rescore.py", "repair",
            "kisski", "00:30:00", f"0-{JOBS - 1}", "kisski", "gpu:A100:1", "16",
        ])
        seen = []
        for array_cell in range(JOBS):
            pairs = self.pairs(array_cell)
            # 4 checkpoints x 4 mixed rows: 16 cells, 18m43 (16807938_0), 24m38 worst seen.
            self.assertLessEqual(len(pairs), 4)
            seen += pairs
        self.assertEqual(seen, [(cell, t) for cell in range(21, 42) for t in EARLIER])
        self.assertEqual(_source(SLUG, f'"${{CELL_{JOBS}_ARGS:-none}}"'), "none")

    def test_sif_matches_the_final_rescore(self):
        self.assertEqual(
            _source(SLUG, '"$SIF"'),
            _source("2026-10-22-go2-depth-final-waves-rescore", '"$SIF"'),
        )
        self.assertIn("884d534d", _source(SLUG, '"$SIF"'))

    def test_dry_run_renders_kisski_a100_and_the_array(self):
        result = subprocess.run(
            [str(SUBMIT), SLUG, "eval", "--dry-run"], cwd=ROOT,
            env=_env(SITE="kisski", PROJECT="/tmp/wr-project"),
            capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--partition=kisski", "--gres=gpu:A100:1", "--cpus-per-task=16",
                     "--time=00:30:00", f"--array=0-{JOBS - 1}", f"eval-{SLUG}"):
            self.assertIn(flag, result.stdout)
        self.assertNotIn("grete", result.stdout)


if __name__ == "__main__":
    unittest.main()
