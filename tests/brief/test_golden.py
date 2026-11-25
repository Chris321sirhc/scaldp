"""Golden test: re-derive today's numbers from today's run dirs.

Compares the extractor, run with individual rough rows, against the reference
analyses the 2026-10-01 brief page was built from (kd-vs-control-numbers.json,
bv-numbers.json). With Chris's default row grouping (rough pooled) every
non-rough cell must still match; only the pooled rough cells may differ.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable


def main_logs() -> Path:
    """logs/ lives only in the main checkout; worktrees resolve it via git."""
    common = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return Path(common).parent / "logs"


LOGS = main_logs()
TRAIN = LOGS / "kit" / "2026-09-30-candidate-a-go2-mixed-rerun"
EVAL = LOGS / "kit" / "2026-10-01-go2-mixed-stratified-eval"
KD_NUMBERS = LOGS / "herdr-scratch" / "kd-rerun" / "kd-vs-control-numbers.json"
BV_NUMBERS = LOGS / "herdr-scratch" / "he51-eval" / "bv-numbers.json"

T = "144179200"


@unittest.skipUnless(
    TRAIN.is_dir() and EVAL.is_dir() and KD_NUMBERS.exists() and BV_NUMBERS.exists(),
    "today's run dirs are not on this machine",
)
class GoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.data_rows = cls._extract("--row-group", "rough=rows")
        cls.data_pooled = cls._extract()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def _extract(cls, *extra):
        out = Path(cls._tmp.name) / (f"data-{'-'.join(extra) or 'default'}.json")
        cmd = [
            PYTHON,
            str(ROOT / "scripts" / "brief" / "extract.py"),
            "--train-campaign",
            str(TRAIN),
            "--eval-campaign",
            str(EVAL),
            "--checkpoint-T",
            T,
            "--out",
            str(out),
            *extra,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return json.loads(out.read_text())

    def test_kd_vs_control_numbers(self):
        kd = json.loads(KD_NUMBERS.read_text())
        tr = self.data_rows["training"]
        keymap = {"KD": "kd0.01", "ctl": "control"}
        for arm, key in keymap.items():
            for sm in ("ODE", "SDE"):
                curve = tr["curves"][sm.lower()][key]
                self.assertAlmostEqual(
                    curve["mean"][-1], kd["agg144"][f"{arm}/{sm}"][0], places=9
                )
                self.assertAlmostEqual(
                    curve["sd"][-1], kd["agg144"][f"{arm}/{sm}"][1], places=9
                )
                self.assertEqual(
                    tr["peaks"][sm.lower()][key]["T"], kd["peak"][f"{arm}/{sm}"]
                )
                for fam in ("stairs", "slopes", "rough", "waves", "all"):
                    self.assertAlmostEqual(
                        curve["families_at_checkpoint"][fam]["mean"],
                        kd["fam"][f"2a|{sm}|{fam}"][0 if arm == "KD" else 1],
                        places=9,
                        msg=f"{arm}/{sm}/{fam}",
                    )
            gap = tr["ode_sde_gap"][key]
            for t, value in kd["gapmean"][arm].items():
                self.assertAlmostEqual(gap[t]["mean"], value, places=9)
            self.assertEqual(gap[T]["per_seed"], kd["gap144"][arm])
            eta = tr["eta"]["trudi/eta_bound/eta_max"]["arms"][key]["per_seed"]
            for i, seed in enumerate(("0", "1", "2")):
                nz, series = kd["nz"][f"{arm}{seed}"], eta[i]
                self.assertAlmostEqual(series["max_at_max_fraction"], nz[0], places=9)
                self.assertAlmostEqual(series["max_at_min_fraction"], nz[1], places=9)
                self.assertAlmostEqual(series["max_raw_minus_bounded"], nz[2], places=9)
                self.assertAlmostEqual(series["max"], nz[3], places=9)
                self.assertEqual(series["raw_equals_bounded"], nz[4])
                trend = kd["trend"][f"{arm}{seed}"]
                self.assertAlmostEqual(series["trend"]["mean_last"], trend[0], places=9)
                self.assertAlmostEqual(series["trend"]["mean_prev"], trend[1], places=9)
                self.assertAlmostEqual(
                    series["trend"]["slope_last"], trend[2], places=9
                )

    def test_bv_cells(self):
        bv = json.loads(BV_NUMBERS.read_text())
        cells = self.data_rows["experts"]["cells"]
        metmap = {
            "return_mean": ("defined", "return"),
            "command_progress_efficiency_mean": ("defined", "cpe"),
            "fall_rate": ("defined", "fall"),
            "return_excl_spawn": ("excl", "return"),
            "command_progress_efficiency_excl_spawn": ("excl", "cpe"),
            "fall_rate_excl_spawn": ("excl", "fall"),
        }
        armmap = {"kd": "kd0.01", "control": "control"}
        for sm in ("ode", "sde"):
            for fam in ("stairs", "slopes", "rough", "waves"):
                for row in (0, 3, 6, 9):
                    mine = cells[f"{sm}/{fam}/{row}"]
                    ref = bv["cells"][f"{sm}/{fam}/row_{row}"]
                    for arm, key in armmap.items():
                        a, r = mine["arms"][key], ref[arm]
                        for met, (grp, name) in metmap.items():
                            self.assertAlmostEqual(
                                a[grp][name]["mean"],
                                r[met]["mean"],
                                places=9,
                                msg=f"{sm}/{fam}/{row}/{arm}/{met}",
                            )
                            self.assertAlmostEqual(
                                a[grp][name]["sd"], r[met]["sd"], places=9
                            )
                        self.assertEqual(
                            a["spawn_terminated"],
                            [
                                x if x is not None else 0
                                for x in r["spawn_terminated"]["per_seed"]
                            ],
                        )
                        if f"{arm}_fraction_of_expert" in ref:
                            for met, fld in (
                                ("return_excl_spawn", "return"),
                                ("command_progress_efficiency_excl_spawn", "cpe"),
                            ):
                                self.assertAlmostEqual(
                                    a["fraction"][fld]["mean"],
                                    ref[f"{arm}_fraction_of_expert"][met]["mean"],
                                    places=9,
                                )
                    for ex, mode in (
                        ("experts-unclipped", "unclipped"),
                        ("experts-box", "box"),
                    ):
                        if ex not in ref:
                            continue
                        for met in metmap:
                            self.assertAlmostEqual(
                                mine["experts"][mode][met],
                                ref[ex][met],
                                places=9,
                                msg=f"{sm}/{fam}/{row}/{ex}/{met}",
                            )
                    self.assertEqual(
                        mine.get("expert_solving"), ref.get("expert_solving")
                    )
        self.assertEqual(self.data_rows["experts"]["sensitivity"], bv["sensitivity"])

    def test_pooled_rough_only_changes_rough(self):
        bv = json.loads(BV_NUMBERS.read_text())
        for sm in ("ode", "sde"):
            for fam in ("stairs", "slopes", "waves"):
                for row in (0, 3, 6, 9):
                    a = self.data_pooled["experts"]["cells"][f"{sm}/{fam}/{row}"]
                    r = bv["cells"][f"{sm}/{fam}/row_{row}"]
                    self.assertAlmostEqual(
                        a["arms"]["kd0.01"]["excl"]["return"]["mean"],
                        r["kd"]["return_excl_spawn"]["mean"],
                        places=9,
                    )
            rough = self.data_pooled["experts"]["cells"][f"{sm}/rough/all"]
            self.assertNotIn(f"{sm}/rough/0", self.data_pooled["experts"]["cells"])
            # pooling changed the rough numbers (Chris's change) — the pooled defined
            # mean is an episode-weighted merge, not any single row's mean
            row_means = [
                bv["cells"][f"{sm}/rough/row_{row}"]["kd"]["return_mean"]["mean"]
                for row in (0, 3, 6, 9)
            ]
            pooled_mean = rough["arms"]["kd0.01"]["defined"]["return"]["mean"]
            self.assertTrue(all(abs(pooled_mean - m) > 1e-9 for m in row_means))


if __name__ == "__main__":
    unittest.main()
