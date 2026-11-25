"""Golden test for the kd_influence block (gap C, brief CE 2026-10-01).

Re-derives the KD-influence numbers of the 2026-10-02 report from the real
09-30 rerun dirs and compares them against the reference analysis in
logs/herdr-scratch/kd-influence/numbers.json (extract_kd_influence.py).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_golden import LOGS, ROOT, PYTHON  # noqa: E402

TRAIN = LOGS / "kit" / "2026-09-30-candidate-a-go2-mixed-rerun"
REFERENCE = LOGS / "herdr-scratch" / "kd-influence" / "numbers.json"
KD_SHARE = "trudi/teacher/guided_kd/grad/kd_share_postclip"
COSINE = "trudi/teacher/guided_kd/grad/cosine_q_kd"
ETA_MAX = "trudi/eta_bound/eta_max"


@unittest.skipUnless(
    TRAIN.is_dir() and REFERENCE.exists(), "today's run dirs are not on this machine"
)
class KdInfluenceGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        out = Path(cls._tmp.name) / "data.json"
        subprocess.run(
            [
                PYTHON,
                str(ROOT / "scripts" / "brief" / "extract.py"),
                "--train-campaign",
                str(TRAIN),
                "--checkpoint-T",
                "144179200",
                "--out",
                str(out),
            ],
            check=True,
            capture_output=True,
        )
        cls.block = json.loads(out.read_text())["training"]["kd_influence"]
        cls.ref = json.loads(REFERENCE.read_text())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def ref_medians(self, group: str, key: str) -> dict:
        entry = self.ref["groups"][group][key]
        return {
            int(r.rsplit("-s", 1)[1]): v for r, v in entry["per_run_median"].items()
        }

    def check_series(self, arm_key: str, json_key: str, ref_group: str, ref_key: str):
        ref = self.ref_medians(ref_group, ref_key)
        entry = self.block[arm_key][json_key]["median"]
        for seed, value in ref.items():
            self.assertAlmostEqual(
                entry["per_seed"][seed],
                value,
                places=6,
                msg=f"{arm_key}/{json_key}/seed{seed}",
            )
        self.assertAlmostEqual(
            entry["mean"],
            self.ref["groups"][ref_group][ref_key]["mean_of_medians"],
            places=6,
            msg=f"{arm_key}/{json_key}/mean",
        )
        self.assertAlmostEqual(
            entry["sd"],
            self.ref["groups"][ref_group][ref_key]["std"],
            places=6,
            msg=f"{arm_key}/{json_key}/sd",
        )

    def test_kd_share_medians(self):
        self.check_series("kd0.01", KD_SHARE, "go2mixed-kd", "grad/kd_share_postclip")

    def test_cosine_q_kd_medians(self):
        self.check_series("kd0.01", COSINE, "go2mixed-kd", "grad/cosine_q_kd")

    def test_eta_max_medians(self):
        self.check_series("kd0.01", ETA_MAX, "go2mixed-kd", "eta_max")
        self.check_series("control", ETA_MAX, "go2mixed-kd0", "eta_max")

    def test_teacher_distance_final_and_ratio(self):
        pattern = re.compile(r"^go2mixed-kd0?-s\d+$")
        ref = {
            name: self.ref["runs"][name]["eval_final"]["teacher_action_distance_mean"]
            for name in self.ref["runs"]
            if pattern.match(name)
        }
        kd_finals = self.block["kd0.01"]["teacher_action_distance_final"]
        ctl_finals = self.block["control"]["teacher_action_distance_final"]
        for name, value in ref.items():
            arm, seed = name.rsplit("-s", 1)
            finals = kd_finals if arm == "go2mixed-kd" else ctl_finals
            self.assertAlmostEqual(finals[seed]["mean"], value, places=9, msg=name)
        kd_mean = sum(v["mean"] for v in kd_finals.values()) / len(kd_finals)
        ctl_mean = sum(v["mean"] for v in ctl_finals.values()) / len(ctl_finals)
        self.assertAlmostEqual(
            kd_mean / ctl_mean,
            self.ref["lambda_response"]["go2_mixed"]["ratio_kd_over_kd0"],
            places=9,
        )

    def test_share_prediction_linear_in_lambda(self):
        share = self.block["kd0.01"][KD_SHARE]
        self.assertAlmostEqual(
            share["predicted_linear"]["value"], share["median"]["mean"], places=9
        )
        self.assertAlmostEqual(
            share["predicted_linear"]["slope_per_lambda"],
            share["median"]["mean"] / 0.01,
            places=9,
        )

    def test_control_has_no_kd_series(self):
        control = self.block["control"]
        self.assertIsNone(control[KD_SHARE]["median"]["mean"])
        self.assertIsNone(control[COSINE]["median"]["mean"])


if __name__ == "__main__":
    unittest.main()
