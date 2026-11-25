"""Contract tests for the W-0j knee-and-ankle campaign, migrated from its launcher."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "containers/kit/campaigns/2026-09-15-kneeankle-250m.env"
# The comparison leg (job 6945319) stays byte-for-byte identical
# (docs/plans/hiproll-box.md). The overlay and record moved with plan 06-code Batch E
# and keep their digests; the launcher's as-run bytes (sha256
# 6d35e6640780478096164227040d38aa5eea2130a04de7c1cf673846124cd586) live at commit
# 0a2dc96 after the migration deleted it.
COMPARISON_SHA256 = {
    "configs/campaigns/2026-09-15-kneeankle-250m.yaml": "c50a40eaa3d42a0c011133317b7700c467648d3c02e4d0b7cf3917e7eb07ea65",
    "configs/campaigns/derived/stairs_knee_ankle_box_2026-09-15.json": "dfbc281b2cd643aedace716f036ad991df381856b3596d94fbfbc82acdf387f3",
}


class KneeAnkleLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = ENV.read_text(encoding="utf-8")

    def test_the_launcher_is_gone_and_the_header_keeps_the_binding_plan(self) -> None:
        self.assertFalse((ROOT / "containers/kit-trudi-kneeankle-250m.sbatch").exists())
        self.assertIn("docs/plans/W0j-knee-ankle-arm.md", self.env)
        self.assertIn("Appendix 2026-09-15", self.env)

    def test_task_route_box_and_budget_are_closed(self) -> None:
        for fragment in (
            'TASK="Unitree-G1-Stairs"',
            'CONFIG="configs/campaigns/2026-09-15-kneeankle-250m.yaml"',
            'SEED="0"',
            'NUM_ENVS="4096"',
            'ROLLOUT_STEPS="128"',
            "--expect-action-bounds-log-det 4.507085541303505",
            'SCALDP_ACTION_TORQUE_FRACTION="0.25"',
            'PROFILE="canonical_reverse_base"',
            "--require-complete",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.env)
        self.assertEqual(4096 * 128 * 477, 250_085_376)

    def test_the_full_leg_requires_completion_and_the_smoke_shape_stays_recorded(
        self,
    ) -> None:
        exports = self.env.split("# Submit:", 1)[1]
        self.assertIn("--require-complete", exports)
        self.assertNotIn("--max-iterations", exports)
        self.assertIn("--max-iterations 24", self.env)

    def test_no_resume_or_clock_randomization_route_exists(self) -> None:
        self.assertNotIn("--resume", self.env)
        self.assertNotIn("--initial-episode-clocks", self.env)
        self.assertNotIn("TRUDI_CURRICULUM_SEED", self.env)

    def test_resources_and_run_identity_are_the_campaign_convention(self) -> None:
        for fragment in (
            'PARTITION="gpu_h100"',
            'TIME="08:00:00"',
            'RUN_ALGO="trudi-base"',
            "containers/kit/submit.sh 2026-09-15-kneeankle-250m train",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.env)

    def test_knee_ankle_comparison_files_are_unchanged(self) -> None:
        for path, digest in COMPARISON_SHA256.items():
            with self.subTest(path=path):
                self.assertEqual(
                    hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest
                )


if __name__ == "__main__":
    unittest.main()
