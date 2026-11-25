"""Contract tests for the W-0i 250M -> 500M resume leg (containers/kit-trudi-box-arms-extend-500m.sbatch)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "containers/kit-trudi-box-arms-extend-500m.sbatch"
ARMS = {
    "teacherbox": (
        "configs/campaigns/2026-09-14-box-arms-250m-teacherbox-tanhrate.yaml",
        "stairs_teacherbox_tanhrate500m.yaml",
        15.618156843436758,
        1,
    ),
    "rom": (
        "configs/campaigns/2026-09-14-box-arms-250m-rom-tanhrate.yaml",
        "stairs_rom_tanhrate500m.yaml",
        39.422677237722475,
        2,
    ),
}


class BoxArmsExtend500mTests(unittest.TestCase):
    def test_500m_configs_differ_from_250m_only_in_the_budget(self) -> None:
        from scaldp.config import load_config

        for arm, (leg1, leg2, _, _) in ARMS.items():
            first = load_config(ROOT / leg1)
            second = load_config(ROOT / "configs/trudi" / leg2)
            self.assertEqual(first["training"]["total_transitions"], 250_000_000, arm)
            self.assertEqual(second["training"]["total_transitions"], 500_000_000, arm)
            second["training"]["total_transitions"] = 250_000_000
            self.assertEqual(first, second, arm)

    def test_launcher_pins_resume_contract(self) -> None:
        launcher = LAUNCHER.read_text()
        for needle in (
            "#SBATCH --array=0-1",
            "#SBATCH --time=08:00:00",
            "RESUME_JOB_ID=6923947",
            "RESUME_CKPT_NAME=model_final.pt",
            "EXPECTED_ITERATIONS=954",
            "EXPECTED_BUDGET=500000000",
            "LEG_END=250085376",
            "--require-complete",
            '--resume "$run_dir/$RESUME_CKPT_NAME"',
            'TRUDI_CURRICULUM_SEED="/workspace/${CURRICULUM_SEED}"',
            "VERIFY_EVAL_COUNT=100",
            "VERIFY_MONITOR_COUNT=50",
            "VERIFY_CLIP_COUNT=50",
            'VERIFY_LEG_END_TRANSITIONS="$LEG_END"',
        ):
            self.assertIn(needle, launcher)
        for arm, (_, leg2, log_det, eval_gap) in ARMS.items():
            self.assertIn(f'CONFIG="configs/trudi/{leg2}"', launcher, arm)
            self.assertIn(f'EXPECT_LOG_DET="{log_det!r}"', launcher, arm)
            self.assertIn(f"EVAL_GAP={eval_gap}", launcher, arm)
        # The run dir stays the leg-1 dir so artifacts append instead of forking.
        self.assertIn(
            "box-arms-full-${ARM}-tanhrate-${RESUME_JOB_ID}_${array_cell}_s${SEED}",
            launcher,
        )

    def test_launcher_log_dets_match_the_resolved_boxes(self) -> None:
        from scaldp.actions.bounds import resolve_action_bounds
        from scaldp.config import load_config

        for arm, (_, leg2, log_det, _) in ARMS.items():
            config = load_config(ROOT / "configs/trudi" / leg2)
            self.assertEqual(
                resolve_action_bounds(config["diffusion"]["action_bounds"], 29).log_det,
                log_det,
                arm,
            )

    def test_curriculum_seeds_load_and_hold_the_full_population(self) -> None:
        from scaldp.envs.curriculum_seed import load_curriculum_seed

        for arm in ARMS:
            seed = load_curriculum_seed(
                ROOT
                / f"configs/trudi/curriculum-seed/stairs_{arm}_tanhrate500m_seed.json"
            )
            self.assertEqual(seed["grid_shape"], [10, 20], arm)
            self.assertEqual(sum(map(sum, seed["occupancy"])), 4096, arm)
            self.assertEqual(seed["source"]["kind"], "clip_sidecar", arm)
            self.assertEqual(seed["source"]["transition"], 250085376, arm)


if __name__ == "__main__":
    unittest.main()
