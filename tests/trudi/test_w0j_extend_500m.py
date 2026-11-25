"""Contract tests for the W-0j 250M -> 500M resume leg (containers/kit-trudi-w0j-extend-500m.sbatch)."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "containers/kit-trudi-w0j-extend-500m.sbatch"
ARMS = {
    "kneeankle": (
        "configs/campaigns/2026-09-15-kneeankle-250m.yaml",
        "stairs_kneeankle_tanhrate500m.yaml",
        4.507085541303505,
        6945319,
    ),
    "hiproll": (
        "configs/campaigns/2026-09-15-kneeankle-hiproll-250m.yaml",
        "stairs_kneeankle_hiproll_tanhrate500m.yaml",
        6.0590307564472035,
        6946218,
    ),
}


class W0jExtend500mTests(unittest.TestCase):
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
            "RESUME_CKPT_NAME=model_final.pt",
            "EXPECTED_ITERATIONS=954",
            "EXPECTED_BUDGET=500000000",
            "LEG_END=250085376",
            '--resume "$run_dir/$RESUME_CKPT_NAME"',
            "--initial-episode-clocks randomized",
            'TRUDI_STARTUP_DIAGNOSTICS="${run_dir}/training_start.json"',
            'TRUDI_CURRICULUM_SEED="/workspace/${CURRICULUM_SEED}"',
            "VERIFY_EVAL_COUNT=100",
            "VERIFY_MONITOR_COUNT=50",
            "VERIFY_CLIP_COUNT=50",
            'VERIFY_LEG_END_TRANSITIONS="$LEG_END"',
            "STOP_ARGS=(--require-complete)",
        ):
            self.assertIn(needle, launcher)
        for arm, (_, leg2, log_det, job) in ARMS.items():
            self.assertIn(f'CONFIG="configs/trudi/{leg2}"', launcher, arm)
            self.assertIn(f'EXPECT_LOG_DET="{log_det!r}"', launcher, arm)
            self.assertIn(f"RESUME_JOB_ID={job}", launcher, arm)
        # The full leg resumes in the leg-1 dir so artifacts append instead of forking.
        self.assertIn(
            'leg1_dir="trudi/reverse/${TASK}/${ARM}-full-stairs-${RESUME_JOB_ID}_s${SEED}"',
            launcher,
        )
        self.assertIn('run_rel="$leg1_dir"', launcher)

    def test_smoke_never_touches_the_leg1_run(self) -> None:
        launcher = LAUNCHER.read_text()
        smoke = launcher.split('if [ "$MODE" = smoke ]; then', 1)[1].split("else", 1)[0]
        self.assertIn("-extend-500m-smoke-", smoke)
        self.assertIn('cp "$LOGS/$leg1_dir/$RESUME_CKPT_NAME"', smoke)
        self.assertIn("--max-iterations", smoke)
        modes = launcher.split('case "${SMOKE:-0}" in', 1)[1].split("esac", 1)[0]
        self.assertIn("export WANDB_MODE=disabled", modes)
        smoke_mode, full_mode = modes.split("0)", 1)
        self.assertIn("VIDEO_EVERY=0", smoke_mode)
        self.assertIn("VIDEO_EVERY=2", full_mode)
        self.assertIn('--video-every-n-evaluations "$VIDEO_EVERY"', launcher)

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

        for arm, (_, leg2, _, _) in ARMS.items():
            stem = leg2.removesuffix(".yaml")
            seed = load_curriculum_seed(
                ROOT / f"configs/trudi/curriculum-seed/{stem}_seed.json"
            )
            self.assertEqual(seed["grid_shape"], [10, 20], arm)
            self.assertEqual(sum(map(sum, seed["occupancy"])), 4096, arm)
            self.assertEqual(seed["task_id"], "Unitree-G1-Stairs", arm)
            self.assertEqual(seed["source"]["kind"], "clip_sidecar", arm)
            self.assertEqual(seed["source"]["transition"], 250085376, arm)


if __name__ == "__main__":
    unittest.main()
