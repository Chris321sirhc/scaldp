"""Contract tests for the closed short A100 box-test launcher."""

from __future__ import annotations

import os
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "containers/kit-trudi-box-test.sbatch"
CONFIGS = {
    "identity": (ROOT / "configs/trudi/stairs_identity_tanhrate_boxtest.yaml", 0.0),
    "a": (ROOT / "configs/campaigns/2026-09-15-kneeankle-250m.yaml", 4.507085541303505),
    "b": (
        ROOT / "configs/trudi/stairs_kneeankle_capped_boxtest.yaml",
        2.997877831666494,
    ),
    "hiproll": (
        ROOT / "configs/campaigns/2026-09-15-kneeankle-hiproll-250m.yaml",
        6.0590307564472035,
    ),
}
CANONICAL_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


class BoxTestLauncherStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = LAUNCHER.read_text(encoding="utf-8")

    def test_scheduler_and_closed_array_contract(self) -> None:
        for fragment in (
            "#SBATCH --array=0-4",
            "#SBATCH --partition=gpu_a100_short",
            "#SBATCH --time=00:30:00",
            "#SBATCH --nodes=1",
            "#SBATCH --gres=gpu:1",
            'TASK="Unitree-G1-Stairs"',
            "SEED=0",
            "NUM_ENVS=4096",
            "ROLLOUT_STEPS=128",
            "export SCALDP_ACTION_TORQUE_FRACTION=0.25",
            "--profile canonical_reverse_base",
            "--device cuda:0",
            "--curriculum-audit --stop-on-signal",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.source)
        self.assertNotIn("--require-complete", self.source)
        self.assertNotIn("--resume", self.source)

    def test_header_names_all_five_cells(self) -> None:
        for fragment in (
            "This is a five-cell test array",
            "cell 3 is\n# the hip-roll box (knees, ankles and hip rolls) under the same training command",
            "cell 4 runs scripts/check_trudi_box_safety.py on the hip-roll box with\n# --position-gate report",
            "they ran as array\n# 6941911",
            "submitted with --array=3-4",
            "Its pass rule is defined at exactly 12\n# iterations",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.source)

    def test_cell_mapping_and_pins_are_literal(self) -> None:
        expected = {
            "0": (
                'ARM="identity"',
                'CONFIG="configs/trudi/stairs_identity_tanhrate_boxtest.yaml"',
                'EXPECT_LOG_DET="0.0"',
            ),
            "1": (
                'ARM="a"',
                'CONFIG="configs/campaigns/2026-09-15-kneeankle-250m.yaml"',
                'EXPECT_LOG_DET="4.507085541303505"',
            ),
            "2": (
                'ARM="b"',
                'CONFIG="configs/trudi/stairs_kneeankle_capped_boxtest.yaml"',
                'EXPECT_LOG_DET="2.997877831666494"',
            ),
            "3": (
                'ARM="hiproll"',
                'CONFIG="configs/campaigns/2026-09-15-kneeankle-hiproll-250m.yaml"',
                'EXPECT_LOG_DET="6.0590307564472035"',
                'ENTROPY_TARGET="109.9409692435528"',
            ),
            "4": (
                'ARM="hiproll-safety"',
                'KIND="safety"',
                'CONFIG="configs/campaigns/2026-09-15-kneeankle-hiproll-250m.yaml"',
                'EXPECT_LOG_DET="6.0590307564472035"',
                'ENTROPY_TARGET="109.9409692435528"',
            ),
        }
        case_body = self.source.split('case "${SLURM_ARRAY_TASK_ID:-}" in', 1)[1].split(
            "\nesac", 1
        )[0]
        for cell, fragments in expected.items():
            match = re.search(
                rf"  {cell}\)\n(?P<body>.*?)\n    ;;", case_body, re.DOTALL
            )
            if match is None:
                self.fail(f"missing array case branch {cell}")
            body = match.group("body")
            for fragment in fragments:
                with self.subTest(cell=cell, fragment=fragment):
                    self.assertIn(fragment, body)
            if cell != "4":
                self.assertNotIn("KIND=", body)
        self.assertLess(
            self.source.index('KIND="train"'),
            self.source.index('case "${SLURM_ARRAY_TASK_ID:-}" in'),
        )
        self.assertIn('--expect-action-bounds-log-det "$EXPECT_LOG_DET"', self.source)
        self.assertIn(
            "array index must be 0 (identity), 1 (a), 2 (b), 3 (hiproll) or 4 (hiproll safety check)",
            self.source,
        )

    def test_training_cells_run_the_unchanged_training_command(self) -> None:
        train = self.source.split("RUN_CMD=(python -u scripts/train_trudi_mjlab.py", 1)[
            1
        ].split("\nfi", 1)[0]
        for fragment in (
            '"$TASK"',
            '--config "$CONFIG"',
            "--profile canonical_reverse_base",
            '--expect-action-bounds-log-det "$EXPECT_LOG_DET"',
            '--device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" --max-iterations "$ITERATIONS"',
            '--video-every-n-evaluations "$VIDEO_EVERY"',
            "--curriculum-audit --stop-on-signal",
            '--run-dir "$run_dir"',
            '${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"}',
            '--run-name "$run_name"',
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, train)
        self.assertIn('"$SIF" \\\n  "${RUN_CMD[@]}" &', self.source)

    def test_safety_cell_runs_the_tracked_safety_tool_in_report_mode(self) -> None:
        safety = self.source.split(
            'if [[ "$KIND" == "safety" ]]; then\n  # The verdict', 1
        )[1].split("else", 1)[0]
        for fragment in (
            "RUN_CMD=(python -u scripts/check_trudi_box_safety.py",
            '--config "$CONFIG"',
            '--output "$run_dir"',
            '--expect-action-bounds-log-det "$EXPECT_LOG_DET"',
            '--device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" --max-iterations "$ITERATIONS"',
            "--position-gate report)",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, safety)
        self.assertNotIn("--position-gate record", self.source)
        self.assertNotIn("--position-gate abort", self.source)

    def test_iteration_default_bounds_and_cadence_math_are_closed(self) -> None:
        for fragment in (
            'ITERATIONS_RAW="${ITERATIONS-12}"',
            "ITERATIONS must be an integer in [1,24]",
            "ITERATIONS=$((10#$ITERATIONS_DECIMAL))",
            "if (( ITERATIONS >= 10 )); then",
            "VIDEO_EVERY=1",
            "VIDEO_EVERY=0",
            '--max-iterations "$ITERATIONS"',
            'if [[ "$KIND" == "safety" ]] && (( ITERATIONS != 12 )); then',
        ):
            self.assertIn(fragment, self.source)
        self.assertIn("At the default 12 iterations", self.source)
        self.assertIn("At 24 iterations, VIDEO_EVERY=1 records", self.source)
        self.assertIn("For 1–9", self.source)

    def test_wandb_source_lock_and_signal_forwarding_match_closed_launcher(
        self,
    ) -> None:
        for fragment in (
            'source "$REPO/containers/kit-launch-common.sh"',
            "kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry",
            "kit_log_args train_trudi_mjlab.py",
            '"${KIT_WANDB_ENV[@]}"',
            'export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"',
            "source_commit=$SOURCE_COMMIT",
            "trap forward_term TERM",
            'kill -TERM "$train_pid"',
            'wait "$train_pid"',
            'while kill -0 "$train_pid"',
        ):
            self.assertIn(fragment, self.source)

    def test_unique_run_names_and_directories_are_closed(self) -> None:
        # §4.1 identity (H-E31): the name comes from kit_run_name, the old
        # boxtest-… literal is the purpose token, and the run directory keeps
        # its arm-tagged layout.
        self.assertIn('RUN_PURPOSE="${RUN_PURPOSE:-ablation-boxtest}"', self.source)
        self.assertIn('run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"', self.source)
        self.assertIn('kit_export_wandb_fields "$TASK"', self.source)
        self.assertIn('--env WANDB_RUN_GROUP="$WANDB_RUN_GROUP"', self.source)
        self.assertIn(
            'run_dir="/workspace/logs/trudi/reverse/${TASK}/boxtest-${ARM}-stairs-${job}_${cell}_s${SEED}"',
            self.source,
        )
        self.assertIn(
            'job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"', self.source
        )
        self.assertIn('cell="${SLURM_ARRAY_TASK_ID}"', self.source)

    def test_seed_array_and_iteration_guards_precede_the_helper(self) -> None:
        helper = self.source.index('source "$REPO/containers/kit-launch-common.sh"')
        for guard in (
            "if [[ ${TRUDI_CURRICULUM_SEED+x} ]]",
            'case "${SLURM_ARRAY_TASK_ID:-}" in',
            'ITERATIONS_RAW="${ITERATIONS-12}"',
            'if [[ "$KIND" == "safety" ]] && (( ITERATIONS != 12 )); then',
        ):
            self.assertLess(self.source.index(guard), helper)

    def test_config_files_exist_and_resolve_to_pinned_logdets(self) -> None:
        for arm, (path, _) in CONFIGS.items():
            self.assertTrue(path.is_file(), f"missing required {arm} config: {path}")
        from scaldp.actions.bounds import resolve_action_bounds
        from scaldp.config import load_config

        loaded = {arm: load_config(path) for arm, (path, _) in CONFIGS.items()}
        for arm, (_, expected_log_det) in CONFIGS.items():
            bounds = resolve_action_bounds(
                loaded[arm]["diffusion"]["action_bounds"], 29
            )
            self.assertEqual(bounds.log_det, expected_log_det, arm)

    def test_box_configs_pin_canonical_order_and_identity_counts(self) -> None:
        for arm, (path, _) in CONFIGS.items():
            self.assertTrue(path.is_file(), f"missing required {arm} config: {path}")
        from scaldp.config import load_config

        loaded = {arm: load_config(path) for arm, (path, _) in CONFIGS.items()}
        for arm, config in loaded.items():
            spec = config["diffusion"]["action_bounds"]
            self.assertEqual(tuple(spec["joints"]), CANONICAL_JOINTS, arm)
            self.assertEqual(len(spec["b"]), 29, arm)
            self.assertEqual(len(spec["c"]), 29, arm)

        identity = loaded["identity"]["diffusion"]["action_bounds"]
        self.assertEqual(identity["b"], [0.0] * 29)
        self.assertEqual(identity["c"], [1.0] * 29)

        def nonidentity(spec: dict) -> set[str]:
            return {
                spec["joints"][index]
                for index, (b_value, c_value) in enumerate(zip(spec["b"], spec["c"]))
                if not (b_value == 0.0 and c_value == 1.0)
            }

        capped = loaded["b"]["diffusion"]["action_bounds"]
        self.assertEqual(
            nonidentity(capped),
            {
                "left_knee_joint",
                "left_ankle_pitch_joint",
                "right_knee_joint",
                "right_ankle_pitch_joint",
            },
        )
        self.assertTrue(
            all(
                capped["c"][capped["joints"].index(name)] <= 3.0
                for name in nonidentity(capped)
            )
        )

        hiproll = loaded["hiproll"]["diffusion"]["action_bounds"]
        self.assertEqual(
            nonidentity(hiproll),
            {
                "left_knee_joint",
                "right_knee_joint",
                "left_ankle_pitch_joint",
                "right_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "left_hip_roll_joint",
                "right_hip_roll_joint",
            },
        )

        baseline = dict(loaded["a"])
        for arm in ("identity", "b", "hiproll"):
            candidate = dict(loaded[arm])
            self.assertEqual(
                {key: value for key, value in candidate.items() if key != "diffusion"},
                {key: value for key, value in baseline.items() if key != "diffusion"},
                arm,
            )
            self.assertEqual(
                {
                    key: value
                    for key, value in candidate["diffusion"].items()
                    if key != "action_bounds"
                },
                {
                    key: value
                    for key, value in baseline["diffusion"].items()
                    if key != "action_bounds"
                },
                arm,
            )


class BoxTestLauncherGuardSubprocessTests(unittest.TestCase):
    def _run_before_helper(self, **updates: str) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment.pop("TRUDI_CURRICULUM_SEED", None)
        environment.pop("ITERATIONS", None)
        environment.update(updates)
        environment["REPO"] = str(ROOT / "does-not-exist-for-box-test")
        return subprocess.run(
            ["bash", str(LAUNCHER)],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_empty_seed_refuses_before_helper(self) -> None:
        result = self._run_before_helper(
            SLURM_ARRAY_TASK_ID="0", TRUDI_CURRICULUM_SEED=""
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("TRUDI_CURRICULUM_SEED must not be set", result.stderr)
        self.assertNotIn("kit-launch-common.sh", result.stderr)

    def test_invalid_array_id_refuses_before_helper(self) -> None:
        for value in ("5", "-1", "", "03", "hiproll"):
            with self.subTest(cell=value):
                result = self._run_before_helper(SLURM_ARRAY_TASK_ID=value)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("array index must be", result.stderr)
                self.assertNotIn("kit-launch-common.sh", result.stderr)

    def test_malformed_negative_decimal_and_overflow_iterations_refuse_before_helper(
        self,
    ) -> None:
        for value in (
            "",
            "abc",
            "-1",
            "0",
            "1.5",
            "25",
            "999999999999999999999999999999",
        ):
            with self.subTest(value=value):
                result = self._run_before_helper(
                    SLURM_ARRAY_TASK_ID="0", ITERATIONS=value
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("ITERATIONS must be an integer in [1,24]", result.stderr)
                self.assertNotIn("kit-launch-common.sh", result.stderr)

    def test_valid_iteration_values_and_default_reach_source_not_validation(
        self,
    ) -> None:
        cases = [
            ("default", None),
            ("1", "1"),
            ("9", "9"),
            ("10", "10"),
            ("12", "12"),
            ("24", "24"),
        ]
        for cell in ("0", "3"):
            for label, value in cases:
                with self.subTest(cell=cell, iterations=label):
                    updates = {"SLURM_ARRAY_TASK_ID": cell}
                    if value is not None:
                        updates["ITERATIONS"] = value
                    result = self._run_before_helper(**updates)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertNotIn(
                        "ITERATIONS must be an integer in [1,24]", result.stderr
                    )
                    self.assertIn("does-not-exist-for-box-test", result.stderr)

    def test_safety_cell_accepts_only_twelve_iterations(self) -> None:
        for value in ("1", "11", "13", "24"):
            with self.subTest(iterations=value):
                result = self._run_before_helper(
                    SLURM_ARRAY_TASK_ID="4", ITERATIONS=value
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(
                    "cell 4 (hiproll safety check) runs exactly 12 iterations",
                    result.stderr,
                )
                self.assertNotIn("does-not-exist-for-box-test", result.stderr)
        for updates in (
            {"SLURM_ARRAY_TASK_ID": "4"},
            {"SLURM_ARRAY_TASK_ID": "4", "ITERATIONS": "012"},
        ):
            with self.subTest(**updates):
                result = self._run_before_helper(**updates)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertNotIn("runs exactly 12 iterations", result.stderr)
                self.assertIn("does-not-exist-for-box-test", result.stderr)


if __name__ == "__main__":
    unittest.main()
