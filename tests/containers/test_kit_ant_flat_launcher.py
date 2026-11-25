"""Ant-Flat launchers: evaluation flags, seed plumbing and overlay selection."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TRUDI_LAUNCHER = ROOT / "containers/kit-trudi-ant-flat-base.sbatch"
PPO_LAUNCHER = ROOT / "containers/kit-train-ant-flat.sbatch"
AM_LAUNCHER = ROOT / "containers/kit-trudi-ant-flat-action-matching.sbatch"
KIT_RUN = ROOT / "containers/kit-run.sh"
EVAL_LAUNCHER = ROOT / "containers/kit-eval-ant-vs-ppo.sbatch"


class AntFlatLauncherTests(unittest.TestCase):
    def test_flat_safe_flags_are_fixed_python_arguments(self):
        launcher = TRUDI_LAUNCHER.read_text()
        command = launcher.split("python -u scripts/train_trudi_mjlab.py", 1)[1].split(
            "$TRUDI_ARGS &", 1
        )[0]
        arguments = shlex.split(command.replace("\\\n", ""), comments=True)
        for flag in ("--no-fix-evaluation-terrain", "--no-twist-metrics"):
            with self.subTest(flag=flag):
                self.assertIn(flag, arguments)

    def test_run_dir_carries_the_seed_not_a_hardcoded_s0(self):
        # The §4.1 display name carries the seed and scheduler uid. The run
        # directory uses that exact immutable name as its basename.
        launcher = TRUDI_LAUNCHER.read_text()
        self.assertIn('run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"', launcher)
        self.assertIn(
            'RUN_DIR="${RUN_DIR:-/workspace/logs/trudi/reverse/${TASK}/${run_name}}"',
            launcher,
        )
        self.assertIn('$(basename "$RUN_DIR")', launcher)

    def test_overlay_selection_is_a_closed_whitelist(self):
        launcher = TRUDI_LAUNCHER.read_text()
        self.assertIn(
            'TRUDI_CONFIG="${TRUDI_CONFIG:-configs/trudi/ant_flat.yaml}"', launcher
        )
        for allowed in (
            "configs/trudi/ant_flat.yaml",
            "configs/trudi/ant_flat_vs_ppo.yaml",
        ):
            with self.subTest(allowed=allowed):
                self.assertIn(allowed, launcher)

    def test_trudi_seed_reaches_trainer_banner_and_run_dir(self):
        launcher = TRUDI_LAUNCHER.read_text()
        self.assertIn('--seed "$SEED"', launcher)
        self.assertIn("seed=$SEED", launcher)
        self.assertIn('run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"', launcher)
        self.assertIn(
            'RUN_DIR="${RUN_DIR:-/workspace/logs/trudi/reverse/${TASK}/${run_name}}"',
            launcher,
        )


class ActionMatchingLauncherTests(unittest.TestCase):
    """Arm A3 launcher: overlay whitelist, seed, teacher, chained-leg plumbing.

    Everything the campaign varies rides the submitting shell's default ALL
    export (probe 7036809); the launcher must never carry an --export list,
    which the site's user-env retrieval requeue-holds.
    """

    @staticmethod
    def _code(launcher: str) -> str:
        """The launcher without comment lines, so the header's documentation of
        flags this launcher deliberately does NOT pass cannot match."""
        return "\n".join(
            line for line in launcher.splitlines() if not line.lstrip().startswith("#")
        )

    @staticmethod
    def _python_arguments(launcher: str) -> list[str]:
        command = launcher.split("python -u scripts/train_trudi_action_matching.py", 1)[
            1
        ].split("&", 1)[0]
        return shlex.split(command.replace("\\\n", " "))

    def setUp(self):
        self.launcher = AM_LAUNCHER.read_text()

    def test_no_export_anywhere(self):
        self.assertNotIn("--export", self._code(self.launcher))

    def test_overlay_selection_is_a_closed_whitelist(self):
        self.assertIn(
            'AM_CONFIG="${AM_CONFIG:-configs/trudi/action_matching_ant_flat.yaml}"',
            self.launcher,
        )
        for allowed in (
            "configs/trudi/action_matching_ant_flat.yaml",
            "configs/trudi/action_matching_ant_flat_vs_ppo.yaml",
        ):
            with self.subTest(allowed=allowed):
                self.assertIn(allowed, self.launcher)

    def test_teacher_path_is_required_from_the_submitting_shell(self):
        self.assertIn('TEACHER_PATH="${TEACHER_PATH:?', self.launcher)
        self.assertIn('--teacher "$TEACHER_PATH"', self.launcher)

    def test_seed_reaches_trainer_banner_and_run_dir(self):
        self.assertIn('--seed "$SEED"', self.launcher)
        self.assertIn("seed=$SEED", self.launcher)
        self.assertIn('run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"', self.launcher)
        self.assertIn(
            'RUN_DIR="${RUN_DIR:-/workspace/logs/trudi/action_matching/${TASK}/${run_name}}"',
            self.launcher,
        )

    def test_run_dir_override_for_chained_legs(self):
        self.assertIn('RUN_DIR="${RUN_DIR:-', self.launcher)
        # The python call consumes the override, not a local run_dir variable.
        self.assertIn('--run-dir "$RUN_DIR"', self.launcher)
        self.assertNotIn('--run-dir "$run_dir"', self.launcher)

    def test_resume_is_an_existence_checked_submit_shell_value(self):
        self.assertIn('RESUME="${RESUME:-}"', self.launcher)
        self.assertIn('[ ! -f "$resume_host" ]', self.launcher)
        self.assertIn('--resume "$RESUME"', self.launcher)

    def _run_resume_block(self, logs: Path, resume: str) -> subprocess.CompletedProcess:
        """Run the launcher's RESUME block alone under bash, as the node would
        after kit_launch_init has set LOGS."""
        block = self.launcher.split('RESUME="${RESUME:-}"', 1)[1].split("RUN_ALGO=", 1)[
            0
        ]
        script = (
            "set -euo pipefail\n"
            'RESUME="${RESUME:-}"\n'
            + block
            + 'printf "%s\\n" ${resume_args[@]+"${resume_args[@]}"}\n'
        )
        return subprocess.run(
            ["bash", "-c", script],
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "LOGS": str(logs),
                "RESUME": resume,
            },
            capture_output=True,
            text=True,
        )

    def test_resume_container_path_is_checked_on_the_host_through_logs(self):
        # Resume smoke 7060151: the host check tested the container path
        # /workspace/logs/..., which only exists inside the container.
        leg = "trudi/action_matching/Ant-Flat/ant-flat-am-7060115_s1000/model_final.pt"
        container_path = f"/workspace/logs/{leg}"
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            missing = self._run_resume_block(logs, container_path)
            self.assertEqual(missing.returncode, 1, missing.stderr)
            self.assertIn(f"host path {logs / leg}", missing.stderr)

            (logs / leg).parent.mkdir(parents=True)
            (logs / leg).write_bytes(b"")
            found = self._run_resume_block(logs, container_path)
            self.assertEqual(found.returncode, 0, found.stderr)
            # The trainer still receives the container path, not the host one.
            self.assertEqual(found.stdout.split(), ["--resume", container_path])

            # A host path that exists is still refused: the container cannot see it.
            host_path = self._run_resume_block(logs, str(logs / leg))
            self.assertEqual(host_path.returncode, 1)
            self.assertIn("container path under /workspace/logs/", host_path.stderr)

    def test_empty_resume_passes_no_resume_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run_resume_block(Path(tmp), "")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), [])

    def test_leg_cap_smoke_hook_reaches_the_trainer(self):
        self.assertIn('MAX_ITERATIONS="${MAX_ITERATIONS:-}"', self.launcher)
        self.assertIn('--max-iterations "$MAX_ITERATIONS"', self.launcher)

    def test_g1_only_flags_and_clocks_stay_out_of_the_trainer_call(self):
        arguments = self._python_arguments(self.launcher)
        for absent in (
            "--initial-episode-clocks",
            "--no-fix-evaluation-terrain",
            "--no-twist-metrics",
            "--curriculum-audit",
        ):
            with self.subTest(absent=absent):
                self.assertNotIn(absent, arguments)


class PpoSeedTests(unittest.TestCase):
    def test_launcher_defaults_the_seed_to_zero(self):
        launcher = PPO_LAUNCHER.read_text()
        self.assertIn('export SEED="${SEED:-0}"', launcher)

    def test_kit_run_maps_seed_to_trainer_flag_banner_and_name(self):
        # The PPO launcher forwards SEED to kit-run.sh; the seed reaches the
        # trainer (--agent.seed), the banner and the run name (kit-naming.sh's
        # s<seed>) through these two lines.
        run = KIT_RUN.read_text()
        self.assertIn('--agent.seed="$SEED"', run)
        self.assertIn("seed=$SEED", run)
        naming = (ROOT / "containers/kit-naming.sh").read_text()
        self.assertIn('seed="${SEED:-none}"', naming)
        self.assertIn("s${seed}", naming)


class GridEvalLauncherTests(unittest.TestCase):
    """The grid evaluation launcher runs the ppo, trudi and A3 am arms.

    The inner container script runs under bash with a stub `python` that logs
    its argv, so these tests pin the exact evaluator calls per arm without
    apptainer or a GPU.
    """

    SEED = "1000"
    CKPT_DIR = "/workspace/logs/run"
    OUT_DIR = "/workspace/logs/eval"
    GRID = [13_107_200 * point for point in range(1, 11)]

    def setUp(self):
        self.launcher = EVAL_LAUNCHER.read_text()

    def _eval_calls(self, arm: str) -> list[list[str]]:
        script = self.launcher.split("bash -ceu '", 1)[1].split("' wrapper", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            stub_dir = Path(tmp)
            log = stub_dir / "argv.log"
            stub = stub_dir / "python"
            stub.write_text(
                '#!/bin/bash\nprintf "%s\\x1f" "$@" >> "$ARGV_LOG"\necho >> "$ARGV_LOG"\n'
            )
            stub.chmod(0o755)
            result = subprocess.run(
                [
                    "bash",
                    "-ceu",
                    script,
                    "wrapper",
                    arm,
                    self.SEED,
                    self.CKPT_DIR,
                    self.OUT_DIR,
                ],
                env={
                    "PATH": f"{stub_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                    "ARGV_LOG": str(log),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return [
                line.rstrip("\x1f").split("\x1f")
                for line in log.read_text().splitlines()
            ]

    def _expected(
        self, arm: str, point: int, ckpt: str, transitions: int, extra: list[str]
    ):
        return [
            "scripts/eval_ppo_reference.py",
            "ant_flat",
            "--task",
            "Ant-Flat",
            "--episodes",
            "100",
            "--device",
            "cuda:0",
            "--no-fix-evaluation-terrain",
            "--no-twist-metrics",
            "--transitions",
            str(transitions),
            "--output",
            f"{self.OUT_DIR}/{arm}-s{self.SEED}-p{point}.json",
            *extra,
            "--checkpoint",
            ckpt,
        ]

    def test_arm_gate_accepts_the_three_arms_and_refuses_the_rest(self):
        gate = "case" + self.launcher.split("case", 1)[1].split("esac", 1)[0] + "esac\n"
        for arm, code in (
            ("ppo", 0),
            ("trudi", 0),
            ("am", 0),
            ("", 1),
            ("AM", 1),
            ("amx", 1),
        ):
            with self.subTest(arm=arm):
                result = subprocess.run(
                    ["bash", "-c", "set -euo pipefail\n" + gate],
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "ARM": arm},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, code, result.stderr)

    def test_ppo_calls_are_unchanged(self):
        expected = [
            self._expected(
                "ppo",
                point,
                f"{self.CKPT_DIR}/model_{100 * point}.pt",
                self.GRID[point - 1],
                [],
            )
            for point in range(1, 10)
        ]
        expected.append(
            self._expected("ppo", 10, f"{self.CKPT_DIR}/model_999.pt", 131_072_000, [])
        )
        self.assertEqual(self._eval_calls("ppo"), expected)

    def test_trudi_calls_are_unchanged(self):
        extra = [
            "--arm",
            "trudi",
            "--contract",
            "configs/eval_ant_flat_vs_ppo.yaml",
            "--training-seed",
            self.SEED,
        ]
        expected = [
            self._expected("trudi", point, f"{self.CKPT_DIR}/model_{t}.pt", t, extra)
            for point, t in enumerate(self.GRID, start=1)
        ]
        self.assertEqual(self._eval_calls("trudi"), expected)

    def test_am_evaluates_the_trudi_grid_through_the_a3_registry(self):
        # The action-matching runner names grid checkpoints by transitions, as
        # TruDi does (run dir ant-flat-am-7060115_s1000 holds model_13107200.pt).
        extra = [
            "--arm",
            "am",
            "--contract",
            "configs/eval_ant_flat_action_matching.yaml",
            "--training-seed",
            self.SEED,
        ]
        expected = [
            self._expected("am", point, f"{self.CKPT_DIR}/model_{t}.pt", t, extra)
            for point, t in enumerate(self.GRID, start=1)
        ]
        self.assertEqual(self._eval_calls("am"), expected)


if __name__ == "__main__":
    unittest.main()
