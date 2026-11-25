from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LAUNCHERS = (
    ROOT / "containers/kit-launch-common.sh",
    ROOT / "containers/kit-trudi-action-matching-preflight.sh",
    ROOT / "containers/kit-trudi-action-matching-run.sh",
    ROOT / "containers/kit-trudi-action-matching-smoke.sbatch",
    ROOT / "containers/kit-trudi-action-matching-monitor-smoke.sbatch",
    ROOT / "containers/kit-trudi-action-matching-overnight.sbatch",
    ROOT / "containers/kit-trudi-action-matching-stairs-overnight.sbatch",
    ROOT / "containers/kit-trudi-action-matching-stairs-extend-500m.sbatch",
)


class KitActionMatchingLauncherTests(unittest.TestCase):
    def test_all_dedicated_shell_surfaces_parse(self) -> None:
        result = subprocess.run(
            ["bash", "-n", *(str(path) for path in LAUNCHERS)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_logger_args_match_the_action_matching_cli_and_unknowns_fail(self) -> None:
        command = (
            "source containers/kit-launch-common.sh; "
            "WANDB_MODE=offline WANDB_PROJECT=mjlab TRUDI_WANDB_PROJECT=mjlab; "
            "kit_log_args train_trudi_action_matching.py; "
            'test "${KIT_LOG_ARGS[0]}" = --wandb; '
            'test "${KIT_LOG_ARGS[1]}" = --wandb-project; '
            "! kit_log_args unknown-entry.py"
        )
        result = subprocess.run(
            ["bash", "-c", command], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_smoke_and_overnight_share_the_dedicated_run_surface(self) -> None:
        for name in (
            "kit-trudi-action-matching-smoke.sbatch",
            "kit-trudi-action-matching-overnight.sbatch",
        ):
            text = (ROOT / "containers" / name).read_text(encoding="utf-8")
            self.assertIn("kit-trudi-action-matching-run.sh", text)
            self.assertIn("#SBATCH --gres=gpu:1", text)
        overnight = (ROOT / "containers/kit-trudi-action-matching-run.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("TOTAL_TRANSITIONS=250000000", overnight)
        self.assertIn("CHECKPOINT_INTERVAL=5000000", overnight)
        self.assertIn("EVALUATION_INTERVAL=5000000", overnight)
        self.assertIn('NUM_ENVS="${NUM_ENVS:-4096}"', overnight)
        overnight_sbatch = (
            ROOT / "containers/kit-trudi-action-matching-overnight.sbatch"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --time=08:00:00", overnight_sbatch)
        self.assertIn("250M transitions", overnight_sbatch)

    def test_stairs_overnight_selects_stairs_config_and_terrain(self) -> None:
        launcher = (ROOT / "containers/kit-trudi-action-matching-run.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "smoke|monitor-smoke|overnight|stairs-overnight|w0g-smoke", launcher
        )
        self.assertIn('CONFIG="configs/trudi/action_matching_stairs.yaml"', launcher)
        self.assertIn('RUN_TERRAIN="stairs"', launcher)
        self.assertIn('CONFIG="configs/trudi/action_matching_student.yaml"', launcher)
        self.assertIn("  overnight)\n", launcher)
        self.assertIn("  stairs-overnight)\n    CONFIG=", launcher)
        overnight_block = launcher.split("  overnight)\n", 1)[1].split(
            "  stairs-overnight)", 1
        )[0]
        stairs_block = launcher.split("  stairs-overnight)\n", 1)[1].split("esac", 1)[0]
        self.assertNotIn("action_matching_stairs.yaml", overnight_block)
        for setting in (
            "TOTAL_TRANSITIONS=250000000",
            "CHECKPOINT_INTERVAL=5000000",
            "EVALUATION_INTERVAL=5000000",
            "VIDEO_EVERY=2",
        ):
            self.assertIn(setting, overnight_block)
            self.assertIn(setting, stairs_block)

    def test_stairs_overnight_sbatch_wrapper_has_dedicated_resources_and_mode(
        self,
    ) -> None:
        wrapper = (
            ROOT / "containers/kit-trudi-action-matching-stairs-overnight.sbatch"
        ).read_text(encoding="utf-8")
        self.assertIn("250M stairs-only action-matching", wrapper)
        self.assertIn("not faithful teacher", wrapper)
        self.assertIn("smoke gate", wrapper)
        self.assertIn("no-pending-job/source-sync checks", wrapper)
        self.assertIn(
            "mkdir -p slurm-logs && sbatch containers/kit-trudi-action-matching-stairs-overnight.sbatch",
            wrapper,
        )
        for resource in (
            "#SBATCH --partition=gpu_h100",
            "#SBATCH --nodes=1",
            "#SBATCH --gres=gpu:1",
            "#SBATCH --cpus-per-task=24",
            "#SBATCH --time=08:00:00",
            "#SBATCH --signal=B:TERM@60",
            "#SBATCH --output=slurm-logs/%x-%j.out",
            "#SBATCH --error=slurm-logs/%x-%j.out",
        ):
            self.assertIn(resource, wrapper)
        self.assertIn("#SBATCH --job-name=trudi-action-match-stairs-overnight", wrapper)
        self.assertIn('kit-trudi-action-matching-run.sh" stairs-overnight', wrapper)

    def test_monitor_smoke_crosses_the_first_fixed_monitor_boundary(self) -> None:
        launcher = (ROOT / "containers/kit-trudi-action-matching-run.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("smoke|monitor-smoke|overnight", launcher)
        self.assertIn("monitor-smoke)", launcher)
        self.assertIn("ITERATIONS=20", launcher)
        self.assertIn("CHECKPOINT_INTERVAL=5000000", launcher)
        self.assertIn("EVALUATION_INTERVAL=5000000", launcher)
        self.assertIn("VIDEO_EVERY=2", launcher)
        self.assertIn('NUM_ENVS="${NUM_ENVS:-4096}"', launcher)
        monitor_smoke = (
            ROOT / "containers/kit-trudi-action-matching-monitor-smoke.sbatch"
        ).read_text(encoding="utf-8")
        self.assertIn("#SBATCH --partition=dev_gpu_h100", monitor_smoke)
        self.assertIn("#SBATCH --time=00:30:00", monitor_smoke)
        self.assertIn('kit-trudi-action-matching-run.sh" monitor-smoke', monitor_smoke)
        self.assertNotIn("--disable-monitor-current", monitor_smoke)

    def test_recovery_resume_and_monitor_override_arguments(self) -> None:
        launcher = (ROOT / "containers/kit-trudi-action-matching-run.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('RESUME="${RESUME:-}"', launcher)
        self.assertIn('RUN_DIR="${RUN_DIR:-}"', launcher)
        self.assertIn('if [ -n "$RESUME" ] && [ -z "$RUN_DIR" ]; then', launcher)
        self.assertIn('run_dir="$(dirname "$RESUME")"', launcher)
        self.assertIn('args+=(--resume "$RESUME")', launcher)
        self.assertIn("ACTION_MATCHING_DISABLE_MONITOR", launcher)
        self.assertIn("args+=(--disable-monitor-current)", launcher)
        self.assertIn('--run-name "$RUN_NAME"', launcher)

    def test_direct_apptainer_launchers_cannot_bypass_layout_guard(self) -> None:
        excluded = {"kit-preflight.sh", "kit-wandb-sync.sh"}
        launchers = []
        for path in sorted((ROOT / "containers").glob("kit-*.sh")):
            text = path.read_text(encoding="utf-8")
            if "apptainer exec --nv" in text and path.name not in excluded:
                launchers.append(path)
        for path in sorted((ROOT / "containers").glob("kit-*.sbatch")):
            text = path.read_text(encoding="utf-8")
            if "apptainer exec --nv" in text:
                launchers.append(path)

        self.assertTrue(launchers)
        for path in launchers:
            text = path.read_text(encoding="utf-8")
            if "kit_go2_depth_stairs_init" in text:
                self.assertIn(
                    'source "$REPO/containers/kit-go2-depth-stairs-common.sh"', text
                )
                common = (ROOT / "containers/kit-go2-depth-stairs-common.sh").read_text(
                    encoding="utf-8"
                )
                self.assertIn('source "$REPO/containers/kit-launch-common.sh"', common)
                self.assertIn('kit_launch_init "$@" || return $?', common)
                init = "kit_go2_depth_stairs_init"
            else:
                init = "kit_launch_init"
            self.assertIn(
                init,
                text,
                f"{path.relative_to(ROOT)} must use the shared host guard before Apptainer",
            )
            self.assertLess(text.index(init), text.index("apptainer exec --nv"))

    def test_layout_guard_rejects_import_risk_without_mutating(self) -> None:
        common = ROOT / "containers/kit-launch-common.sh"
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            (repo / "trudi").mkdir()
            (repo / "mjlab.py").write_text("# stale copy\n", encoding="utf-8")
            before = sorted(path.name for path in repo.iterdir())
            command = f"source {common}; REPO={repo}; kit_host_layout_guard"
            result = subprocess.run(
                ["bash", "-c", command], capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("mjlab.py", result.stderr)
            self.assertIn(
                "rsync -a --exclude='.git' --exclude='__pycache__' containers/",
                result.stderr,
            )
            self.assertEqual(before, sorted(path.name for path in repo.iterdir()))

    def test_layout_guard_accepts_known_repository_directories(self) -> None:
        common = ROOT / "containers/kit-launch-common.sh"
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            for name in (
                "containers",
                "scripts",
                "configs",
                "trudi",
                "unitree_rl_mjlab",
            ):
                (repo / name).mkdir()
            command = f"source {common}; REPO={repo}; kit_host_layout_guard"
            result = subprocess.run(
                ["bash", "-c", command], capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_layout_guard_accepts_committed_document_archive(self) -> None:
        common = ROOT / "containers/kit-launch-common.sh"
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            (repo / "archive" / "docs-stale").mkdir(parents=True)
            (repo / "archive" / "docs-stale" / "README.md").write_text(
                "Archived repository documentation.\n", encoding="utf-8"
            )
            command = f"source {common}; REPO={repo}; kit_host_layout_guard"
            result = subprocess.run(
                ["bash", "-c", command], capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_layout_guard_still_rejects_unexpected_identifier_directory(self) -> None:
        common = ROOT / "containers/kit-launch-common.sh"
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            (repo / "archive" / "docs-stale").mkdir(parents=True)
            (repo / "unexpected_pkg").mkdir()
            command = f"source {common}; REPO={repo}; kit_host_layout_guard"
            result = subprocess.run(
                ["bash", "-c", command], capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("unexpected_pkg/", result.stderr)


STUB_COMMON = """\
kit_host_layout_guard() { :; }
kit_launch_init() { :; }
kit_log_args() { :; }
kit_run_name() { echo "stub-run"; }
kit_export_wandb_fields() {
  WANDB_RUN_GROUP=stub-group
  WANDB_JOB_TYPE=stub-algo
  WANDB_TAGS=stub:tag
  export WANDB_RUN_GROUP WANDB_JOB_TYPE WANDB_TAGS
}
WANDB_MODE="${WANDB_MODE:-offline}"
KIT_WANDB_ENV=(--env WANDB_MODE="$WANDB_MODE")
KIT_TMP_BIND=()
KIT_LOG_ARGS=()
LOGS="${LOGS:?}"
CACHE="${CACHE:?}"
SIF="${SIF:?}"
"""
STUB_PREFLIGHT = ":\n"
STUB_APPTAINER = """\
#!/bin/bash
printf '%s\\n' "$@" > "${APPTAINER_STUB_ARGS:?}"
exit 0
"""


class _StubLauncherHarness(unittest.TestCase):
    """Executes the run script against a stub repository (no-op guard, preflight and
    `apptainer`), so each case observes the real argument vector the trainer would
    receive without spending a GPU or an allocation."""

    # Every launcher knob a case may set; the harness clears them so the caller's shell
    # cannot leak into a case.
    KNOBS = (
        "BOX_CONFIG",
        "EXPECT_LOG_DET",
        "ACTION_BOUNDS",
        "ARM",
        "RESUME",
        "RUN_DIR",
        "RUN_NAME",
        "NUM_ENVS",
        "TRUDI_CURRICULUM_SEED",
        "TRUDI_STARTUP_DIAGNOSTICS",
        "SMOKE",
        "SLURM_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
    )

    @classmethod
    def setUpClass(cls) -> None:
        if cls is _StubLauncherHarness:
            raise unittest.SkipTest("harness base class")
        cls._temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._temporary.cleanup)
        cls.scratch = Path(cls._temporary.name)
        cls.repo = cls.scratch / "repo"
        (cls.repo / "containers").mkdir(parents=True)
        (cls.repo / "containers/kit-launch-common.sh").write_text(
            STUB_COMMON, encoding="utf-8"
        )
        (cls.repo / "containers/kit-trudi-action-matching-preflight.sh").write_text(
            STUB_PREFLIGHT, encoding="utf-8"
        )
        # The run script derives the §4.1 name's task from the config's
        # top-level task_id (H-E31), so every config the modes select has to
        # exist in the stub repo and carry one.
        for name in (
            "action_matching_student.yaml",
            "action_matching_stairs.yaml",
            "action_matching_stairs_kneeankle_box250m.yaml",
            "action_matching_stairs_hiproll_box250m.yaml",
        ):
            config = cls.repo / "configs" / "trudi" / name
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text("task_id: Unitree-G1-Rough\n", encoding="utf-8")
        cls.bin = cls.scratch / "bin"
        cls.bin.mkdir()
        stub = cls.bin / "apptainer"
        stub.write_text(STUB_APPTAINER, encoding="utf-8")
        stub.chmod(0o755)
        cls.stub_args = cls.scratch / "apptainer-args.txt"

    def _run(self, mode: str, **variables: str) -> subprocess.CompletedProcess:
        environment = dict(os.environ)
        for name in self.KNOBS:
            environment.pop(name, None)
        environment.update(
            REPO=str(self.repo),
            PATH=f"{self.bin}{os.pathsep}{environment.get('PATH', '')}",
            LOGS=str(self.scratch / "logs"),
            CACHE=str(self.scratch / "cache"),
            SIF=str(self.scratch / "stub.sif"),
            APPTAINER_STUB_ARGS=str(self.stub_args),
            WANDB_MODE="offline",
        )
        # A case's own variables win, so a case can set WANDB_MODE.
        environment.update(variables)
        return subprocess.run(
            ["bash", str(ROOT / "containers/kit-trudi-action-matching-run.sh"), mode],
            capture_output=True,
            text=True,
            env=environment,
            timeout=120,
        )

    def _apptainer_args(self) -> list[str]:
        return self.stub_args.read_text(encoding="utf-8").splitlines()

    def _trainer_args(self) -> list[str]:
        args = self._apptainer_args()
        return args[args.index("scripts/train_trudi_action_matching.py") :]

    def _container_env(self) -> list[str]:
        args = self._apptainer_args()
        return [args[index + 1] for index, value in enumerate(args) if value == "--env"]


class KitBoxedStairsGateTests(_StubLauncherHarness):
    """W3d: no boxed stairs run starts without its log-det pin; default modes unchanged."""

    def test_boxed_stairs_smoke_without_a_pin_is_refused(self) -> None:
        result = self._run("stairs-box-smoke")
        self.assertEqual(result.returncode, 2)
        self.assertIn("EXPECT_LOG_DET", result.stderr)

    def test_boxed_stairs_smoke_carries_the_default_boxed_config_and_pin(self) -> None:
        result = self._run("stairs-box-smoke", EXPECT_LOG_DET="4.507085541303505")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._trainer_args()
        self.assertIn("--config", args)
        self.assertEqual(
            args[args.index("--config") + 1],
            "configs/trudi/action_matching_stairs_kneeankle_box250m.yaml",
        )
        self.assertEqual(
            args[args.index("--expect-action-bounds-log-det") + 1], "4.507085541303505"
        )
        self.assertNotIn("--action-bounds", args)

    def test_box_config_selects_the_arm_on_the_boxed_smoke(self) -> None:
        result = self._run(
            "stairs-box-smoke",
            BOX_CONFIG="configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
            EXPECT_LOG_DET="6.0590307564472035",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._trainer_args()
        self.assertEqual(
            args[args.index("--config") + 1],
            "configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
        )
        self.assertEqual(
            args[args.index("--expect-action-bounds-log-det") + 1], "6.0590307564472035"
        )

    def test_stairs_overnight_override_without_a_pin_is_refused(self) -> None:
        result = self._run(
            "stairs-overnight",
            BOX_CONFIG="configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("EXPECT_LOG_DET", result.stderr)

    def test_stairs_overnight_override_carries_the_pin(self) -> None:
        result = self._run(
            "stairs-overnight",
            BOX_CONFIG="configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
            EXPECT_LOG_DET="6.0590307564472035",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._trainer_args()
        self.assertEqual(
            args[args.index("--config") + 1],
            "configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
        )
        self.assertEqual(
            args[args.index("--expect-action-bounds-log-det") + 1], "6.0590307564472035"
        )

    def test_box_config_is_refused_outside_the_stairs_modes(self) -> None:
        result = self._run(
            "smoke",
            BOX_CONFIG="configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("BOX_CONFIG", result.stderr)

    def test_a_pin_without_a_box_is_still_refused_on_default_modes(self) -> None:
        result = self._run("stairs-overnight", EXPECT_LOG_DET="0.0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("w0g-smoke", result.stderr)

    def test_default_smoke_command_is_unchanged(self) -> None:
        result = self._run("smoke")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._trainer_args()
        self.assertEqual(
            args[args.index("--config") + 1],
            "configs/trudi/action_matching_student.yaml",
        )
        self.assertNotIn("--action-bounds", args)
        self.assertNotIn("--expect-action-bounds-log-det", args)

    def test_default_stairs_overnight_command_is_unchanged(self) -> None:
        result = self._run("stairs-overnight")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._trainer_args()
        self.assertEqual(
            args[args.index("--config") + 1],
            "configs/trudi/action_matching_stairs.yaml",
        )
        self.assertNotIn("--action-bounds", args)
        self.assertNotIn("--expect-action-bounds-log-det", args)

    def test_the_sbatch_routes_boxed_submits_and_documents_the_knobs(self) -> None:
        wrapper = (
            ROOT / "containers/kit-trudi-action-matching-smoke.sbatch"
        ).read_text(encoding="utf-8")
        self.assertIn("BOX_CONFIG", wrapper)
        self.assertIn("EXPECT_LOG_DET", wrapper)
        self.assertIn("--partition=dev_gpu_h100", wrapper)
        self.assertIn("mode=stairs-box-smoke", wrapper)
        self.assertIn('kit-trudi-action-matching-run.sh" "$mode"', wrapper)


EXTEND_ARMS = {
    "kneeankle": (
        "configs/trudi/action_matching_stairs_kneeankle_box250m.yaml",
        "4.507085541303505",
        "stairs-overnight-w3d-kd-kneeankle-250m-job6948951",
    ),
    "hiproll": (
        "configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
        "6.0590307564472035",
        "stairs-overnight-w3d-kd-hiproll-250m-job6948952",
    ),
}


class KitActionMatchingExtend500mTests(_StubLauncherHarness):
    """The W3d 250M -> 500M resume leg is closed: one ARM knob, everything else pinned."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        for arm, (_config, _pin, run) in EXTEND_ARMS.items():
            checkpoint = (
                cls.scratch / "logs/trudi/action_matching" / run / "model_final.pt"
            )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(f"leg-1 checkpoint {arm}".encode())
            seed = (
                cls.repo
                / f"configs/trudi/curriculum-seed/action_matching_stairs_{arm}_box500m_seed.json"
            )
            seed.parent.mkdir(parents=True, exist_ok=True)
            seed.write_text("{}\n", encoding="utf-8")

    def test_each_arm_resumes_its_own_leg_one_run_with_seed_and_clocks(self) -> None:
        for arm, (config, pin, run) in EXTEND_ARMS.items():
            with self.subTest(arm=arm):
                result = self._run("stairs-extend-500m", ARM=arm)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = self._trainer_args()
                run_dir = f"/workspace/logs/trudi/action_matching/{run}"
                expected = {
                    "--config": config,
                    "--expect-action-bounds-log-det": pin,
                    "--resume": f"{run_dir}/model_final.pt",
                    "--run-dir": run_dir,
                    "--run-name": f"w3d-kd-{arm}-250m",
                    "--num-envs": "4096",
                    "--seed": "0",
                    "--total-transitions": "500000000",
                    "--checkpoint-interval-transitions": "5000000",
                    "--evaluation-interval-transitions": "5000000",
                    "--video-every-n-evaluations": "2",
                    "--initial-episode-clocks": "randomized",
                }
                for flag, value in expected.items():
                    self.assertEqual(args[args.index(flag) + 1], value, flag)
                self.assertNotIn("--max-iterations", args)
                self.assertNotIn("--action-bounds", args)
                self.assertNotIn("--disable-monitor-current", args)
                self.assertIn("--stop-on-signal", args)
                env = self._container_env()
                self.assertIn(
                    "TRUDI_CURRICULUM_SEED=/workspace/configs/trudi/curriculum-seed/"
                    f"action_matching_stairs_{arm}_box500m_seed.json",
                    env,
                )
                self.assertIn(
                    f"TRUDI_STARTUP_DIAGNOSTICS={run_dir}/training_start.json", env
                )
                self.assertIn("RUN_TERRAIN=stairs", env)

    def test_the_committed_seed_files_exist_for_both_arms(self) -> None:
        for arm in EXTEND_ARMS:
            path = (
                ROOT
                / f"configs/trudi/curriculum-seed/action_matching_stairs_{arm}_box500m_seed.json"
            )
            self.assertTrue(path.is_file(), path)

    def test_missing_or_unknown_arm_is_refused(self) -> None:
        for variables in ({}, {"ARM": "teacherbox"}):
            with self.subTest(**variables):
                result = self._run("stairs-extend-500m", **variables)
                self.assertEqual(result.returncode, 2)
                self.assertIn("ARM=kneeankle or ARM=hiproll", result.stderr)

    def test_pinned_knobs_refuse_overrides(self) -> None:
        overrides = {
            "RESUME": "/workspace/logs/other/model_final.pt",
            "RUN_DIR": "/workspace/logs/other",
            "RUN_NAME": "other",
            "BOX_CONFIG": "configs/trudi/action_matching_stairs_hiproll_box250m.yaml",
            "ACTION_BOUNDS": "teacher",
            "EXPECT_LOG_DET": "6.0590307564472035",
            "NUM_ENVS": "2048",
        }
        for name, value in overrides.items():
            with self.subTest(knob=name):
                result = self._run(
                    "stairs-extend-500m", ARM="kneeankle", **{name: value}
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(name, result.stderr)

    def test_the_matching_pin_is_accepted(self) -> None:
        result = self._run(
            "stairs-extend-500m", ARM="hiproll", EXPECT_LOG_DET="6.0590307564472035"
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_checkpoint_refuses_before_apptainer(self) -> None:
        run = EXTEND_ARMS["kneeankle"][2]
        checkpoint = (
            self.scratch / "logs/trudi/action_matching" / run / "model_final.pt"
        )
        checkpoint.rename(checkpoint.with_suffix(".moved"))
        self.addCleanup(lambda: checkpoint.with_suffix(".moved").rename(checkpoint))
        self.stub_args.unlink(missing_ok=True)
        result = self._run("stairs-extend-500m", ARM="kneeankle")
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing", result.stderr)
        self.assertFalse(self.stub_args.exists())

    def test_other_modes_carry_no_seed_and_no_clocks(self) -> None:
        for mode in ("smoke", "stairs-overnight"):
            with self.subTest(mode=mode):
                result = self._run(mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("--initial-episode-clocks", self._trainer_args())
                self.assertFalse(
                    any(
                        value.startswith(
                            ("TRUDI_CURRICULUM_SEED", "TRUDI_STARTUP_DIAGNOSTICS")
                        )
                        for value in self._container_env()
                    )
                )

    def test_num_envs_is_honoured_outside_the_resume_leg(self) -> None:
        result = self._run("stairs-overnight", NUM_ENVS="2048")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._trainer_args()
        self.assertEqual(args[args.index("--num-envs") + 1], "2048")
        self.assertIn("num_envs=2048", result.stdout)
        result = self._run("smoke")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._trainer_args()
        self.assertEqual(args[args.index("--num-envs") + 1], "4096")

    def test_malformed_num_envs_is_refused(self) -> None:
        for value in ("0", "abc", "-4", "04096"):
            with self.subTest(value=value):
                result = self._run("stairs-overnight", NUM_ENVS=value)
                self.assertEqual(result.returncode, 2)
                self.assertIn("NUM_ENVS", result.stderr)

    def test_sbatch_maps_cells_to_arms_and_the_resume_mode(self) -> None:
        wrapper = (
            ROOT / "containers/kit-trudi-action-matching-stairs-extend-500m.sbatch"
        ).read_text(encoding="utf-8")
        for resource in (
            "#SBATCH --array=0-1",
            "#SBATCH --partition=gpu_h100",
            "#SBATCH --gres=gpu:1",
            "#SBATCH --cpus-per-task=24",
            "#SBATCH --time=08:00:00",
            "#SBATCH --signal=B:TERM@60",
            "#SBATCH --output=slurm-logs/%x-%A_%a.out",
        ):
            self.assertIn(resource, wrapper)
        self.assertIn("0) ARM=kneeankle ;;", wrapper)
        self.assertIn("1) ARM=hiproll ;;", wrapper)
        self.assertIn('kit-trudi-action-matching-run.sh" "$MODE"', wrapper)
        self.assertIn("500,170,752 transitions", wrapper)
        cases = (
            ("0", None, "kneeankle", "stairs-extend-500m"),
            ("1", None, "hiproll", "stairs-extend-500m"),
            ("0", "0", "kneeankle", "stairs-extend-500m"),
            ("0", "1", "kneeankle", "stairs-extend-500m-smoke"),
            ("1", "1", "hiproll", "stairs-extend-500m-smoke"),
            ("2", None, None, None),
            ("0", "yes", None, None),
        )
        for cell, smoke, arm, mode in cases:
            with self.subTest(cell=cell, smoke=smoke):
                environment = dict(os.environ)
                for name in self.KNOBS:
                    environment.pop(name, None)
                environment.update(
                    REPO=str(self.repo),
                    SLURM_ARRAY_TASK_ID=cell,
                    PATH=f"{self.bin}{os.pathsep}{environment.get('PATH', '')}",
                )
                if smoke is not None:
                    environment["SMOKE"] = smoke
                # Route the wrapper's exec to a probe that reports the mode and ARM.
                probe = self.repo / "containers/kit-trudi-action-matching-run.sh"
                probe.write_text('echo "mode=$1 arm=${ARM:-}"\n', encoding="utf-8")
                self.addCleanup(probe.unlink, missing_ok=True)
                result = subprocess.run(
                    [
                        "bash",
                        str(
                            ROOT
                            / "containers/kit-trudi-action-matching-stairs-extend-500m.sbatch"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                    env=environment,
                    timeout=60,
                )
                if arm is None:
                    self.assertEqual(result.returncode, 1)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), f"mode={mode} arm={arm}")

    # -- stairs-extend-500m-smoke ------------------------------------------------------

    def _smoke_dir(self, arm: str, job: str) -> tuple[str, Path]:
        container = f"/workspace/logs/trudi/action_matching/stairs-extend-500m-smoke-w3d-kd-{arm}-job{job}"
        return container, self.scratch / container.removeprefix("/workspace/")

    def _leg1_listing(self) -> dict[str, list[str]]:
        root = self.scratch / "logs/trudi/action_matching"
        return {
            run: sorted(path.name for path in (root / run).iterdir())
            for _config, _pin, run in EXTEND_ARMS.values()
        }

    def test_smoke_resumes_a_copy_in_its_own_dir_with_seed_clocks_and_wandb_off(
        self,
    ) -> None:
        for index, (arm, (config, pin, run)) in enumerate(EXTEND_ARMS.items()):
            with self.subTest(arm=arm):
                job = f"70000{index}"
                before = self._leg1_listing()
                result = self._run(
                    "stairs-extend-500m-smoke", ARM=arm, SLURM_JOB_ID=job
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                container_dir, host_dir = self._smoke_dir(arm, job)
                leg1_host = self.scratch / "logs/trudi/action_matching" / run
                self.assertNotEqual(host_dir, leg1_host)
                # The copy is byte-identical and the leg-1 dir gained nothing.
                self.assertEqual(
                    (host_dir / "model_final.pt").read_bytes(),
                    (leg1_host / "model_final.pt").read_bytes(),
                )
                self.assertEqual(self._leg1_listing(), before)
                args = self._trainer_args()
                expected = {
                    "--config": config,
                    "--expect-action-bounds-log-det": pin,
                    "--resume": f"{container_dir}/model_final.pt",
                    "--run-dir": container_dir,
                    "--run-name": f"w3d-kd-{arm}-extend-500m-smoke-job{job}",
                    "--num-envs": "4096",
                    "--seed": "0",
                    "--max-iterations": "480",
                    "--total-transitions": "500000000",
                    "--checkpoint-interval-transitions": "5000000",
                    "--evaluation-interval-transitions": "5000000",
                    "--initial-episode-clocks": "randomized",
                }
                for flag, value in expected.items():
                    self.assertEqual(args[args.index(flag) + 1], value, flag)
                self.assertNotIn(run, " ".join(args))
                self.assertNotIn("--wandb", args)
                env = self._container_env()
                self.assertIn("WANDB_MODE=disabled", env)
                self.assertIn(
                    "TRUDI_CURRICULUM_SEED=/workspace/configs/trudi/curriculum-seed/"
                    f"action_matching_stairs_{arm}_box500m_seed.json",
                    env,
                )
                self.assertIn(
                    f"TRUDI_STARTUP_DIAGNOSTICS={container_dir}/training_start.json",
                    env,
                )

    def test_smoke_overrides_a_caller_wandb_mode(self) -> None:
        result = self._run(
            "stairs-extend-500m-smoke",
            ARM="kneeankle",
            SLURM_JOB_ID="700010",
            WANDB_MODE="online",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WANDB_MODE=disabled", self._container_env())
        self.assertIn("wandb_mode=disabled", result.stdout)

    def test_the_full_leg_keeps_wandb_and_runs_to_budget(self) -> None:
        result = self._run("stairs-extend-500m", ARM="kneeankle")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WANDB_MODE=offline", self._container_env())
        self.assertNotIn("--max-iterations", self._trainer_args())

    def test_disabled_wandb_passes_no_logger_flags_to_the_trainer(self) -> None:
        # The real kit_log_args: with W&B disabled the trainer gets no --wandb, so the
        # logger never initialises and never reattaches the checkpoint's run id.
        command = "source containers/kit-launch-common.sh; WANDB_MODE=disabled; kit_log_args train_trudi_action_matching.py; test ${#KIT_LOG_ARGS[@]} -eq 0"
        result = subprocess.run(
            ["bash", "-c", command], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_smoke_refuses_to_overwrite_an_existing_smoke_checkpoint(self) -> None:
        first = self._run(
            "stairs-extend-500m-smoke", ARM="hiproll", SLURM_JOB_ID="700020"
        )
        self.assertEqual(first.returncode, 0, first.stderr)
        self.stub_args.unlink()
        second = self._run(
            "stairs-extend-500m-smoke", ARM="hiproll", SLURM_JOB_ID="700020"
        )
        self.assertEqual(second.returncode, 1)
        self.assertIn("refusing to overwrite", second.stderr)
        self.assertFalse(self.stub_args.exists())

    def test_smoke_without_the_leg_one_checkpoint_copies_nothing(self) -> None:
        run = EXTEND_ARMS["hiproll"][2]
        checkpoint = (
            self.scratch / "logs/trudi/action_matching" / run / "model_final.pt"
        )
        checkpoint.rename(checkpoint.with_suffix(".moved"))
        self.addCleanup(lambda: checkpoint.with_suffix(".moved").rename(checkpoint))
        self.stub_args.unlink(missing_ok=True)
        result = self._run(
            "stairs-extend-500m-smoke", ARM="hiproll", SLURM_JOB_ID="700030"
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing", result.stderr)
        self.assertFalse(self._smoke_dir("hiproll", "700030")[1].exists())
        self.assertFalse(self.stub_args.exists())

    def test_smoke_pins_refuse_overrides(self) -> None:
        for name, value in (
            ("RESUME", "/workspace/logs/other/model_final.pt"),
            ("RUN_DIR", EXTEND_ARMS["kneeankle"][2]),
            ("RUN_NAME", "w3d-kd-kneeankle-250m"),
            ("EXPECT_LOG_DET", "6.0590307564472035"),
            ("NUM_ENVS", "16"),
        ):
            with self.subTest(knob=name):
                result = self._run(
                    "stairs-extend-500m-smoke",
                    ARM="kneeankle",
                    SLURM_JOB_ID="700040",
                    **{name: value},
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(name, result.stderr)
        self.assertFalse(self._smoke_dir("kneeankle", "700040")[1].exists())

    def test_smoke_stops_short_of_every_artifact_slot(self) -> None:
        launcher = (ROOT / "containers/kit-trudi-action-matching-run.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("ITERATIONS=480", launcher)
        per_iteration = 4096 * 128
        self.assertEqual(477 * per_iteration, 250_085_376)
        end = 480 * per_iteration
        # checkpoint, evaluation, slice and clip share the 5M grid; the monitor is on 10M.
        for interval in (5_000_000, 10_000_000):
            next_slot = (250_085_376 // interval + 1) * interval
            self.assertLess(end, next_slot)


if __name__ == "__main__":
    unittest.main()
