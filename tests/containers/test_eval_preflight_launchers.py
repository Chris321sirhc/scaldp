"""Run launcher shells against labelled runtime doubles; never launch training."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class LegacyPreflightLauncherTests(unittest.TestCase):
    def tree(self, root):
        (root / "containers/kit").mkdir(parents=True)
        (root / "scripts").mkdir()
        (root / "bin").mkdir()
        (root / "logs").mkdir()
        for name in (
            "kit-run.sh",
            "kit-train.sbatch",
            "kit-naming.sh",
            "kit/train.sbatch",
            "kit/run-lookup.sh",
        ):
            shutil.copy2(ROOT / "containers" / name, root / "containers" / name)
        shutil.copy2(
            ROOT / "scripts/train_trudi_four.sh", root / "scripts/train_trudi_four.sh"
        )
        (root / "containers/kit-launch-common.sh").write_text("""
kit_launch_init() { :; }
kit_log_args() { KIT_LOG_ARGS=(); }
kit_wandb_effective_mode() { echo disabled; }
kit_export_wandb_fields() { WANDB_RUN_GROUP=original-group; WANDB_JOB_TYPE=train; WANDB_TAGS=original; }
SIF=stub.sif
CACHE=/tmp
KIT_WANDB_ENV=()
KIT_TMP_BIND=()
WANDB_MODE=disabled
WANDB_ENTITY=stub
WANDB_PROJECT=stub
WANDB_CONSOLE=off
VIDEO_INTERVAL=20000
""")
        (root / "bin/python3").symlink_to(sys.executable)
        stub = '#!/bin/bash\nprintf "BEGIN\\n" >> "$CAPTURE"\nprintf "%s\\n" "$@" >> "$CAPTURE"\n'
        stub += '\nfor arg in "$@"; do\n  if [ "${FAIL_STAGE:-}" = admission ] && [ "$arg" = --eval-preflight-only ]; then exit 42; fi\n  if [ "${FAIL_STAGE:-}" = capacity ] && [ "$arg" = --capacity-check ]; then exit 137; fi\ndone\n'
        for name in ("apptainer", "python"):
            (root / "bin" / name).write_text(stub)
            (root / "bin" / name).chmod(0o755)
        return dict(
            PATH=str(root / "bin") + ":" + os.defpath,
            HOME=str(root),
            REPO=str(root),
            LOGS=str(root / "logs"),
            CAPTURE=str(root / "capture"),
            RUN_NAME="original-name",
            SEEDS="0",
            TERRAINS="Ant-Flat",
            SLURM_ARRAY_TASK_ID="0",
            SLURM_ARRAY_TASK_COUNT="1",
        )

    def run_shell(self, root, env, script, *args):
        result = subprocess.run(
            ["bash", str(root / script), *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return (root / "capture").read_text().split("BEGIN\n")[1:]

    def test_native_direct_and_array_routes_add_fallback_only_for_checkpoint(self):
        for script in ("containers/kit-run.sh", "containers/kit-train.sbatch"):
            for resumed in (False, True):
                with (
                    self.subTest(script=script, resumed=resumed),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    root = Path(temp)
                    env = self.tree(root)
                    run = root / "logs/rsl_rl/ant/original-name"
                    run.mkdir(parents=True)
                    (
                        run / "model_final.pt"
                    ).touch()  # never count a final/temporary file as numeric evidence
                    (run / "model_bad.pt").touch()
                    if resumed:
                        (run / "model_10.pt").touch()
                    calls = self.run_shell(
                        root,
                        env,
                        script,
                        *(["Ant-Flat"] if script.endswith("kit-run.sh") else []),
                    )
                    argv = calls[0].splitlines()
                    self.assertEqual("--legacy-eval-resume" in argv, resumed)
                    self.assertIn("--agent.run_name=original-name", argv)
                    self.assertIn(str(root) + ":/workspace", argv)

    def test_trudi_sbatch_routes_add_fallback_only_on_resume(self):
        for entry in ("train_trudi_mjlab.py", "train_trudi_action_matching.py"):
            for resumed in (False, True):
                with (
                    self.subTest(entry=entry, resumed=resumed),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    root = Path(temp)
                    env = self.tree(root)
                    (root / "configs").mkdir()
                    (root / "configs/test.yaml").write_text("task_id: Ant-Flat\n")
                    env.update(
                        CAMPAIGN="2026-10-09-test",
                        CONFIG="configs/test.yaml",
                        TASK="Ant-Flat",
                        ENTRY_POINT=entry,
                        SEED="0",
                        PARTITION="stub",
                        TIME="00:01:00",
                        RUN_PURPOSE="probe",
                        RUN_ALGO="ctrudi",
                    )
                    if resumed:
                        run = root / "logs/2026-10-09-test/original-name"
                        run.mkdir(parents=True)
                        (run.parent / "runs.tsv").write_text(
                            "cell\tseed\trun name\tfirst job\n0\t0\toriginal-name\tfirst\n"
                        )
                        (run / "model_10.pt").touch()
                    calls = self.run_shell(root, env, "containers/kit/train.sbatch")
                    argv = calls[-1].splitlines()
                    self.assertEqual(len(calls), 1 if resumed else 2)
                    self.assertEqual("--legacy-eval-resume" in argv, resumed)
                    self.assertEqual("--resume" in argv, resumed)

    def test_four_driver_capacity_probe_receives_the_resumed_cells_checkpoint(self):
        for resumed in (False, True):
            with self.subTest(resumed=resumed), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                env = self.tree(root)
                env.pop("RUN_NAME")
                env.update(TASKS="stairs", CANDIDATES="1", DEVICE="cpu")
                if resumed:
                    base = root / "logs/trudi/reverse/Unitree-G1-Stairs"
                    run = base / "original-name"
                    run.mkdir(parents=True)
                    (base / "runs.tsv").write_text(
                        "seed\trun name\tfirst job\n0\toriginal-name\tfirst\n"
                    )
                    (run / "model_10.pt").touch()
                calls = self.run_shell(root, env, "scripts/train_trudi_four.sh")
                self.assertEqual(len(calls), 3)
                admission, probe, training = [call.splitlines() for call in calls]
                self.assertIn("--eval-preflight-only", admission)
                self.assertIn("--capacity-check", probe)
                for argv in (probe, training):
                    self.assertEqual("--legacy-eval-resume" in argv, resumed)
                    self.assertEqual("--resume" in argv, resumed)
                if resumed:
                    self.assertEqual(
                        probe[probe.index("--resume") + 1],
                        training[training.index("--resume") + 1],
                    )

    def test_four_driver_failed_admission_or_all_candidate_oom_leaves_cell_retryable(
        self,
    ):
        for stage, forced_envs in (
            ("admission", ""),
            ("admission", "1"),
            ("capacity", ""),
        ):
            for prior_index in (False, True):
                with (
                    self.subTest(
                        stage=stage, forced_envs=forced_envs, prior_index=prior_index
                    ),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    root = Path(temp)
                    env = self.tree(root)
                    env.update(
                        TASKS="stairs",
                        CANDIDATES="2 1",
                        DEVICE="cpu",
                        NUM_ENVS=forced_envs,
                        FAIL_STAGE=stage,
                    )
                    base = root / "logs/trudi/reverse/Unitree-G1-Stairs"
                    registry = base / "runs.tsv"
                    original = None
                    if prior_index:
                        other = base / "other-seed"
                        other.mkdir(parents=True)
                        (other / "model_1.pt").write_bytes(b"other seed evidence")
                        original = b"seed\trun name\tfirst job\n1\tother-seed\told\n"
                        registry.write_bytes(original)
                    result = subprocess.run(
                        ["bash", str(root / "scripts/train_trudi_four.sh")],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((base / "original-name").exists())
                    if original is None:
                        self.assertFalse(registry.exists())
                    else:
                        self.assertEqual(registry.read_bytes(), original)
                        self.assertEqual(
                            (base / "other-seed/model_1.pt").read_bytes(),
                            b"other seed evidence",
                        )
                    calls = (root / "capture").read_text()
                    self.assertEqual(
                        calls.count("--capacity-check"), 2 if stage == "capacity" else 0
                    )
                    env.pop("FAIL_STAGE")
                    self.run_shell(root, env, "scripts/train_trudi_four.sh")
                    self.assertTrue((base / "original-name").is_dir())
                    self.assertIn("0\toriginal-name\t", registry.read_text())

    def test_sbatch_refusal_happens_before_lookup_and_retry_can_register(self):
        for entry in ("train_trudi_mjlab.py", "train_trudi_action_matching.py"):
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                env = self.tree(root)
                (root / "configs").mkdir()
                (root / "configs/test.yaml").write_text("task_id: Ant-Flat\n")
                env.update(
                    CAMPAIGN="2026-10-09-test",
                    CONFIG="configs/test.yaml",
                    TASK="Ant-Flat",
                    ENTRY_POINT=entry,
                    SEED="0",
                    PARTITION="stub",
                    TIME="00:01:00",
                    RUN_PURPOSE="probe",
                    RUN_ALGO="ctrudi",
                    FAIL_STAGE="admission",
                )
                base = root / "logs/2026-10-09-test"
                result = subprocess.run(
                    ["bash", str(root / "containers/kit/train.sbatch")],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 42, result.stderr)
                self.assertFalse(base.exists())
                self.assertIn("--eval-preflight-only", (root / "capture").read_text())
                env.pop("FAIL_STAGE")
                self.run_shell(root, env, "containers/kit/train.sbatch")
                self.assertTrue((base / "original-name").is_dir())
                self.assertIn("0\t0\toriginal-name\t", (base / "runs.tsv").read_text())
