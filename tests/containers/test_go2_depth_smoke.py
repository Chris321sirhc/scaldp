from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
import re
import json
import os
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "containers/kit-go2-depth-smoke.sh"


class SmokeRecipeTests(unittest.TestCase):
    def run_recipe(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(RECIPE), *args], cwd=ROOT, capture_output=True, text=True
        )

    def test_check_mock_pins_ro_mounts_image_and_external_evidence_from_other_cwd(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            evidence = base / "outside-evidence"
            evidence.mkdir()
            elsewhere = base / "elsewhere"
            elsewhere.mkdir()
            bindir = base / "bin"
            bindir.mkdir()
            capture = base / "podman.json"
            podman = bindir / "podman"
            podman.write_text(
                "#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\nPath(os.environ['PODMAN_CAPTURE']).write_text(json.dumps({'args':sys.argv[1:],'cwd':os.getcwd()}))\n"
            )
            podman.chmod(0o755)
            env = os.environ | {
                "PATH": f"{bindir}:{os.environ['PATH']}",
                "PODMAN_CAPTURE": str(capture),
                "GO2_DEPTH_ARTIFACTS": str(ROOT / "artifacts"),
            }
            result = subprocess.run(
                [
                    "bash",
                    str(RECIPE),
                    "check",
                    "--arm",
                    "d",
                    "--evidence",
                    str(evidence),
                ],
                cwd=elsewhere,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            call = json.loads(capture.read_text())
            args = call["args"]
            mounts = [args[i + 1] for i, x in enumerate(args[:-1]) if x == "-v"]
            self.assertEqual(call["cwd"], str(elsewhere))
            self.assertEqual(
                mounts,
                [
                    f"{ROOT}:/workspace:ro",
                    f"{evidence}:/evidence:ro",
                    f"{ROOT / 'artifacts'}:/workspace/artifacts:ro",
                ],
            )
            self.assertEqual(args[args.index("-w") + 1], "/tmp")
            self.assertIn("-e", args)
            self.assertIn("PYTHONDONTWRITEBYTECODE=1", args)
            self.assertIn(
                "PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab", args
            )
            self.assertIn("WANDB_MODE=offline", args)
            self.assertIn("localhost/unitree-rl-mjlab-cu126", args)
            self.assertEqual(args[-2:], ["d", "/evidence"])
            self.assertIn('json.dumps(result["readout"]', args[args.index("-c") + 1])
            self.assertIn("DEPTH ARTIFACTS", args[args.index("-c") + 1])
            self.assertEqual(args[:2], ["run", "--rm"])

    def test_check_rejects_bad_arm_or_relative_or_missing_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)
            for args in (
                ("--arm", "x", "--evidence", str(evidence)),
                ("--arm", "b", "--evidence", "relative"),
                ("--arm", "b", "--evidence", str(evidence / "missing")),
            ):
                result = subprocess.run(
                    ["bash", str(RECIPE), "check", *args],
                    cwd=temp,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2)

    def test_cpu_checker_accepts_fixture_relocated_outside_read_only_worktree(
        self,
    ) -> None:
        from scripts import check_go2_depth_smoke as checker
        from tests.scripts.test_go2_depth_smoke_check import CompletionArtifactTests

        with tempfile.TemporaryDirectory() as temp:
            evidence = Path(temp)
            self.assertFalse(evidence.is_relative_to(ROOT))
            CompletionArtifactTests().fixture(evidence, "b")
            with patch.object(
                checker,
                "_decode_smoke_clip",
                return_value={
                    "frames": 300,
                    "width": 960,
                    "height": 540,
                    "encoder_fps": 30.0,
                },
            ):
                self.assertEqual(checker.check("b", evidence)["arm"], "b")

    def test_each_arm_dry_run_has_the_bounded_train_and_diagnostic_commands(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = str(Path(temp) / "scaldp-go2-depth")
            Path(root).mkdir()
            for arm, updates, rollout, episodes in (
                ("b", 50, 24, 20),
                ("c", 50, 24, 20),
                ("d", 9, 128, 20),
            ):
                result = self.run_recipe(
                    "--dry-run", "--arm", arm, "--root", root, "--env-count", "4096"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"--agent.max_iterations={updates}"
                    if arm == "b"
                    else f"--updates {updates}"
                    if arm == "c"
                    else f"--max-iterations {updates}",
                    result.stdout,
                )
                self.assertIn(f"--episodes {episodes} --rows 0 3 6 9", result.stdout)
                self.assertIn(f"time=00:30:00", result.stdout)
                self.assertIn(
                    f"num_steps_per_env={rollout}"
                    if arm == "b"
                    else f"--num-envs 4096",
                    result.stdout,
                )
                self.assertIn(f"rollout_steps={rollout}", result.stdout)
                self.assertIn("diagnostic=incomplete", result.stdout)
                self.assertIn("DRY RUN sbatch:", result.stdout)
                self.assertIn(
                    "PINNED_SIF=/KIT_WORKSPACE/work9/workspace/KIT_WORKSPACE/-scaldp/unitree-rl-mjlab.sif",
                    result.stdout,
                )
                self.assertIn(
                    "depth_smoke_flag=SCALDP_DEPTH_SMOKE_WITNESSES:1", result.stdout
                )
                self.assertIn("gpu_memory_scope=training_command", result.stdout)

    def test_invalid_count_and_missing_root_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = str(Path(temp) / "scaldp-go2-depth")
            Path(root).mkdir()
            self.assertNotEqual(
                self.run_recipe(
                    "--dry-run", "--arm", "b", "--root", root, "--env-count", "512"
                ).returncode,
                0,
            )
        self.assertNotEqual(
            self.run_recipe(
                "--dry-run", "--arm", "b", "--env-count", "4096"
            ).returncode,
            0,
        )

    def test_dry_run_config_paths_have_sibling_shared_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = str(Path(temp) / "scaldp-go2-depth")
            Path(root).mkdir()
            config = ROOT / "configs/trudi/candidate_a_go2_depth_smoke.yaml"
            self.assertTrue(config.with_name("shared.yaml").is_file())
            for arm in ("c", "d"):
                result = self.run_recipe(
                    "--dry-run", "--arm", arm, "--root", root, "--env-count", "4096"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    "--config /workspace/configs/trudi/candidate_a_go2_depth_smoke.yaml",
                    result.stdout,
                )

    def test_dry_run_run_directory_and_checkpoint_follow_the_run_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = str(Path(temp) / "scaldp-go2-depth")
            Path(root).mkdir()
            for arm in ("b", "c", "d"):
                result = self.run_recipe(
                    "--dry-run", "--arm", arm, "--root", root, "--env-count", "4096"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                identity = next(
                    line
                    for line in result.stdout.splitlines()
                    if line.startswith("RUN_IDENTITY ")
                )
                _, name_value, dir_value, checkpoint_value = identity.split()
                name_field, name = name_value.split("=", 1)
                dir_field, run_dir = dir_value.split("=", 1)
                checkpoint_field, checkpoint = checkpoint_value.split("=", 1)
                self.assertEqual(
                    (name_field, dir_field, checkpoint_field),
                    ("name", "run_dir", "checkpoint"),
                )
                self.assertEqual(Path(run_dir).name, name)
                self.assertEqual(Path(checkpoint).parent, Path(run_dir))
                train = next(
                    line
                    for line in result.stdout.splitlines()
                    if line.startswith("DRY RUN train:")
                )
                evaluation = next(
                    line
                    for line in result.stdout.splitlines()
                    if line.startswith("DRY RUN eval:")
                )
                self.assertIn(checkpoint, evaluation)
                if arm == "b":
                    self.assertIn(f"--agent.run_name={name}", train)
                    self.assertIn("/logs/rsl_rl/go2_depth_velocity/", run_dir)
                elif arm == "c":
                    self.assertIn(f"--output {run_dir}", train)
                else:
                    self.assertIn(f"--run-dir {run_dir}", train)
                    self.assertIn(f"--run-name {name}", train)

    def test_sbatch_pins_site_task_image_and_offline_reason(self) -> None:
        source = (ROOT / "containers/kit-go2-depth-smoke.sbatch").read_text()
        for value in (
            "Unitree Go2",
            "Unitree-Go2-Rough-G1Cmd-Depth",
            "gpu_h100_short",
            "00:30:00",
            "uc3n082,uc3n088",
            "WANDB_MODE=offline",
            "depth run-name token pending Chris",
            "kit_launch_init",
            "kit_log_args",
            "21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce",
            "997ca0a6590765d316b5062fd423389a987f9fc1d4f2d40394e3edf5d9e33e7e",
        ):
            self.assertIn(value, source)
        self.assertIn("go2_depth_smoke_evidence.py stage", source)
        self.assertIn("render_go2_depth_smoke_preview.py", source)
        self.assertIn(
            "--protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt",
            source,
        )
        self.assertIn("go2_depth_smoke_evidence.py receipt", source)
        self.assertLess(
            source.index("receipt_cmd=("), source.index('"${receipt_cmd[@]}"')
        )
        config = (ROOT / "configs/trudi/candidate_a_go2_depth_smoke.yaml").read_text()
        self.assertIn("video_cost_timing: true", config)

    def test_container_wandb_mode_is_forced_checked_and_recorded(self) -> None:
        source = (ROOT / "containers/kit-go2-depth-smoke.sbatch").read_text()
        self.assertIn(
            '[[ "${KIT_WANDB_ENV[i+1]}" == WANDB_MODE=* ]] || wandb_env+=', source
        )
        self.assertIn("wandb_env+=(--env WANDB_MODE=offline)", source)
        self.assertIn('"${wandb_env[@]}"', source)
        self.assertIn(
            'container_wandb_mode="$(apptainer "${exec_args[@]}" python -c', source
        )
        self.assertIn("container_wandb_mode=%s\\n", source)
        self.assertIn('[[ "$container_wandb_mode" == offline ]] ||', source)

    def test_every_apptainer_python_path_argument_is_container_bound(self) -> None:
        source = (ROOT / "containers/kit-go2-depth-smoke.sbatch").read_text()
        commands = [
            line
            for line in source.splitlines()
            if 'apptainer "${exec_args[@]}" python ' in line and " -c " not in line
        ]
        self.assertGreaterEqual(len(commands), 4)
        for line in commands:
            script = re.search(r"\bpython\s+(/[^\s\"]+)", line)
            if script:
                self.assertTrue(
                    script.group(1).startswith("/workspace/"), script.group(1)
                )
            for match in re.finditer(
                r"--(?:config|output|run-dir|checkpoint|protocol-checkpoint)\s+(?:\"([^\"]+)\"|([^\s;]+))",
                line,
            ):
                value = next(group for group in match.groups() if group is not None)
                if value == "$checkpoint":
                    continue  # checked below after resolving each branch assignment
                self.assertTrue(value.startswith("/workspace/"), value)
        checkpoint_paths = re.findall(r'checkpoint="(/[^\"]+)"', source)
        self.assertGreaterEqual(len(checkpoint_paths), 3)
        self.assertTrue(
            all(path.startswith("/workspace/") for path in checkpoint_paths),
            checkpoint_paths,
        )

    def test_sbatch_json_parses_run_inside_apptainer(self) -> None:
        source = (ROOT / "containers/kit-go2-depth-smoke.sbatch").read_text()
        invocations = [
            line for line in source.splitlines() if re.search(r"\bpython\s+-c\b", line)
        ]
        self.assertTrue(invocations)
        for line in invocations:
            self.assertIn('apptainer "${exec_args[@]}" python -c', line)

    def test_sbatch_samples_only_training_and_rejects_failed_training(self):
        source = (ROOT / "containers/kit-go2-depth-smoke.sbatch").read_text()
        self.assertIn("--env SCALDP_DEPTH_SMOKE_WITNESSES=1", source)
        self.assertIn(
            'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_selector" -l 1',
            source,
        )
        self.assertIn("trap cleanup_gpu_sampler EXIT", source)
        self.assertIn("sleep 3", source)
        self.assertLess(
            source.index("sleep 3"), source.index('"${train_cmd[@]}" & training_pid=$!')
        )
        self.assertLess(
            source.index('"${train_cmd[@]}" & training_pid=$!'),
            source.index("stage_cmd=("),
        )
        for train_exit, expected in (
            ("0", 0),
            ("sampler_zero", 0),
            ("7", 7),
            ("stale", 2),
            ("sampler_immediate", 2),
            ("term", 143),
        ):
            with (
                self.subTest(train_exit=train_exit),
                tempfile.TemporaryDirectory() as tmp,
            ):
                base = Path(tmp)
                repo = base / "scaldp-go2-depth"
                logs = base / "logs"
                bindir = base / "bin"
                for directory in (
                    repo / "containers",
                    repo / "configs/trudi",
                    repo / "configs/go2_teachers/f",
                    repo / "artifacts/kit-eval-protocol",
                    repo / "artifacts/go2_teachers/f",
                    repo / "scripts",
                    repo / "src/trudi",
                    repo / "src/eval",
                    repo / "unitree_rl_mjlab",
                    logs,
                    bindir,
                ):
                    directory.mkdir(parents=True, exist_ok=True)
                package = logs / "herdr-scratch/go2-depth/smokes/b"
                if train_exit == "stale":
                    package.mkdir(parents=True)
                    (package / "gpu-memory.csv").write_text("stale\n")
                (repo / "containers/kit-launch-common.sh").write_text(
                    'LOGS="$MOCK_LOGS"; KIT_WANDB_ENV=(--env WANDB_MODE=online); KIT_TMP_BIND=(); KIT_LOG_ARGS=()\nkit_launch_init(){ :; }; kit_log_args(){ :; }; kit_run_name(){ echo go2.g1cmd.smoke.ppo-mixed-uniformnoise-s0-job42-0; }; kit_export_wandb_fields(){ WANDB_RUN_GROUP=go2-depth-ppo-mixed-uniformnoise; WANDB_JOB_TYPE=ppo; WANDB_TAGS=algo:ppo; }\n'
                )
                (repo / ".scaldp-commit").write_text("a" * 40 + "\n")
                (repo / "artifacts/kit-eval-protocol/model_144179200.pt").write_bytes(
                    b"protocol"
                )
                (repo / "configs/trudi/candidate_a_go2_depth_smoke.yaml").write_text(
                    "config\n"
                )
                (repo / "configs/go2_teachers/artifacts.json").write_text("{}\n")
                (repo / "artifacts/go2_teachers/f/e.pt").write_bytes(b"expert")
                sif = base / "image.sif"
                sif.write_bytes(b"image")
                (bindir / "sha256sum").write_text(
                    '#!/usr/bin/env bash\nfor path in "$@"; do case "$path" in "$SIF") hash=997ca0a6590765d316b5062fd423389a987f9fc1d4f2d40394e3edf5d9e33e7e;; "$REPO/artifacts/kit-eval-protocol/model_144179200.pt") hash=21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce;; *) /usr/bin/sha256sum "$path"; continue;; esac; printf "%s  %s\\n" "$hash" "$path"; done\n'
                )
                nvidia_log = base / "nvidia-args"
                (bindir / "nvidia-smi").write_text(
                    f'#!/usr/bin/env python3\nimport os,signal,sys,time\nopen("{nvidia_log}","w").write(" ".join(sys.argv[1:]))\nif os.environ.get("MOCK_NVIDIA_FAIL"): print("mock nvidia-smi exited immediately",file=sys.stderr); sys.exit(2)\nprint("12000",flush=True)\nsignal.signal(signal.SIGTERM,lambda *_:sys.exit(int(os.environ.get("MOCK_NVIDIA_TERM_EXIT","143"))))\nwhile True: time.sleep(1)\n'
                )
                checkpoint = (
                    "/workspace/logs/herdr-scratch/go2-depth/smokes/b/run/model_49.pt"
                )
                (bindir / "apptainer").write_text(f'''#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$MOCK_APPTAINER_LOG"
if [[ "$*" == *"python -c import os"* ]]; then echo offline
                elif [[ "$*" == *"train.py Unitree-Go2-Rough-G1Cmd-Depth"* ]]; then touch "$MOCK_TRAIN_STARTED"; if [[ "$MOCK_TRAIN_EXIT" == term ]]; then kill -TERM "$PPID"; sleep 0.2; exit 0; fi; sleep 0.2; exit "$MOCK_TRAIN_EXIT"
elif [[ "$*" == *"go2_depth_smoke_evidence.py stage"* ]]; then printf '{{"checkpoint":"%s","checkpoint_sha256":"%s"}}\\n' "{checkpoint}" "{"a" * 64}"
elif [[ "$*" == *"checkpoint_sha256"* ]]; then cat >/dev/null; echo "{"a" * 64}"
elif [[ "$*" == *"checkpoint"* ]]; then cat >/dev/null; echo "{checkpoint}"
elif [[ "$*" == *"go2_depth_smoke_evidence.py receipt"* ]]; then touch "$MOCK_LOGS/herdr-scratch/go2-depth/smokes/b/smoke_complete.json"
fi
''')
                for name in ("sha256sum", "nvidia-smi", "apptainer"):
                    (bindir / name).chmod(0o755)
                env = os.environ | {
                    "PATH": f"{bindir}:{os.environ['PATH']}",
                    "REPO": str(repo),
                    "SIF": str(sif),
                    "MOCK_LOGS": str(logs),
                    "MOCK_APPTAINER_LOG": str(base / "apptainer-args"),
                    "MOCK_TRAIN_EXIT": "0"
                    if train_exit in ("stale", "sampler_immediate", "sampler_zero")
                    else train_exit,
                    "MOCK_NVIDIA_TERM_EXIT": "0"
                    if train_exit == "sampler_zero"
                    else "143",
                    "MOCK_NVIDIA_FAIL": "1"
                    if train_exit == "sampler_immediate"
                    else "",
                    "MOCK_TRAIN_STARTED": str(base / "train-started"),
                    "CUDA_VISIBLE_DEVICES": "GPU-test",
                    "SLURM_JOB_ID": "42",
                    "SCALDP_COMMIT": "a" * 40,
                    "GO2_DEPTH_ARM": "b",
                    "NUM_ENVS": "4096",
                }
                result = subprocess.run(
                    ["bash", str(ROOT / "containers/kit-go2-depth-smoke.sbatch")],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, expected, result.stderr)
                if train_exit == "stale":
                    self.assertFalse((base / "train-started").exists())
                    self.assertEqual(
                        (package / "gpu-memory.csv").read_text(), "stale\n"
                    )
                elif train_exit == "sampler_immediate":
                    launch = (package / "launch.txt").read_text()
                    self.assertIn("gpu_memory_scope=training_command", launch)
                    self.assertIn("gpu_memory_units=MiB", launch)
                    self.assertIn("gpu_memory_interval_seconds=1", launch)
                    self.assertIn("gpu_memory_selector=GPU-test", launch)
                    self.assertIn("mock nvidia-smi exited immediately", result.stderr)
                    self.assertFalse((base / "train-started").exists())
                    self.assertEqual((package / "gpu-memory.csv").read_text(), "")
                    self.assertFalse((package / "smoke_complete.json").exists())
                elif train_exit == "term":
                    launch = (package / "launch.txt").read_text()
                    self.assertIn("gpu_memory_start_utc=", launch)
                    self.assertIn("gpu_memory_end_utc=", launch)
                    self.assertFalse((package / "smoke_complete.json").exists())
                else:
                    self.assertIn(
                        "--query-gpu=memory.used --format=csv,noheader,nounits -i GPU-test -l 1",
                        nvidia_log.read_text(),
                    )
                    self.assertIn(
                        "--env SCALDP_DEPTH_SMOKE_WITNESSES=1",
                        (base / "apptainer-args").read_text(),
                    )
                    self.assertIn(
                        "gpu_memory_start_utc=", (package / "launch.txt").read_text()
                    )
                    self.assertIn(
                        "gpu_memory_end_utc=", (package / "launch.txt").read_text()
                    )
                    self.assertTrue(
                        (package / "gpu-memory.csv").read_text().startswith("12000\n")
                    )
                    self.assertEqual(
                        (package / "smoke_complete.json").exists(), expected == 0
                    )


if __name__ == "__main__":
    unittest.main()
