"""PPO launcher plumbing for exact run identity and safe TERM forwarding."""

from pathlib import Path
import os
import signal
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
CONTAINERS = ROOT / "containers"
KIT_RUN = CONTAINERS / "kit-run.sh"
G1 = CONTAINERS / "kit-train.sbatch"
ANT = CONTAINERS / "kit-train-ant-flat.sbatch"


class PpoRunIdentityLauncherTests(unittest.TestCase):
    def setUp(self):
        self.kit_run = KIT_RUN.read_text(encoding="utf-8")
        self.g1 = G1.read_text(encoding="utf-8")
        self.ant = ANT.read_text(encoding="utf-8")

    def test_default_names_are_unchanged_and_explicit_name_is_forwarded(self):
        expected_default = 'RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"'
        for source in (self.g1, self.ant):
            with self.subTest(launcher="G1" if source == self.g1 else "Ant"):
                self.assertIn(expected_default, source)
                self.assertIn("export RUN_NAME", source)
        self.assertIn(
            '[ -n "$RUN_NAME" ] && extra_args+=(--agent.run_name="$RUN_NAME")',
            self.kit_run,
        )
        self.assertNotIn("kit_run_name", self.kit_run)

    def _run_array_name_guard(self, env):
        body = self.g1.split("reject_array_run_name_collision() {", 1)[1].split(
            "\n}\nreject_array_run_name_collision", 1
        )[0]
        guard = "reject_array_run_name_collision() {\n" + body + "\n}\n"
        return subprocess.run(
            ["bash", "-c", guard + "reject_array_run_name_collision"],
            env={"PATH": "/usr/bin:/bin", **env},
            capture_output=True,
            text=True,
        )

    def test_array_run_name_is_single_cell_only(self):
        multi = self._run_array_name_guard(
            {
                "RUN_NAME": "ppo-stairs-uniformnoise-s0-job123",
                "SLURM_ARRAY_JOB_ID": "123",
                "SLURM_ARRAY_TASK_COUNT": "12",
            }
        )
        self.assertEqual(multi.returncode, 2)
        self.assertIn("multi-cell", multi.stderr)
        self.assertIn("--array=<original-index>-<original-index>", multi.stderr)

        multi_without_count = self._run_array_name_guard(
            {
                "RUN_NAME": "ppo-stairs-uniformnoise-s0-job123",
                "SLURM_ARRAY_JOB_ID": "123",
                "SLURM_ARRAY_TASK_MIN": "0",
                "SLURM_ARRAY_TASK_MAX": "11",
            }
        )
        self.assertEqual(multi_without_count.returncode, 2)

        single = self._run_array_name_guard(
            {
                "RUN_NAME": "ppo-stairs-uniformnoise-s0-job123",
                "SLURM_ARRAY_JOB_ID": "123",
                "SLURM_ARRAY_TASK_COUNT": "1",
                "SLURM_ARRAY_TASK_ID": "0",
            }
        )
        self.assertEqual(single.returncode, 0, single.stderr)

        single_by_bounds = self._run_array_name_guard(
            {
                "RUN_NAME": "ppo-stairs-uniformnoise-s0-job123",
                "SLURM_ARRAY_JOB_ID": "123",
                "SLURM_ARRAY_TASK_MIN": "5",
                "SLURM_ARRAY_TASK_MAX": "5",
            }
        )
        self.assertEqual(single_by_bounds.returncode, 0, single_by_bounds.stderr)

        fresh_array = self._run_array_name_guard(
            {
                "SLURM_ARRAY_JOB_ID": "123",
                "SLURM_ARRAY_TASK_COUNT": "12",
            }
        )
        self.assertEqual(fresh_array.returncode, 0, fresh_array.stderr)

    def test_legacy_regex_selectors_are_rejected_actionably(self):
        body = self.kit_run.split("reject_legacy_resume_selectors() {", 1)[1].split(
            "\n}\nreject_legacy_resume_selectors", 1
        )[0]
        guard = "reject_legacy_resume_selectors() {\n" + body + "\n}\n"
        for env, args in (
            ({"RESUME_RUN": "stairs.*"}, []),
            ({"RESUME_CKPT": "model_.*.pt"}, []),
            ({}, ["--agent.load_run=stairs.*"]),
        ):
            with self.subTest(env=env, args=args):
                result = subprocess.run(
                    [
                        "bash",
                        "-c",
                        guard + 'reject_legacy_resume_selectors "$@"',
                        "test",
                        *args,
                    ],
                    env={"PATH": "/usr/bin:/bin", **env},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("RUN_NAME", result.stderr)
        active = "\n".join(
            line
            for line in self.kit_run.splitlines()
            if not line.lstrip().startswith("#")
        )
        self.assertNotIn('RESUME_CKPT="${RESUME_CKPT:-model_', active)
        self.assertNotIn('--agent.load_checkpoint="$RESUME_CKPT"', active)

    def test_slurm_term_is_forwarded_and_child_is_waited_out(self):
        for source in (self.g1, self.ant):
            self.assertIn("#SBATCH --signal=B:TERM@60", source)
            self.assertIn('exec "$REPO/containers/kit-run.sh" "$TASK" $ARGS', source)
        self.assertIn("trap forward_term TERM", self.kit_run)
        self.assertIn('kill -TERM "$CHILD"', self.kit_run)
        self.assertIn('if wait "$CHILD"; then', self.kit_run)
        self.assertIn('kill -0 "$CHILD" 2>/dev/null || break', self.kit_run)

        forward = (
            "forward_term() {"
            + self.kit_run.split("forward_term() {", 1)[1].split(
                "\n}\ntrap forward_term TERM", 1
            )[0]
            + "\n}"
        )
        wait_at = self.kit_run.index("STATUS=0\nwhile true; do")
        wait_end = self.kit_run.index('\ntrap - TERM\nexit "$STATUS"', wait_at)
        wait_block = self.kit_run[wait_at:wait_end] + '\ntrap - TERM\nexit "$STATUS"'
        script = "\n".join(
            (
                "set -euo pipefail",
                "CHILD=''",
                "TERM_PENDING=0",
                forward,
                "trap forward_term TERM",
                "bash -c 'trap \"exit 0\" TERM; while :; do sleep 0.05; done' &",
                "CHILD=$!",
                wait_block,
            )
        )
        child = subprocess.Popen(
            ["bash", "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.1)
        child.send_signal(signal.SIGTERM)
        _, stderr = child.communicate(timeout=3)
        self.assertEqual(child.returncode, 0, stderr)

    def test_g1_batch_pid_execs_kit_run_and_forwards_term_to_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_repo = root / "repo"
            containers = fake_repo / "containers"
            containers.mkdir(parents=True)
            (containers / "kit-naming.sh").write_text(
                'kit_run_name() { printf "first-leg-name\\n"; }\n', encoding="utf-8"
            )
            child_script = root / "stub-python.sh"
            child_script.write_text(
                """#!/bin/bash
set -euo pipefail
trap 'touch "$MARKER_DIR/child-term"; exit 0' TERM
touch "$MARKER_DIR/child-ready"
while :; do sleep 0.05; done
""",
                encoding="utf-8",
            )
            child_script.chmod(0o755)
            (containers / "kit-run.sh").write_text(
                """#!/bin/bash
set -euo pipefail
printf '%s\\n' "$@" > "$MARKER_DIR/kit-run-args"
touch "$MARKER_DIR/kit-run-started"
bash "$CHILD_SCRIPT" &
CHILD=$!
forward_term() {
  touch "$MARKER_DIR/kit-run-term"
  kill -TERM "$CHILD" 2>/dev/null || true
  wait "$CHILD" || true
  touch "$MARKER_DIR/kit-run-cleaned"
  exit 0
}
trap forward_term TERM
touch "$MARKER_DIR/kit-run-ready"
wait "$CHILD"
""",
                encoding="utf-8",
            )
            (containers / "kit-run.sh").chmod(0o755)
            marker_dir = root / "markers"
            marker_dir.mkdir()
            batch = subprocess.Popen(
                ["bash", str(G1)],
                env={
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": str(root),
                    "REPO": str(fake_repo),
                    "MARKER_DIR": str(marker_dir),
                    "CHILD_SCRIPT": str(child_script),
                    "TERRAINS": "Unitree-G1-Stairs-Noisy",
                    "SEEDS": "0",
                    "SLURM_ARRAY_JOB_ID": "123",
                    "SLURM_ARRAY_TASK_ID": "0",
                    "SLURM_ARRAY_TASK_COUNT": "1",
                    "ARGS": "--fake-flag=1",
                    "RUN_UID": "job123-0",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            def wait_for_marker(name):
                deadline = time.monotonic() + 5
                path = marker_dir / name
                while time.monotonic() < deadline:
                    if path.exists():
                        return
                    if batch.poll() is not None:
                        output, error = batch.communicate()
                        self.fail(f"batch exited before {name}: {output}\n{error}")
                    time.sleep(0.02)
                self.fail(f"timed out waiting for {name}")

            try:
                wait_for_marker("child-ready")
                wait_for_marker("kit-run-ready")
                batch.send_signal(signal.SIGTERM)
                _, stderr = batch.communicate(timeout=5)
                self.assertEqual(batch.returncode, 0, stderr)
                for marker in ("kit-run-term", "child-term", "kit-run-cleaned"):
                    self.assertTrue((marker_dir / marker).exists(), f"missing {marker}")
                self.assertEqual(
                    (marker_dir / "kit-run-args").read_text().splitlines(),
                    ["Unitree-G1-Stairs-Noisy", "--fake-flag=1"],
                )
            finally:
                if batch.poll() is None:
                    batch.kill()
                    batch.communicate(timeout=5)

    def test_wandb_and_leg_provenance_environment_reaches_container(self):
        for variable in ("WANDB_RUN_ID", "WANDB_RESUME"):
            self.assertIn(
                f'[ -n "${{{variable}:-}}" ] && wandb_env+=(--env {variable}="${variable}")',
                self.kit_run,
            )
        # SCALDP_COMMIT and SCALDP_WORKING_COMMIT ride kit-run.sh's SCALDP_*
        # forwarding loop; test_managed_site_route.py runs the real kit-run.sh
        # against a capturing apptainer and checks they reach the container.
        for variable in (
            "RUN_SITE",
            "SLURM_JOB_OUTPUT",
            "SLURM_JOB_ID",
            "SLURM_ARRAY_TASK_ID",
        ):
            self.assertIn(f"--env {variable}=", self.kit_run)
        self.assertIn('export RUN_SITE="${RUN_SITE:-kit}"', self.g1)
        self.assertIn('export RUN_SITE="${RUN_SITE:-kit}"', self.ant)
        self.assertIn("export SLURM_JOB_OUTPUT=", self.g1)
        self.assertIn("export SLURM_JOB_OUTPUT=", self.ant)
        for source in (self.g1, self.ant):
            self.assertNotIn(
                "--export",
                "\n".join(
                    line
                    for line in source.splitlines()
                    if not line.lstrip().startswith("#")
                ),
            )

    def test_shell_syntax(self):
        for path in (KIT_RUN, G1, ANT):
            result = subprocess.run(
                ["bash", "-n", str(path)], capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, f"{path}: {result.stderr}")


if __name__ == "__main__":
    unittest.main()
