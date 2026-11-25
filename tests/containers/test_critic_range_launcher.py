"""Contract tests for the deferred critic-range launcher's actual command line.

Chris ruled "Keep both, defer" on 2026-09-23 (plan 06-code Batch E review):
containers/kit-trudi-critic-range-test.sbatch stays in place until a second
config-driven diagnostic exists. Every cell must run
scripts/check_trudi_box_safety.py in report mode (--position-gate report and
--velocity-gate report), or the run aborts on a gate the test is not asking
about: array 7086140 died on the velocity gate before reading the critic.
These tests read the command line the launcher actually assembles, not
metadata.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "containers/kit-trudi-critic-range-test.sbatch"

CELLS = {
    "0": ("configs/trudi/stairs_ctrlrange_critictest_base.yaml", "64.22421364374877"),
    "1": ("configs/trudi/stairs_ctrlrange_critictest_w120.yaml", "64.22421364374877"),
    "2": ("configs/trudi/stairs_ctrlrange_critictest_w300.yaml", "64.22421364374877"),
    "3": (
        "configs/trudi/stairs_ctrlrange_critictest_w300fine.yaml",
        "64.22421364374877",
    ),
    "4": ("configs/trudi/stairs_rom_critictest_base.yaml", "39.422677237722475"),
}

STUB_HELPER = """\
kit_launch_init() { :; }
kit_log_args() { KIT_LOG_ARGS=(); }
kit_run_name() { echo "stub-run"; }
kit_export_wandb_fields() {
  WANDB_RUN_GROUP=stub-group
  WANDB_JOB_TYPE=stub-algo
  WANDB_TAGS=stub:tag
  export WANDB_RUN_GROUP WANDB_JOB_TYPE WANDB_TAGS
}
LOGS="${STUB_LOGS:?}"
CACHE="${STUB_CACHE:-${TMPDIR:-/tmp}}"
SIF="${STUB_SIF:-stub.sif}"
KIT_WANDB_ENV=(--env STUB=1)
KIT_TMP_BIND=()
WANDB_MODE=disabled
"""

STUB_APPTAINER = """\
#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$@" > "$STUB_CAPTURE"
exit 0
"""


def _capture_argv(cell: str) -> list[str]:
    with tempfile.TemporaryDirectory() as raw:
        tree = Path(raw)
        helper_dir = tree / "fake_repo" / "containers"
        helper_dir.mkdir(parents=True)
        (helper_dir / "kit-launch-common.sh").write_text(STUB_HELPER, encoding="utf-8")
        stub_bin = tree / "stub_bin"
        stub_bin.mkdir()
        stub = stub_bin / "apptainer"
        stub.write_text(STUB_APPTAINER, encoding="utf-8")
        stub.chmod(0o755)
        logs = tree / "host_logs"
        logs.mkdir()
        capture = tree / "apptainer.argv"
        env = {
            "PATH": f"{stub_bin}:/usr/bin:/bin:/usr/local/bin",
            "HOME": "/HOME_PLACEHOLDER",
            "LANG": "C",
            "REPO": str(tree / "fake_repo"),
            "STUB_LOGS": str(logs),
            "STUB_CACHE": str(tree / "cache"),
            "STUB_CAPTURE": str(capture),
            "SLURM_ARRAY_TASK_ID": cell,
        }
        result = subprocess.run(
            ["bash", str(LAUNCHER)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise AssertionError(f"launcher failed on cell {cell}: {result.stderr}")
        return capture.read_text(encoding="utf-8").splitlines()


class CriticRangeLauncherTests(unittest.TestCase):
    def test_every_cell_runs_the_safety_tool_in_report_mode(self) -> None:
        for cell, (config, log_det) in CELLS.items():
            with self.subTest(cell=cell):
                argv = _capture_argv(cell)
                self.assertEqual(
                    argv[argv.index("python") : argv.index("python") + 4],
                    ["python", "-B", "-u", "scripts/check_trudi_box_safety.py"],
                )
                self.assertIn("--position-gate report", " ".join(argv))
                self.assertIn("--velocity-gate report", " ".join(argv))
                self.assertNotIn("abort", argv[argv.index("--position-gate") + 1])
                self.assertEqual(argv[argv.index("--config") + 1], config)
                self.assertEqual(
                    argv[argv.index("--expect-action-bounds-log-det") + 1], log_det
                )

    def test_the_report_mode_flags_are_the_actual_paired_arguments(self) -> None:
        argv = _capture_argv("0")
        joined = " ".join(argv)
        self.assertIn("--position-gate report --velocity-gate report", joined)

    def test_an_unexpected_array_index_refuses_before_any_launch(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tree = Path(raw)
            helper_dir = tree / "fake_repo" / "containers"
            helper_dir.mkdir(parents=True)
            (helper_dir / "kit-launch-common.sh").write_text(
                STUB_HELPER, encoding="utf-8"
            )
            stub_bin = tree / "stub_bin"
            stub_bin.mkdir()
            stub = stub_bin / "apptainer"
            stub.write_text(STUB_APPTAINER, encoding="utf-8")
            stub.chmod(0o755)
            env = {
                "PATH": f"{stub_bin}:/usr/bin:/bin:/usr/local/bin",
                "HOME": "/HOME_PLACEHOLDER",
                "LANG": "C",
                "REPO": str(tree / "fake_repo"),
                "STUB_LOGS": str(tree / "host_logs"),
                "STUB_CAPTURE": str(tree / "apptainer.argv"),
                "SLURM_ARRAY_TASK_ID": "5",
            }
            result = subprocess.run(
                ["bash", str(LAUNCHER)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("array index must be 0-4", result.stderr)
            self.assertFalse((tree / "apptainer.argv").exists())


if __name__ == "__main__":
    unittest.main()
