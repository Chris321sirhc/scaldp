"""PF4b: the window memsmoke campaign resolves to the intended two measurements.

Sources the real `.env`, applies train.sbatch's own cell lookup and RUN_PROFILE
line (read from the launcher, not copied), then names and groups each cell with
the real kit-naming.sh, the way the 2026-10-09 student campaign test does. The
budget pins the shape of the run (3 updates of 4096 x 128 per cell) and the
memory probe wiring (trudi/memory_probe.py through one call in trudi/runs/runner.py)
is what the campaign exists to exercise.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from scaldp.config import load_config

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "containers/kit/campaigns/2026-10-12-go2-depth-window-memsmoke.env"
WINDOW = "configs/trudi/candidate_a_go2_depth_stairs_window_kd001.yaml"
WINDOW_N100 = "configs/trudi/candidate_a_go2_depth_stairs_window_n100_kd001.yaml"
BODY = "trudi-base-stairs-uniformnoise"
GROUP = "go2-depth-trudi-base-stairs-uniformnoise"
UPDATES, NUM_ENVS, ROLLOUT_STEPS = 3, 4096, 128
FROZEN = [
    (0, WINDOW, f"go2-depth.g1cmd.smoke.{BODY}-s0-job1-0"),
    (1, WINDOW_N100, f"go2-depth.g1cmd.smoke.{BODY}-s0-job1-1"),
]
PROFILE_LINE = next(
    line
    for line in (ROOT / "containers/kit/train.sbatch").read_text().splitlines()
    if "export RUN_PROFILE=" in line
)

CELL_SCRIPT = (
    r"""
set -eu
set -a
. "$1"
set +a
cell_id="${SLURM_ARRAY_TASK_ID:-0}"
cell_val() {
  local name="$1" per_cell
  per_cell="CELL_${cell_id}_${name}"
  if [ -n "${!per_cell:-}" ]; then printf '%s\n' "${!per_cell}"; else printf '%s\n' "${!name:-}"; fi
}
CONFIG="$(cell_val CONFIG)"
SEED="$(cell_val SEED)"
ARGS="$(cell_val ARGS)"
RUN_PURPOSE="$(cell_val RUN_PURPOSE)"
PROFILE="$(cell_val PROFILE)"
. "$2/containers/kit-naming.sh"
[ "$RUN_PURPOSE" = none ] && RUN_PURPOSE=""
export SEED
export RUN_CAMPAIGN="$CAMPAIGN"
"""
    + PROFILE_LINE
    + r"""
kit_export_wandb_fields "$TASK"
printf '%s\t%s\t%s\t%s\t%s\n' "$CONFIG" "$(kit_run_name "$TASK")" "$WANDB_RUN_GROUP" "$ARGS" "$SCALDP_MEMORY_PROBE"
"""
)


class _WsFindStub:
    """A fake ws_find on PATH so sourcing the .env resolves SIF off-cluster."""

    def __init__(self, workspace: Path):
        self.workspace = workspace

    def __enter__(self):
        self.workspace.mkdir(parents=True, exist_ok=True)
        bin_dir = self.workspace / "bin"
        bin_dir.mkdir(exist_ok=True)
        stub = bin_dir / "ws_find"
        stub.write_text(f"#!/bin/sh\necho '{self.workspace}'\n")
        stub.chmod(0o755)
        return f"{bin_dir}:/usr/bin:/bin"

    def __exit__(self, *args):
        return False


def cell(env_file: Path, idx: int, path_prefix: str) -> list[str]:
    result = subprocess.run(
        ["bash", "-c", CELL_SCRIPT, "cell", str(env_file), str(ROOT)],
        capture_output=True,
        text=True,
        env={
            "PATH": path_prefix,
            "HOME": "/home/u",
            "SLURM_ARRAY_TASK_ID": str(idx),
            "RUN_UID": f"job1-{idx}",
        },
        check=True,
    )
    return result.stdout.rstrip("\n").split("\t")


class WindowMemsmokeCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile

        cls._temp = tempfile.TemporaryDirectory()
        cls.prefix = _WsFindStub(Path(cls._temp.name) / "ws").__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def test_cells_resolve_configs_names_and_the_depth_group(self) -> None:
        for idx, config, name in FROZEN:
            with self.subTest(cell=idx):
                got_config, got_name, group, args, probe = cell(ENV, idx, self.prefix)
                self.assertEqual((got_config, got_name, group), (config, name, GROUP))
                self.assertTrue((ROOT / got_config).is_file())
                self.assertEqual(probe, "1")
                self.assertIn("--require-complete", args)
                self.assertIn("--stop-on-signal", args)
                self.assertIn("--no-training-video", args)
                self.assertIn(
                    f"--total-transitions {UPDATES * NUM_ENVS * ROLLOUT_STEPS}", args
                )
                self.assertIn("--expect-action-bounds-log-det 10.311815916045688", args)
                self.assertIn(
                    "--teacher /workspace/artifacts/go2_depth_ppo/"
                    "go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt",
                    args,
                )

    def test_budget_is_three_updates_of_4096_by_128_and_paths_stay_tree_relative(
        self,
    ) -> None:
        text = ENV.read_text(encoding="utf-8")
        self.assertEqual(UPDATES * NUM_ENVS * ROLLOUT_STEPS, 1_572_864)
        for line in (
            'export PARTITION="gpu_h100_short"',
            'export TIME="00:30:00"',
            'export ARRAY="0-1"',
            'export NUM_ENVS="4096"',
            'export ROLLOUT_STEPS="128"',
            'export SCALDP_MEMORY_PROBE="1"',
            'export ENTRY_POINT="train_trudi_mjlab.py"',
        ):
            self.assertIn(line, text)
        self.assertNotRegex(text, re.compile(r"scaldp-depth" + "-stack"))
        self.assertNotRegex(text, re.compile(r"ka_" + "jg5338"))
        self.assertIn(
            'export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"', text
        )
        self.assertIn('export SIF="$(ws_find scaldp)/unitree-rl-mjlab-cu126.sif"', text)
        for _, config, _ in FROZEN:
            resolved = load_config(ROOT / config)
            self.assertEqual(
                (resolved["training"]["rollout_steps"], NUM_ENVS),
                (ROLLOUT_STEPS, NUM_ENVS),
            )
            self.assertEqual(
                UPDATES * NUM_ENVS * resolved["training"]["rollout_steps"], 1_572_864
            )

    def test_the_memory_probe_logs_the_required_lines_and_runner_calls_it_once_per_update(
        self,
    ) -> None:
        import contextlib
        import io
        import os

        from scaldp.runs import memory_probe

        buffer = io.StringIO()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(memory_probe.ENV_FLAG, None)
            with contextlib.redirect_stdout(buffer):
                memory_probe.log_update_memory(0)
            self.assertEqual(buffer.getvalue(), "")
        source = (ROOT / "src/scaldp/runs/runner.py").read_text(encoding="utf-8")
        self.assertEqual(
            source.count("log_update_memory("),
            1,
            "trudi/runs/runner.py must call the probe exactly once, at the update site",
        )
        self.assertIn("log_update_memory(self.trainer.iteration)", source)

    def test_the_memory_probe_silence_gate_and_cpu_line(self) -> None:
        import contextlib
        import io
        import os

        from scaldp.runs import memory_probe

        with patch.dict(os.environ, {memory_probe.ENV_FLAG: "0"}):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                memory_probe.log_update_memory(1)
            self.assertEqual(buffer.getvalue(), "")
        with (
            patch.dict(os.environ, {memory_probe.ENV_FLAG: "1"}),
            patch("torch.cuda.is_available", return_value=False),
        ):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                memory_probe.log_update_memory(2)
            self.assertIn("[memprobe] update=2", buffer.getvalue())
            self.assertIn("max_memory_allocated", buffer.getvalue())
            self.assertIn("max_memory_reserved", buffer.getvalue())
            # P1: the device-wide figure needs CUDA; on CPU it is omitted, not
            # zeroed, and the line must not crash.
            self.assertNotIn("torch_cuda_mem_used_bytes", buffer.getvalue())

    def test_the_cuda_line_reports_device_wide_used_memory(self) -> None:
        import contextlib
        import io
        import os

        import torch

        from scaldp.runs import memory_probe

        with (
            patch.dict(os.environ, {memory_probe.ENV_FLAG: "1"}),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(300, 1000)),
            patch.object(torch.cuda, "max_memory_allocated", return_value=111),
            patch.object(torch.cuda, "max_memory_reserved", return_value=222),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
        ):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                memory_probe.log_update_memory(3)
        line = buffer.getvalue()
        self.assertIn("[memprobe] update=3", line)
        self.assertIn("torch_cuda_max_memory_allocated_bytes=111", line)
        self.assertIn("torch_cuda_max_memory_reserved_bytes=222", line)
        # mem_get_info()'s total - free: device-wide used, simulator included.
        self.assertIn("torch_cuda_mem_used_bytes=700", line)


if __name__ == "__main__":
    unittest.main()
