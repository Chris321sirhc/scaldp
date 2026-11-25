"""Resume legs and the post-training checkpoint grid in containers/kit/train.sbatch.

The real launcher body runs against a stub kit-launch-common.sh and a stub
apptainer that plays both the trainer and the grid scorer through the binds it
is handed. Each test drives one leg and checks what the next leg would see.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "containers/kit/train.sbatch"
CAMPAIGN = "2026-10-17-legs-grid-test"

STUB_HELPER = """\
kit_launch_init() { source "$REPO/containers/site-profile.sh"; }
kit_log_args() { KIT_LOG_ARGS=(); }
LOGS="${STUB_LOGS:?}"
CACHE="${STUB_CACHE:-/tmp}"
SIF="${STUB_SIF:-stub.sif}"
KIT_WANDB_ENV=(--env STUB=1)
KIT_TMP_BIND=()
WANDB_MODE=disabled
"""

# Records one line per call (trainer | grid | preflight) and writes the files
# the real programs would write through the logs bind.
STUB_APPTAINER = """\
#!/usr/bin/env python3
import json, os, sys
argv = sys.argv[1:]
binds = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
def host(path):
    best = max((b for b in binds if path.startswith(b.split(":", 1)[1] + "/")),
               key=lambda b: len(b.split(":", 1)[1]))
    h, c = best.split(":", 1)
    return h + path[len(c):]
log = open(os.environ["STUB_CALLS"], "a")
if "--eval-preflight-only" in argv:
    log.write("preflight\\n"); sys.exit(0)
if "scripts/eval_checkpoint_grid.py" in argv:
    out = host(argv[argv.index("--output") + 1])
    log.write("grid " + " ".join(argv[argv.index("--image-digest") + 1:argv.index("--image-digest") + 2]) + "\\n")
    os.makedirs(out, exist_ok=False)
    json.dump({"state": "complete", "checkpoints": []}, open(out + "/grid.json", "w"), indent=2)
    sys.exit(int(os.environ.get("STUB_GRID_EXIT", "0")))
run_dir = host(argv[argv.index("--run-dir") + 1])
os.makedirs(run_dir, exist_ok=True)
log.write("trainer" + (" resume" if "--resume" in argv else "") + "\\n")
open(run_dir + "/model_1000.pt", "w").write("x")
if os.environ.get("STUB_FINISH") == "1":
    json.dump({"actual_transitions": 2000, "target_transitions": 2000},
              open(run_dir + "/run_complete.json", "w"))
sys.exit(int(os.environ.get("STUB_TRAIN_EXIT", "0")))
"""


class TrainLegsGridTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tree = Path(temp.name)
        self.repo = self.tree / "repo"
        (self.repo / "containers/kit").mkdir(parents=True)
        (self.repo / "containers/kit-launch-common.sh").write_text(STUB_HELPER)
        shutil.copy2(ROOT / "containers/kit/run-lookup.sh", self.repo / "containers/kit/run-lookup.sh")
        shutil.copy2(ROOT / "containers/kit-naming.sh", self.repo / "containers/kit-naming.sh")
        shutil.copy2(ROOT / "containers/site-profile.sh", self.repo / "containers/site-profile.sh")
        (self.repo / ".scaldp-commit").write_text("a" * 40 + "\n")
        (self.repo / ".scaldp-mjlab-commit").write_text("b" * 40 + "\n")
        self.bin = self.tree / "bin"
        self.bin.mkdir()
        (self.bin / "python3").symlink_to(sys.executable)
        apptainer = self.bin / "apptainer"
        apptainer.write_text(STUB_APPTAINER.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
        apptainer.chmod(0o755)
        self.logs = self.tree / "logs"
        (self.logs / "receipts").mkdir(parents=True)
        (self.logs / "receipts/image-digest").write_text("sha256:" + "c" * 64 + "\n")
        self.calls = self.tree / "calls"

    def _squeue(self, left: str) -> None:
        squeue = self.bin / "squeue"
        squeue.write_text(f"#!/bin/sh\necho '{left}'\n")
        squeue.chmod(0o755)

    def _leg(self, job: str, **extra: str) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.tree / "home"),
            "LANG": "C",
            "REPO": str(self.repo),
            "STUB_LOGS": str(self.logs),
            "STUB_CALLS": str(self.calls),
            "CAMPAIGN": CAMPAIGN,
            "CONFIG": "configs/trudi/x.yaml",
            "TASK": "Unitree-Go2-Rough-G1Cmd-Depth",
            "ENTRY_POINT": "train_trudi_mjlab.py",
            "SEED": "0",
            "PARTITION": "p",
            "TIME": "01:00:00",
            "RUN_PURPOSE": "smoke",
            "RUN_ALGO": "trudi-base",
            "RUN_PROFILE": "go2-depth",
            "GRID_AFTER_TRAINING": "1",
            "SLURM_JOB_ID": job,
            **extra,
        }
        return subprocess.run(["bash", str(TRAIN)], env=env, capture_output=True, text=True, timeout=60)

    def _calls(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def _run_dir(self) -> Path:
        (run_dir,) = [p for p in (self.logs / CAMPAIGN).iterdir() if p.is_dir()]
        return run_dir

    def test_stopped_leg_skips_grid_and_next_leg_resumes_then_scores(self) -> None:
        self._squeue("2:00:00")
        first = self._leg("100")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(self._calls(), ["preflight", "trainer"])
        second = self._leg("101", STUB_FINISH="1")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self._calls(), ["preflight", "trainer", "trainer resume", "grid sha256:" + "c" * 64])
        self.assertTrue((self._run_dir() / "managed-grid/grid.json").is_file())

    def test_complete_cell_skips_trainer_and_scored_grid(self) -> None:
        self._squeue("2:00:00")
        self.assertEqual(self._leg("100", STUB_FINISH="1").returncode, 0)
        spare = self._leg("101")
        self.assertEqual(spare.returncode, 0, spare.stderr)
        self.assertEqual(self._calls(), ["preflight", "trainer", "grid sha256:" + "c" * 64])
        self.assertIn("training already complete", spare.stdout)
        self.assertIn("grid already complete", spare.stdout)

    def test_short_remaining_time_defers_grid_to_next_leg(self) -> None:
        self._squeue("10:00")
        first = self._leg("100", STUB_FINISH="1", GRID_MIN_SECONDS="3600")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("grid deferred", first.stdout)
        self.assertEqual(self._calls(), ["preflight", "trainer"])
        self._squeue("1-00:00:00")
        second = self._leg("101", GRID_MIN_SECONDS="3600")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self._calls(), ["preflight", "trainer", "grid sha256:" + "c" * 64])

    def test_partial_grid_is_moved_aside_before_rescoring(self) -> None:
        self._squeue("2:00:00")
        self._leg("100", STUB_FINISH="1", STUB_GRID_EXIT="1")
        grid = self._run_dir() / "managed-grid"
        (grid / "grid.json").write_text('{"state": "preview"}')
        again = self._leg("101")
        self.assertEqual(again.returncode, 0, again.stderr)
        partial = [p.name for p in self._run_dir().iterdir() if p.name.startswith("managed-grid.partial-")]
        self.assertEqual(len(partial), 1)
        self.assertIn('"complete"', (grid / "grid.json").read_text())

    def test_failed_training_never_scores(self) -> None:
        self._squeue("2:00:00")
        result = self._leg("100", STUB_TRAIN_EXIT="3")
        self.assertEqual(result.returncode, 3)
        self.assertEqual(self._calls(), ["preflight", "trainer"])

    def test_aborted_training_preserves_exit_134(self) -> None:
        self._squeue("2:00:00")
        result = self._leg("100", STUB_TRAIN_EXIT="134")
        self.assertEqual(result.returncode, 134)
        self.assertEqual(self._calls(), ["preflight", "trainer"])

    def test_cell_specific_run_algo(self) -> None:
        self._squeue("2:00:00")
        result = self._leg(
            "100", RUN_ALGO="trudi-base", CELL_0_RUN_ALGO="trudi-action-matching",
            CELL_0_ENTRY_POINT="train_trudi_mjlab.py", GRID_AFTER_TRAINING="0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("trudi-action-matching", self._run_dir().name)


if __name__ == "__main__":
    unittest.main()
