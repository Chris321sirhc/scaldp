"""Behavioral tests for the verifier's Slurm-log completion evidence mode (T42).

`VERIFY_COMPLETION_SOURCE=slurm-out` replaces only the `run_complete.json` check. It exists
for the W-0i array 6923947, launched without `--require-complete`. Every artifact-grid check
after the marker stays in force. The fixtures, the imageio stub and the subprocess invocation
are reused from tests/test_trudi_verify_100m.py, so both files exercise the real script.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from .test_trudi_verify_100m import (  # noqa: E402
    ACTUAL,
    BASE_ENV,
    IMAGEIO_STUB_V2,
    ITERATIONS,
    VERIFIER,
    build_run_dir,
)


def write_slurm_out(
    path: Path,
    run: Path,
    *,
    iteration: int = ITERATIONS,
    transitions: int = ACTUAL,
    final_name: str = "model_final.pt",
    final_run_name: str | None = None,
    exit_code: int = 0,
    exit_run_name: str | None = None,
    extra: tuple[str, ...] = (),
) -> Path:
    container_dir = "/workspace/logs/trudi/reverse/Unitree-G1-Stairs"
    lines = [
        "===== Base TruDi box arms | mode=full arm=teacherbox route=tanhrate =====",
        "[trudi] action bounds verified: rule=None cap=None sum(log c)=15.618156843436758",
        json.dumps(
            {
                "actor_loss": 0.1,
                "iteration": iteration - 1,
                "transitions": transitions - 4096 * 128,
            }
        ),
        json.dumps(
            {"actor_loss": 0.1, "iteration": iteration, "transitions": transitions}
        ),
        f"[trudi] final checkpoint: {container_dir}/{final_run_name or run.name}/{final_name}",
        *extra,
        f"===== Base TruDi box arms | mode=full arm=teacherbox exit={exit_code} "
        f"run_dir={container_dir}/{exit_run_name or run.name} =====",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class SlurmOutCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory()
        stub = Path(cls._temp.name) / "stub"
        (stub / "imageio").mkdir(parents=True)
        (stub / "imageio" / "__init__.py").write_text("", encoding="utf-8")
        (stub / "imageio" / "v2.py").write_text(IMAGEIO_STUB_V2, encoding="utf-8")
        cls.stub_dir = stub

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def run_verifier(
        self, run: Path, **env_overrides: str
    ) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if not k.startswith("VERIFY_")}
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(self.stub_dir), env.get("PYTHONPATH", "")) if part
        )
        env.update(BASE_ENV)
        env.update(env_overrides)
        return subprocess.run(
            [sys.executable, str(VERIFIER), str(run)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )

    def unmarked_run(self) -> tuple[Path, Path]:
        root = Path(tempfile.mkdtemp(dir=self._temp.name))
        run = build_run_dir(root)
        (run / "run_complete.json").unlink()
        return run, root / "job.out"

    def slurm_out_env(self, out: Path) -> dict[str, str]:
        return {"VERIFY_COMPLETION_SOURCE": "slurm-out", "VERIFY_SLURM_OUT": str(out)}

    def test_complete_log_passes_without_a_marker(self) -> None:
        run, out = self.unmarked_run()
        write_slurm_out(out, run)
        proc = self.run_verifier(run, **self.slurm_out_env(out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("VERIFY_COMPLETION_SOURCE=slurm-out", proc.stdout)
        self.assertIn("completion verifier: PASS", proc.stdout)
        self.assertFalse(
            (run / "run_complete.json").exists(), "the mode must not write a marker"
        )

    def test_default_marker_mode_still_rejects_an_unmarked_run(self) -> None:
        run, out = self.unmarked_run()
        write_slurm_out(out, run)
        proc = self.run_verifier(run)
        self.assertNotEqual(proc.returncode, 0)

    def test_slurm_out_mode_needs_the_log_path(self) -> None:
        run, _ = self.unmarked_run()
        proc = self.run_verifier(run, VERIFY_COMPLETION_SOURCE="slurm-out")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("VERIFY_SLURM_OUT", proc.stderr)

    def test_short_last_iteration_fails(self) -> None:
        run, out = self.unmarked_run()
        write_slurm_out(
            out, run, iteration=ITERATIONS - 1, transitions=ACTUAL - 4096 * 128
        )
        proc = self.run_verifier(run, **self.slurm_out_env(out))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("last iteration record", proc.stderr)

    def test_signal_stop_checkpoint_fails(self) -> None:
        run, out = self.unmarked_run()
        write_slurm_out(out, run, final_name="model_20447232.pt")
        proc = self.run_verifier(run, **self.slurm_out_env(out))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("final checkpoint", proc.stderr)

    def test_nonzero_launcher_exit_fails(self) -> None:
        run, out = self.unmarked_run()
        write_slurm_out(out, run, exit_code=1)
        proc = self.run_verifier(run, **self.slurm_out_env(out))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("launcher exit", proc.stderr)

    def test_log_for_another_run_dir_fails(self) -> None:
        run, out = self.unmarked_run()
        write_slurm_out(out, run, final_run_name="other-run", exit_run_name="other-run")
        proc = self.run_verifier(run, **self.slurm_out_env(out))
        self.assertNotEqual(proc.returncode, 0)

    def test_traceback_or_incomplete_record_fails(self) -> None:
        for line in (
            "Traceback (most recent call last):",
            "[trudi] required completion failed: training stopped by signal",
        ):
            run, out = self.unmarked_run()
            write_slurm_out(out, run, extra=(line,))
            proc = self.run_verifier(run, **self.slurm_out_env(out))
            self.assertNotEqual(proc.returncode, 0, line)

    def test_unknown_completion_source_fails(self) -> None:
        run, _ = self.unmarked_run()
        proc = self.run_verifier(run, VERIFY_COMPLETION_SOURCE="guess")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("VERIFY_COMPLETION_SOURCE", proc.stderr)

    def test_artifact_grid_is_still_enforced(self) -> None:
        run, out = self.unmarked_run()
        write_slurm_out(out, run)
        (run / f"evaluation_{ACTUAL}.json").unlink()
        proc = self.run_verifier(run, **self.slurm_out_env(out))
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
