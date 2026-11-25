"""Fresh subprocess tests verify that R9 owner imports cause no side effects at import time,
and that native lookup precedence and MUJOCO_GL defaults are preserved at command execution.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]

OWNER_MODULES = (
    "scaldp.tooling.teacher_box",
    "scaldp.tooling.wandb_name_audit",
    "scaldp.tooling.smoke_dppo_mjlab",
    "scaldp.tooling.check_trudi_seeded_resume",
    "scaldp.tooling.probe_lateral_command",
    "scaldp.tooling.logging_smoke",
    "scaldp.reporting.run_report",
    "scaldp.playback.ppo_router_demo",
    "scaldp.eval.go2_final_smoke",
    "scaldp.eval.diagnostics.candidate_a_teacher_walks",
)


class R9BootstrapImportTests(unittest.TestCase):
    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = ":".join((str(ROOT / "src"), str(ROOT)))
        env.pop("MUJOCO_GL", None)
        return env

    def test_owner_imports_do_not_mutate_sys_path_or_mujoco_gl_or_register_tasks(self) -> None:
        probe_script = """
import importlib
import os
import sys

from mjlab.tasks.registry import list_tasks

p_before = list(sys.path)
gl_before = os.environ.get("MUJOCO_GL")
tasks_before = set(list_tasks())

mod = importlib.import_module(sys.argv[1])

assert sys.path == p_before, f"sys.path changed by {sys.argv[1]}: before={p_before}, after={sys.path}"
assert os.environ.get("MUJOCO_GL") == gl_before, f"MUJOCO_GL changed by {sys.argv[1]}: before={gl_before}, after={os.environ.get('MUJOCO_GL')}"
tasks_after = set(list_tasks())
assert tasks_after == tasks_before, f"Tasks registered by {sys.argv[1]}: {tasks_after - tasks_before}"
"""
        for module in OWNER_MODULES:
            with self.subTest(module=module):
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", probe_script, module],
                    cwd=ROOT,
                    env=self._base_env(),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, f"{module} failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}")

    def test_smoke_dppo_mjlab_runtime_precedence_and_mujoco_gl(self) -> None:
        probe_script = """
import os
import sys
from unittest.mock import patch
from scaldp.tooling import smoke_dppo_mjlab

call_order = []
def stub_build_mjlab_env(*args, **kwargs):
    call_order.append({
        "call": "build_mjlab_env",
        "sys_path_prefix": list(sys.path[:3]),
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
    })
    raise SystemExit(0)

with patch("sys.argv", ["smoke_dppo_mjlab.py", "--device", "cpu", "--num-envs", "1"]), \
     patch("scaldp.envs.mjlab.build_mjlab_env", side_effect=stub_build_mjlab_env):
    try:
        smoke_dppo_mjlab.main()
    except SystemExit as exc:
        assert exc.code == 0

assert len(call_order) == 1, f"Expected 1 call, got {len(call_order)}"
expected_prefix = [
    str(smoke_dppo_mjlab.REPO_ROOT / "src"),
    str(smoke_dppo_mjlab.REPO_ROOT),
    str(smoke_dppo_mjlab.REPO_ROOT / "unitree_rl_mjlab"),
]
assert call_order[0]["sys_path_prefix"] == expected_prefix, f"Prefix mismatch: {call_order[0]['sys_path_prefix']} != {expected_prefix}"
assert call_order[0]["mujoco_gl"] == "egl"
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_script],
            cwd=ROOT,
            env=self._base_env(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")

    def test_probe_lateral_command_runtime_precedence_and_mujoco_gl(self) -> None:
        probe_script = """
import os
import sys
from unittest.mock import patch
from scaldp.tooling import probe_lateral_command

call_order = []
def stub_probe(*args, **kwargs):
    call_order.append({
        "call": "probe",
        "sys_path_prefix": list(sys.path[:3]),
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
    })

with patch("sys.argv", ["probe_lateral_command.py", "--steps", "1", "--envs", "1"]), \
     patch.object(probe_lateral_command, "probe", side_effect=stub_probe):
    probe_lateral_command.main()

assert len(call_order) == 2, f"Expected 2 probe calls, got {len(call_order)}"
expected_prefix = [
    str(probe_lateral_command.REPO_ROOT / "src"),
    str(probe_lateral_command.REPO_ROOT),
    str(probe_lateral_command.REPO_ROOT / "unitree_rl_mjlab"),
]
for entry in call_order:
    assert entry["sys_path_prefix"] == expected_prefix, f"Prefix mismatch: {entry['sys_path_prefix']} != {expected_prefix}"
    assert entry["mujoco_gl"] == "egl"
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_script],
            cwd=ROOT,
            env=self._base_env(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")

    def test_candidate_a_teacher_walks_runtime_precedence_and_mujoco_gl(self) -> None:
        probe_script = """
import os
import sys
from unittest.mock import patch
from scaldp.eval.diagnostics import candidate_a_teacher_walks

call_order = []
def stub_build_mjlab_env(*args, **kwargs):
    call_order.append({
        "call": "build_mjlab_env",
        "sys_path_prefix": list(sys.path[:3]),
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
    })
    raise SystemExit(0)

dummy_config = {
    "task_id": "Unitree-G1-Stairs",
    "contract": {
        "actor_observation_dim": 285,
        "critic_observation_dim": 300,
        "action_dim": 29,
        "control_frequency_hz": 50,
    },
}

with patch("sys.argv", ["candidate_a_teacher_walks.py", "--teacher", "dummy_teacher.pt", "--output", "dummy_out.json"]), \
     patch.object(candidate_a_teacher_walks, "load_config", return_value=dummy_config), \
     patch.object(candidate_a_teacher_walks, "resolve_guided_config", return_value={}), \
     patch.object(candidate_a_teacher_walks, "parse_guided_settings", return_value={}), \
     patch("scaldp.envs.mjlab.build_mjlab_env", side_effect=stub_build_mjlab_env):
    try:
        candidate_a_teacher_walks.main()
    except SystemExit as exc:
        assert exc.code == 0

assert len(call_order) == 1, f"Expected 1 call, got {len(call_order)}"
expected_prefix = [
    str(candidate_a_teacher_walks.REPO_ROOT / "src"),
    str(candidate_a_teacher_walks.REPO_ROOT),
    str(candidate_a_teacher_walks.REPO_ROOT / "unitree_rl_mjlab"),
]
assert call_order[0]["sys_path_prefix"] == expected_prefix, f"Prefix mismatch: {call_order[0]['sys_path_prefix']} != {expected_prefix}"
assert call_order[0]["mujoco_gl"] == "egl"
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_script],
            cwd=ROOT,
            env=self._base_env(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")

    def test_runtime_preserves_explicit_mujoco_gl_env(self) -> None:
        probe_script = """
import os
import sys
from unittest.mock import patch
from scaldp.tooling import smoke_dppo_mjlab

call_order = []
def stub_build_mjlab_env(*args, **kwargs):
    call_order.append(os.environ.get("MUJOCO_GL"))
    raise SystemExit(0)

with patch("sys.argv", ["smoke_dppo_mjlab.py", "--device", "cpu", "--num-envs", "1"]), \
     patch("scaldp.envs.mjlab.build_mjlab_env", side_effect=stub_build_mjlab_env):
    try:
        smoke_dppo_mjlab.main()
    except SystemExit as exc:
        assert exc.code == 0

assert call_order == ["osmesa"], f"Expected osmesa, got {call_order}"
"""
        env = self._base_env()
        env["MUJOCO_GL"] = "osmesa"
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
