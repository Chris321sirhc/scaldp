"""Subprocess import and boundary tests for R9 training evaluators."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class EvaluatorSubprocessImportTests(unittest.TestCase):
    def _run_probe(self, code: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{ROOT}/src:{ROOT}:{ROOT}/unitree_rl_mjlab"
        env.pop("MUJOCO_GL", None)
        return subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_eval_routed_stratified_import_preserves_sys_path_and_environment(self):
        code = """
import os, sys

p_before = list(sys.path)
env_before = dict(os.environ)

import scaldp.training_eval.eval_routed_stratified as m

p_after = list(sys.path)
env_after = dict(os.environ)

assert p_before == p_after, f"sys.path altered: before={p_before} after={p_after}"
assert env_before == env_after, f"os.environ altered: before={env_before} after={env_after}"
assert "MUJOCO_GL" not in os.environ, "MUJOCO_GL was set at import time"
assert m.REPO_ROOT.is_dir(), f"invalid REPO_ROOT: {m.REPO_ROOT}"
assert hasattr(m, "CLI_DESCRIPTION"), "missing CLI_DESCRIPTION"
assert m.build_parser().description == m.CLI_DESCRIPTION
"""
        result = self._run_probe(code)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_eval_crossing_clips_import_preserves_sys_path_and_environment(self):
        code = """
import os, sys

p_before = list(sys.path)
env_before = dict(os.environ)

import scaldp.training_eval.eval_crossing_clips as m

p_after = list(sys.path)
env_after = dict(os.environ)

assert p_before == p_after, f"sys.path altered: before={p_before} after={p_after}"
assert env_before == env_after, f"os.environ altered: before={env_before} after={env_after}"
assert "MUJOCO_GL" not in os.environ, "MUJOCO_GL was set at import time"
assert m.REPO_ROOT.is_dir(), f"invalid REPO_ROOT: {m.REPO_ROOT}"
assert hasattr(m, "CLI_DESCRIPTION"), "missing CLI_DESCRIPTION"
assert m.build_parser().description == m.CLI_DESCRIPTION
"""
        result = self._run_probe(code)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_evaluators_import_without_task_registration_teacher_or_logger_creation(self):
        code = """
import sys

import scaldp.training_eval.eval_routed_stratified as routed
import scaldp.training_eval.eval_crossing_clips as crossing

# Native task registration is absent: unitree_rl_mjlab is not loaded into sys.modules
assert not any(name == "unitree_rl_mjlab" or name.startswith("unitree_rl_mjlab.") for name in sys.modules), (
    "unitree_rl_mjlab was imported"
)
assert not any(name == "rsl_rl" or name.startswith("rsl_rl.") for name in sys.modules), (
    "rsl_rl was imported"
)

# No wandb session or live run is active
if "wandb" in sys.modules:
    import wandb
    assert wandb.run is None, "wandb run active on import"

# Verify exports roster is intact and all symbols resolve
for mod in (routed, crossing):
    assert hasattr(mod, "__all__"), f"{mod.__name__} missing __all__"
    for symbol in mod.__all__:
        assert hasattr(mod, symbol), f"{mod.__name__} missing export {symbol}"
"""
        result = self._run_probe(code)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_parser_and_arm_clocks_logic_intact(self):
        import scaldp.training_eval.eval_routed_stratified as routed
        import scaldp.training_eval.eval_crossing_clips as crossing

        # Parser description checks
        self.assertEqual(
            routed.build_parser().description,
            "`stratified_v2` on a routed run's mixed grid, post hoc: one policy, one sampler.",
        )
        self.assertEqual(
            crossing.build_parser().description,
            "BX qualitative crossing clips; no evaluation metrics or training changes.",
        )

        # Checkpoint validation rules in routed
        parser_routed = routed.build_parser()
        args_missing_chk = parser_routed.parse_args(["task", "--output", "out.json", "--policy", "student"])
        with self.assertRaisesRegex(SystemExit, "student takes --checkpoint"):
            routed.validate_checkpoint_args(args_missing_chk)

        args_missing_proto = parser_routed.parse_args(["task", "--output", "out.json", "--policy", "experts"])
        with self.assertRaisesRegex(SystemExit, "experts takes --protocol-checkpoint"):
            routed.validate_checkpoint_args(args_missing_proto)

        args_ppo_missing = parser_routed.parse_args(["task", "--output", "out.json", "--policy", "ppo"])
        with self.assertRaisesRegex(SystemExit, "ppo takes --checkpoint"):
            routed.validate_checkpoint_args(args_ppo_missing)

        # resolve_arm ppo rule and clock logic in crossing
        args_crossing_ppo = argparse.Namespace(
            task="task",
            policy="ppo",
            checkpoint="model_9999.pt",
            protocol_checkpoint=None,
            output="clips",
            device="cpu",
        )
        with self.assertRaisesRegex(SystemExit, "protocol-checkpoint"):
            crossing.resolve_arm(args_crossing_ppo)

        # Helper functions
        self.assertEqual(
            routed._ppo_arm("logs/rsl_rl/go2_velocity/go2.g1cmd.ppo-mixed-uniformnoise-s0-job7436413-0/model_9999.pt"),
            "mixed-ppo",
        )


if __name__ == "__main__":
    unittest.main()
