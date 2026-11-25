import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "containers/kit-go2-depth-stairs-common.sh"
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
CONFIG = "configs/trudi/managed_go2_depth_ppo_intent.yaml"


def hashed_inputs():
    text = COMMON.read_text()
    match = re.search(r"local -a inputs=\((.*?)\n  \)", text, re.S)
    if match is None:
        raise AssertionError("stairs provenance input list was not found")
    return match.group(1).split()


class ManagedDepthStairsPpoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        for path in hashed_inputs():
            source = ROOT / path
            destination = self.root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_file():
                shutil.copyfile(source, destination)
            else:
                destination.write_text("synthetic hashed input\n")

        (self.root / ".scaldp-commit").write_text("a" * 40 + "\n")
        (self.root / ".scaldp-mjlab-commit").write_text("b" * 40 + "\n")
        kit_run = self.root / "containers/kit-run.sh"
        kit_run.write_text(
            "#!/usr/bin/env bash\n"
            "python3 - \"$@\" <<'PY'\n"
            "import json, os, pathlib, sys\n"
            "pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps({"
            "'args': sys.argv[1:], 'env': dict(os.environ)}))\n"
            "PY\n"
        )
        kit_run.chmod(0o755)
        self.capture = self.root / "capture.json"
        self.env = {
            **os.environ,
            "REPO": str(self.root),
            "CAPTURE": str(self.capture),
            "TASK": TASK,
            "CONFIG": CONFIG,
            "RUN_ALGO": "ppo",
            "CAMPAIGN": "2026-10-16-go2-depth-stairs-smoke",
            "RUN_PURPOSE": "smoke",
            "RUN_PROFILE": "go2-depth",
            "RUN_NAME": "go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job123",
            "SEED": "0",
            "NUM_ENVS": "4096",
            "ROLLOUT_STEPS": "24",
            "TARGET_UPDATES": "50",
            "DEPTH_STAIRS_PROVENANCE": "1",
            "WANDB_MODE": "online",
            "WANDB_API_KEY": "SYNTHETIC_KEY",
            "ARGS": "--agent.save-interval=1",
        }
        for key in ("SCALDP_DEPTH_SMOKE_WITNESSES", "SCALDP_SOURCE_COMMIT", "SCALDP_COMMIT",
                    "SCALDP_WORKING_COMMIT", "SCALDP_MJLAB_COMMIT", "SCALDP_INPUT_SHA256"):
            self.env.pop(key, None)

    def run_managed(self, **overrides):
        script = (
            'source "$REPO/containers/managed-ppo.sh"; '
            'scaldp_managed_ppo'
        )
        return subprocess.run(
            ["bash", "-c", script],
            env={**self.env, **overrides},
            text=True,
            capture_output=True,
        )

    def captured(self):
        return json.loads(self.capture.read_text())

    def test_native_camera_intent_targets_and_stable_run_name_reach_kit_run(self):
        for target in ("25", "50", "5087"):
            with self.subTest(target=target):
                self.capture.unlink(missing_ok=True)
                result = self.run_managed(TARGET_UPDATES=target)
                self.assertEqual(result.returncode, 0, result.stderr)
                captured = self.captured()
                args = captured["args"]
                self.assertEqual(args[0], TASK)
                self.assertLess(args.index("--eval-preflight"), args.index(f"/workspace/{CONFIG}"))
                self.assertIn(f"/workspace/{CONFIG}", args)
                self.assertIn(f"--agent.max-iterations={target}", args)
                self.assertIn("--agent.num-steps-per-env=24", args)
                self.assertIn("--agent.save-interval=1", args)
                self.assertEqual(captured["env"]["RUN_NAME"], self.env["RUN_NAME"])
                self.assertEqual(captured["env"]["SCALDP_DEPTH_SMOKE_WITNESSES"], "")
                self.assertEqual(captured["env"]["SCALDP_SOURCE_COMMIT"], "a" * 40)
                self.assertEqual(captured["env"]["SCALDP_COMMIT"], "a" * 40)
                self.assertEqual(captured["env"]["SCALDP_WORKING_COMMIT"], "a" * 40)
                self.assertEqual(captured["env"]["SCALDP_MJLAB_COMMIT"], "b" * 40)
                self.assertEqual(len(captured["env"]["SCALDP_INPUT_SHA256"]), 64)
                self.assertFalse(any("--resume" in arg or "--load-run" in arg for arg in args))
                self.assertFalse(any("teacher" in arg or "student" in arg for arg in args))

    def test_witness_zero_becomes_empty_and_one_is_preserved(self):
        for value, expected in (("0", ""), ("1", "1"), (None, "")):
            with self.subTest(value=value):
                self.capture.unlink(missing_ok=True)
                overrides = {} if value is None else {"SCALDP_DEPTH_SMOKE_WITNESSES": value}
                result = self.run_managed(**overrides)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.captured()["env"]["SCALDP_DEPTH_SMOKE_WITNESSES"], expected)

    def test_invalid_identity_witness_and_target_refuse_before_kit_run(self):
        cases = (
            {"TARGET_UPDATES": "0"},
            {"TARGET_UPDATES": "5088"},
            {"TASK": "Unitree-Go2-Rough-G1Cmd-Depth"},
            {"SEED": "1"},
            {"NUM_ENVS": "2"},
            {"ROLLOUT_STEPS": "16"},
            {"SCALDP_DEPTH_SMOKE_WITNESSES": "false"},
            {"SCALDP_COMMIT": "d" * 40},
            {"SCALDP_MJLAB_COMMIT": "d" * 40},
            {"SCALDP_INPUT_SHA256": "d" * 64},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.capture.unlink(missing_ok=True)
                result = self.run_managed(**overrides)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.capture.exists())
                self.assertNotIn("SYNTHETIC_KEY", result.stdout + result.stderr)

    def test_missing_intent_refuses_before_kit_run(self):
        intent = self.root / CONFIG
        intent.unlink()
        result = self.run_managed()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing camera PPO evaluation intent", result.stderr)
        self.assertFalse(self.capture.exists())


if __name__ == "__main__":
    unittest.main()
