"""EF6b package 1: `--eval-spec` branches on the three legacy evaluation CLIs.

The spec fixtures are the EF1 pair doubles (empty checkpoint files); preview
reads no checkpoint, so these tests prove argv routing and refusals, not a
rollout.
"""

from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scaldp.eval import cli, legacy_routes
from .test_core_spec import ROOT, pair_data, write_pair

SCRIPTS = {
    "eval_ppo_reference": ROOT / "scripts/eval_ppo_reference.py",
    "eval_trudi_mjlab": ROOT / "scripts/eval_trudi_mjlab.py",
    "eval_routed_stratified": ROOT / "scripts/eval_routed_stratified.py",
}


def capture(function, *args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = function(*args)
    return code, out.getvalue(), err.getvalue()


def env():
    path = os.pathsep.join(
        str(ROOT / part) for part in ("src", ".", "unitree_rl_mjlab")
    )
    return {**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""}


class LegacyRouteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.spec = str(write_pair(self.temp.name))
        self.addCleanup(self.temp.cleanup)

    def test_detection_needs_the_explicit_flag(self):
        self.assertTrue(legacy_routes.requested(["stairs", "--eval-spec", "x"]))
        self.assertTrue(legacy_routes.requested(["--eval-spec=x"]))
        self.assertFalse(legacy_routes.requested(["stairs", "--episodes", "5"]))
        self.assertFalse(legacy_routes.requested(["--eval-specs", "x"]))

    def test_forwarded_argv_is_the_unified_invocation(self):
        forwarded = legacy_routes.unified_argv(
            "eval_ppo_reference",
            [
                "Unitree-Go2-Stairs-G1Cmd",
                "--eval-spec",
                self.spec,
                "--eval-operation",
                "run",
                "--cell-index",
                "2",
                "--output",
                "out",
                "--runtime-evidence",
                "evidence.json",
                "--device",
                "cuda:0",
            ],
        )
        self.assertEqual(
            forwarded,
            [
                "Unitree-Go2-Stairs-G1Cmd",
                "--operation",
                "run",
                "--spec",
                self.spec,
                "--cell-index",
                "2",
                "--output",
                "out",
                "--runtime-evidence",
                "evidence.json",
                "--device",
                "cuda:0",
            ],
        )

    def test_preview_matches_the_unified_cli(self):
        unified = capture(cli.main, ["--spec", self.spec])
        routed = capture(
            legacy_routes.main, "eval_ppo_reference", ["--eval-spec", self.spec]
        )
        self.assertEqual((unified[0], routed[0]), (0, 0))

        # Outside a job the naming uid is the process id; strip it to compare.
        def facts(text):
            preview = json.loads(text)
            for row in preview["cells"]:
                row.pop("naming")
            return preview

        self.assertEqual(facts(unified[1]), facts(routed[1]))
        self.assertEqual(len(facts(routed[1])["cells"]), 8)

    def test_legacy_flags_refuse_by_name(self):
        for cli_name, flags in (
            ("eval_ppo_reference", ["--episodes", "5", "--skip-hash"]),
            ("eval_trudi_mjlab", ["--checkpoint", "m.pt", "--sampler", "sde"]),
            ("eval_routed_stratified", ["--rows", "0", "3", "--policy", "ppo"]),
        ):
            code, out, err = capture(
                legacy_routes.main, cli_name, ["--eval-spec", self.spec, *flags]
            )
            self.assertEqual((code, out), (2, ""))
            self.assertIn("refuses legacy", err)
            self.assertIn(flags[0], err)

    def test_each_cli_admits_only_its_loader_family(self):
        code, out, err = capture(
            legacy_routes.main, "eval_trudi_mjlab", ["--eval-spec", self.spec]
        )
        self.assertEqual((code, out), (2, ""))
        self.assertIn("scan:ppo_rsl_rl", err)
        self.assertIn("depth:go2_depth_ppo", err)
        pair = copy.deepcopy(pair_data())
        pair["policies"]["depth"]["loader"] = "go2_depth_dagger"
        spec = str(write_pair(Path(self.temp.name), pair=pair))
        code, _, err = capture(
            legacy_routes.main, "eval_ppo_reference", ["--eval-spec", spec]
        )
        self.assertEqual(code, 2)
        self.assertIn("depth:go2_depth_dagger", err)
        code, _, _ = capture(
            legacy_routes.main, "eval_routed_stratified", ["--eval-spec", spec]
        )
        self.assertEqual(code, 0)

    def test_positional_task_guard_and_run_requirements_still_apply(self):
        code, _, err = capture(
            legacy_routes.main,
            "eval_ppo_reference",
            ["Unitree-Go2-Rough-G1Cmd", "--eval-spec", self.spec],
        )
        self.assertEqual(code, 2)
        self.assertIn("positional task contradicts", err)
        code, _, err = capture(
            legacy_routes.main,
            "eval_ppo_reference",
            ["--eval-spec", self.spec, "--eval-operation", "run", "--all"],
        )
        self.assertEqual(code, 2)
        self.assertIn("run requires output and verified runtime evidence", err)

    def test_scripts_route_by_flag_and_keep_legacy_help(self):
        for name, script in SCRIPTS.items():
            legacy = subprocess.run(
                [sys.executable, str(script), "--help"],
                capture_output=True,
                text=True,
                env=env(),
                stdin=subprocess.DEVNULL,
                timeout=300,
            )
            self.assertEqual(legacy.returncode, 0, legacy.stderr)
            self.assertNotIn("--eval-spec", legacy.stdout, name)
            routed = subprocess.run(
                [sys.executable, str(script), "--eval-spec", self.spec, "--episodes", "1"],
                capture_output=True,
                text=True,
                env=env(),
                stdin=subprocess.DEVNULL,
                timeout=300,
            )
            self.assertEqual(routed.returncode, 2, name)
            self.assertIn(f"{name}: --eval-spec refuses legacy", routed.stderr)


if __name__ == "__main__":
    unittest.main()
