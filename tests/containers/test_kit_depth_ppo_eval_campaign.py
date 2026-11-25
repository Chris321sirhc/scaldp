"""DA scalar campaign: resolve the shell env and preflight the real evaluator."""

import json
import shlex
import subprocess
import unittest
from pathlib import Path

from tests.scripts.test_eval_routed_stratified_args import load_script

ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-08-go2-depth-ppo-stratified-eval"


class DepthPpoEvalCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(
            [
                "bash",
                "-c",
                'ws_find() { echo /kit-workspace; }; source "$1"; '
                'python -c "import os,json; print(json.dumps(dict(os.environ)))"',
                "bash",
                str(ROOT / "containers/kit/campaigns" / f"{SLUG}.env"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cls.env = json.loads(result.stdout)
        cls.evaluator = load_script()

    def test_workspace_and_array_budget(self):
        for key, value in {
            "CAMPAIGN": SLUG,
            "LOGS": "/kit-workspace/kisski-runs",
            "ARRAY": "0-3",
            "PARTITION": "gpu_h100_short",
            "TIME": "00:30:00",
            "ENTRY_POINT": "eval_routed_stratified.py",
            "RUN_SITE": "kit",
            "RUN_PROFILE": "go2-depth",
            "RUN_CAMPAIGN": SLUG,
            "RUN_PURPOSE": "probe",
        }.items():
            self.assertEqual(self.env[key], value, key)
        self.assertNotIn("CELL_4_ARGS", self.env)

    def test_four_checkpoints_pass_scalar_depth_preflight(self):
        outputs = set()
        for cell, step in enumerate((3563, 4072, 4581, 5086)):
            with self.subTest(cell=cell):
                args = self.evaluator.build_parser().parse_args(
                    [self.env["TASK"], *shlex.split(self.env[f"CELL_{cell}_ARGS"])]
                )
                self.evaluator.validate_checkpoint_args(args)
                self.assertEqual(args.task, "Unitree-Go2-Stairs-G1Cmd-Depth")
                self.assertEqual(args.policy, "depth-ppo")
                self.assertEqual(
                    args.checkpoint,
                    "logs/rsl_rl/go2_depth_velocity/"
                    "go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/"
                    f"model_{step}.pt",
                )
                self.assertEqual(
                    args.protocol_checkpoint,
                    "artifacts/kit-eval-protocol/model_144179200.pt",
                )
                self.assertEqual(
                    (args.rows, args.episodes, args.sampler), ([0, 3, 6, 9], 200, "ode")
                )
                self.assertTrue(args.wandb)
                self.assertIsNone(args.clips)
                self.assertIsNone(args.clip_policy)
                self.assertEqual(
                    args.output, f"logs/{SLUG}/depth-ppo-model_{step}-ode.json"
                )
                outputs.add(args.output)
        self.assertEqual(len(outputs), 4)
