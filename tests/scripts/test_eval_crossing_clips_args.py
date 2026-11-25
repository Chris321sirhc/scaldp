"""`--policy ppo` on the crossing/ceiling clip tool (brief CQ package 4).

Loads the real script module and pins the argument surface and the ppo guard;
the recording itself is `record_matched_clips` with the same tile/spawn/command
arguments as the expert/control/kd cells, already covered by the stratified
clip tests.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/eval_crossing_clips.py"


def load_module():
    # eval_crossing_clips imports eval_routed_stratified as a sibling script,
    # which works when it runs as `python scripts/eval_crossing_clips.py` but
    # not under importlib; the loader supplies the same scripts/ entry.
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "eval_crossing_clips_under_test", SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse(module, *flags: str):
    return module.build_parser().parse_args(["Unitree-Go2-Rough-G1Cmd", *flags])


class CrossingClipArgsTests(unittest.TestCase):
    def test_ppo_is_a_policy_choice_and_defaults_match_bx(self):
        module = load_module()
        args = parse(
            module,
            "--policy",
            "ppo",
            "--checkpoint",
            "model_9999.pt",
            "--protocol-checkpoint",
            "protocol.pt",
            "--output",
            "clips",
        )
        self.assertEqual(args.policy, "ppo")
        self.assertEqual(args.families, ["stairs", "slopes", "rough", "waves"])
        self.assertEqual(args.rows, [0, 6])
        self.assertEqual(args.rough_row, 6)
        self.assertEqual(args.seconds, 10)

    def test_ceiling_arguments_survive_a_parse(self):
        module = load_module()
        args = parse(
            module,
            "--policy",
            "ppo",
            "--checkpoint",
            "model_9999.pt",
            "--protocol-checkpoint",
            "protocol.pt",
            "--output",
            "clips",
            "--families",
            "stairs",
            "rough",
            "--rows",
            "3",
            "--rough-row",
            "9",
            "--seconds",
            "20",
        )
        self.assertEqual(args.families, ["stairs", "rough"])
        self.assertEqual(args.rows, [3])
        self.assertEqual(args.rough_row, 9)
        self.assertEqual(args.seconds, 20)

    def test_ppo_without_protocol_checkpoint_is_refused(self):
        module = load_module()
        args = argparse.Namespace(
            task="Unitree-Go2-Rough-G1Cmd",
            policy="ppo",
            checkpoint="model_9999.pt",
            protocol_checkpoint=None,
            output="clips",
            device="cpu",
        )
        with self.assertRaisesRegex(SystemExit, "protocol-checkpoint"):
            module.resolve_arm(args)


if __name__ == "__main__":
    unittest.main()
