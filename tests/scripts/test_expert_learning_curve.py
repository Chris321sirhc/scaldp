import copy
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from tests.scripts.test_eval_routed_stratified_args import load_script, parse

ROOT = Path(__file__).resolve().parents[2]


def report_module():
    spec = importlib.util.spec_from_file_location(
        "report_learning_curve", ROOT / "scripts/report_expert_learning_curve.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OverrideTests(unittest.TestCase):
    def test_override_arguments_require_the_pin_and_fixed_family(self):
        module = load_script()
        for flags in (
            ("--fixed-expert-checkpoint", "/tmp/checkpoint.pt"),
            ("--fixed-expert-sha256", "abc"),
            ("--fixed-expert-iteration", "100"),
        ):
            with self.assertRaises(SystemExit):
                module.validate_checkpoint_args(
                    parse(
                        module,
                        "--policy",
                        "experts",
                        "--protocol-checkpoint",
                        "/tmp/p.pt",
                        *flags,
                    )
                )

    def test_sha_and_internal_iteration_are_checked_before_policy_loading(self):
        module = load_script()
        config = {
            "task_id": "Unitree-Go2-Rough-G1Cmd",
            "guided_distillation": {
                "teacher": {
                    "experts": {"slopes": {"task_id": "Unitree-Go2-Slopes-G1Cmd"}}
                }
            },
        }
        frozen = copy.deepcopy(config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_100.pt"
            torch.save({"iter": 100}, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            args = parse(
                module,
                "--policy",
                "experts",
                "--fixed-expert",
                "slopes",
                "--fixed-expert-checkpoint",
                str(path),
                "--fixed-expert-sha256",
                digest,
                "--fixed-expert-iteration",
                "100",
            )
            with patch(
                "scaldp.supervision.ppo.load_ppo_teacher", return_value="loaded"
            ) as loader:
                actor, identity = module.load_fixed_override(config, args)
                self.assertEqual(actor, "loaded")
                self.assertEqual(identity["fixed_expert_transitions"], 101 * 98304)
                self.assertEqual(identity["fixed_expert_iteration"], 100)
                self.assertEqual(config, frozen)
                loader.assert_called_once_with(
                    path, args.device, expected_contract=(234, 12)
                )
            args.fixed_expert_sha256 = "0" * 64
            with (
                patch("scaldp.supervision.ppo.load_ppo_teacher") as loader,
                self.assertRaisesRegex(SystemExit, "sha256"),
            ):
                module.load_fixed_override(config, args)
            loader.assert_not_called()
            args.fixed_expert_sha256 = digest
            args.fixed_expert_iteration = 200
            with (
                patch("scaldp.supervision.ppo.load_ppo_teacher") as loader,
                self.assertRaisesRegex(SystemExit, "iter 100"),
            ):
                module.load_fixed_override(config, args)
            loader.assert_not_called()


class CurveTests(unittest.TestCase):
    def test_canonical_spawn_boundary_and_full_values(self):
        module = report_module()
        detail = {
            "family": ["stairs"] * 4,
            "length": [1, 2, 3, 1000],
            "return": [-100, -50, 10, 14],
            "fell": [1, 1, 0, 1],
            "command_progress": [0, 0, 2, 3],
            "commanded_path": [0, 0, 2, 4],
        }
        record = {
            "routed_stratified_v2/row_0/by_family": {
                "stairs": {"return_mean": -31.5, "fall_rate": 0.75}
            },
            "routed_stratified_v2/row_0/episodes_detail": detail,
        }
        cell = module.record_cell(record, 0, "stairs", 2, 0.001)
        self.assertEqual(cell["spawn_terminated"], 2)
        self.assertEqual(cell["return_excl_spawn"], 12)
        self.assertEqual(cell["fall_rate_excl_spawn"], 0.5)
        self.assertEqual(cell["return_mean"], -31.5)
        self.assertEqual(cell["fall_rate"], 0.75)
        detail["length"] = [1, 2, 1, 2]
        cell = module.record_cell(record, 0, "stairs", 2, 0.001)
        self.assertIsNone(cell["return_excl_spawn"])
        self.assertIsNone(cell["fall_rate_excl_spawn"])

    def test_first_hit_is_not_sustained_and_floor_keeps_overshoots(self):
        module = report_module()
        points = [
            {
                "iteration": it,
                "transitions": (it + 1) * 98304,
                "own_family": {"mean": {"return_excl_spawn": r}},
            }
            for it, r in ((100, None), (200, 15), (300, 10.8), (500, 7), (9999, 10))
        ]
        result = module.threshold_hits(points)
        self.assertEqual(result["within"]["1"]["iteration"], 300)
        self.assertEqual(result["within"]["2"]["iteration"], 300)
        self.assertEqual(result["at_least_final_minus"]["1"]["iteration"], 200)

    def test_mean_requires_all_four_rows(self):
        module = report_module()
        cells = {
            str(r): {"return_excl_spawn": float(i)} for i, r in enumerate((0, 3, 6, 9))
        }
        self.assertEqual(module.equal_row_mean(cells, "return_excl_spawn"), 1.5)
        cells["9"]["return_excl_spawn"] = None
        self.assertIsNone(module.equal_row_mean(cells, "return_excl_spawn"))


if __name__ == "__main__":
    unittest.main()
