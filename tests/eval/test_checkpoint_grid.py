"""A managed checkpoint grid must represent saved clocks without missing points."""

import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from scaldp.config import load_config, load_config_sources, require_recipe_launch_parameters
from scaldp.eval.checkpoint_grid import grid_points, prepare_checkpoint
from scaldp.eval.publish import policy_family

ROOT = Path(__file__).resolve().parents[2]


class CheckpointGridTests(unittest.TestCase):
    def test_regular_points_include_the_final_whole_rollout(self):
        config = load_config(ROOT / "configs/trudi/smoke_go2_depth_mixed_trudi_kd.yaml")
        config["resolved_num_envs"] = 16
        self.assertEqual(grid_points(config), (128, 256, 384))
        config["training"]["total_transitions"] = 300
        self.assertEqual(grid_points(config), (128, 256, 384))
        config["training"]["checkpoint_interval_transitions"] = 129
        self.assertEqual(grid_points(config), (256, 384))
        config["training"]["checkpoint_interval_transitions"] = 127
        with self.assertRaises(ValueError):
            grid_points(config)

    def test_source_specs_pin_the_final_suite_without_changing_exposure(self):
        config = load_config(
            ROOT / "configs/trudi/smoke_go2_depth_mixed_gaussian_am.yaml"
        )
        config["resolved_num_envs"] = 16
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model_384.pt"
            torch.save(
                {"resolved_config": config, "global_transitions": 384}, checkpoint
            )
            pins = {
                "parent_commit": "a" * 40,
                "env_commit": "b" * 40,
                "image_digest": "sha256:" + "c" * 64,
            }
            _, cells = prepare_checkpoint(
                checkpoint, Path(tmp) / "mixed", root=ROOT, pins=pins
            )
            self.assertEqual(len(cells), 4)
            self.assertEqual({cell.condition.id for cell in cells}, {"mixed"})
            self.assertEqual({cell.episodes for cell in cells}, {200})
            _, cells = prepare_checkpoint(
                checkpoint, Path(tmp) / "final", root=ROOT, pins=pins, final_suite=True
            )
            self.assertEqual(len(cells), 20)
            self.assertEqual({cell.episodes for cell in cells}, {200})

    def test_final_launch_admits_ratified_fields_and_refuses_drift(self):
        config = load_config(
            ROOT / "configs/trudi/final_go2_depth_mixed_gaussian_am1.yaml"
        )
        require_recipe_launch_parameters(config)
        config = copy.deepcopy(config)
        config["recipe_parameters"]["observations_ratified_for_real_run"] = False
        with self.assertRaisesRegex(ValueError, "observation ratification"):
            require_recipe_launch_parameters(config)
        config["recipe_parameters"]["observations_ratified_for_real_run"] = True
        require_recipe_launch_parameters(config)
        config["recipe_parameters"]["campaign_values"]["seed_ids"] = None
        with self.assertRaisesRegex(ValueError, "ratified seed_ids"):
            require_recipe_launch_parameters(config)
        config["recipe_parameters"]["campaign_values"]["seed_ids"] = [0, 1, 2]
        config["seed"] = 3
        with self.assertRaisesRegex(ValueError, "run seed"):
            require_recipe_launch_parameters(config)
        config["seed"] = 0
        config["training"]["checkpoint_interval_transitions"] = 128
        with self.assertRaisesRegex(ValueError, "disagrees"):
            require_recipe_launch_parameters(config)
        config["training"]["checkpoint_interval_transitions"] = 15_000_000
        config["training"]["total_transitions"] = 1
        with self.assertRaisesRegex(ValueError, "budget disagrees"):
            require_recipe_launch_parameters(config)

    def test_final_recipes_declare_ten_15m_points_and_round_to_completed_rollouts(self):
        for recipe in (ROOT / "configs/trudi").glob("final_go2_depth_mixed_*.yaml"):
            config = load_config(recipe)
            nominal = tuple(range(15_000_000, 150_000_001, 15_000_000))
            self.assertEqual(grid_points(config), nominal)
            config["resolved_num_envs"] = 4096
            actual = grid_points(config)
            self.assertEqual(len(actual), 10)
            rollout = 4096 * 128
            for target, step in zip(nominal, actual):
                self.assertGreaterEqual(step, target)
                self.assertLess(step - target, rollout)
                self.assertEqual(step % rollout, 0)

    def test_launchers_check_cli_seed_before_pending_observation_signoff(self):
        for student, cell, command in (
            ("trudi", "zero_kd", ["trudi", "Unitree-Go2-Rough-G1Cmd-Depth",
                              "--profile", "canonical_reverse_base"]),
            ("gaussian", "am1", ["action_matching"]),
        ):
            path = ROOT / f"configs/trudi/final_go2_depth_mixed_{student}_{cell}.yaml"
            _, config = load_config_sources(path)
            config["recipe_parameters"]["campaign_values"]["seed_ids"] = [5, 7, 11]
            config["recipe_parameters"]["observations_ratified_for_real_run"] = False
            # Use the teacher-free Base arm so pending teacher selection cannot
            # preempt the observation-signoff check. AM validates signoff before
            # resolving teachers. Positive forward teacher refusal is tested in
            # test_fwdscan_teacher.
            # Synthetic seeds only; observation signoff remains false. Neither
            # subprocess may reach environment construction or start training.
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "shared.yaml").write_bytes(
                    (ROOT / "configs/trudi/shared.yaml").read_bytes()
                )
                source = Path(tmp) / "recipe.yaml"
                source.write_text(yaml.safe_dump(config))
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/train.py"), "--family", *command,
                     "--config", str(source), "--seed", "5", "--num-envs", "16"],
                    cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                    timeout=90,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("actor/critic observation ratification", result.stderr)

    def test_final_recipe_requires_full_suite_only_at_last_point_without_cli_flag(self):
        config = load_config(ROOT / "configs/trudi/final_go2_depth_mixed_trudi_kd1.yaml")
        pins = {"parent_commit": "a" * 40, "env_commit": "b" * 40,
                "image_digest": "sha256:" + "c" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            for step, count in ((15_000_000, 4), (150_000_000, 20)):
                checkpoint = Path(tmp) / f"model_{step}.pt"
                torch.save({"resolved_config": config, "global_transitions": step}, checkpoint)
                _, cells = prepare_checkpoint(checkpoint, Path(tmp) / str(step),
                                              root=ROOT, pins=pins)
                self.assertEqual(len(cells), count)
                self.assertEqual({cell.episodes for cell in cells}, {200})
                self.assertEqual({cell.condition.horizon_steps for cell in cells}, {1000})
            with self.assertRaisesRegex(ValueError, "only at the final"):
                prepare_checkpoint(Path(tmp) / "model_15000000.pt", Path(tmp) / "refused",
                                   root=ROOT, pins=pins, final_suite=True)

    def test_depth_am_publication_keeps_reward_objective_identity(self):
        for loader, profile in (
            ("go2_depth_trudi", "canonical_reverse_base"),
            ("go2_depth_gaussian", "gaussian_reverse_base"),
        ):
            self.assertEqual(
                policy_family(
                    loader, {"profile": profile, "training_mode": "action_matching"}
                ),
                "trudi-action-matching",
            )

    def test_grid_launcher_threads_the_campaign_into_the_managed_run(self):
        import os
        from unittest.mock import patch

        from scaldp.eval import checkpoint_grid

        config = load_config(ROOT / "configs/trudi/smoke_go2_depth_mixed_trudi_kd.yaml")
        config["resolved_num_envs"] = 16
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config))
            for step in grid_points(config):
                (run_dir / f"model_{step}.pt").write_bytes(b"")
            argvs = []
            with (
                patch(
                    "scaldp.eval.checkpoint_grid.prepare_checkpoint",
                    side_effect=lambda checkpoint, output, **kwargs: (
                        Path(tmp) / "spec.yaml",
                        (),
                    ),
                ),
                patch(
                    "scaldp.eval.cli.main",
                    side_effect=lambda argv: argvs.append(list(argv)) or 0,
                ),
                patch.dict(
                    os.environ, {"RUN_CAMPAIGN": "2026-10-16-depth-recipes-trudi-smoke"}
                ),
            ):
                code = checkpoint_grid.main(
                    [
                        "--run-dir",
                        str(run_dir),
                        "--output",
                        str(Path(tmp) / "grid"),
                        "--parent-commit",
                        "a" * 40,
                        "--env-commit",
                        "b" * 40,
                        "--image-digest",
                        "sha256:" + "c" * 64,
                        "--runtime-evidence",
                        str(Path(tmp) / "runtime.json"),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(len(argvs), 3)
            for argv in argvs:
                self.assertEqual(
                    argv[argv.index("--campaign") : argv.index("--campaign") + 2],
                    ["--campaign", "2026-10-16-depth-recipes-trudi-smoke"],
                )

    def test_training_completion_does_not_count_disabled_native_evaluation(self):
        from scaldp.runs.complete import evaluations_expected

        config = load_config(
            ROOT / "configs/trudi/smoke_go2_depth_mixed_gaussian_am.yaml"
        )
        self.assertEqual(evaluations_expected(config), 0)
        config["logging"]["eval"]["enabled"] = True
        self.assertEqual(evaluations_expected(config), 3)


if __name__ == "__main__":
    unittest.main()
