from __future__ import annotations

import importlib
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def _load_modules():
    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: (lambda function: function)
    fake_yaml = types.ModuleType("yaml")
    fake_yaml.safe_load = lambda stream: {}
    with patch.dict(sys.modules, {"torch": fake_torch, "yaml": fake_yaml}):
        config = importlib.import_module("scaldp.config")
        mjlab = importlib.import_module("scaldp.envs.mjlab")
        video = importlib.import_module("scaldp.media.video")
    return config, mjlab, video


class _Array:
    shape = (3, 4)

    def __init__(self):
        self.value = None

    def __getitem__(self, index):
        return ("origin", *index)

    def __setitem__(self, index, value):
        del index
        self.value = value


class _ScalarArray(_Array):
    shape = (3,)


class QualitativeMediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.mjlab, cls.video = _load_modules()

    def test_clean_removes_declared_disturbances_and_retains_unoise(self):
        spec = self.config.qualitative_profile_spec(
            "clean-qualitative", "Unitree-G1-Stairs", (0.5, 0.0, 0.0)
        )
        self.assertEqual(
            spec["removed_disturbances"],
            [
                "push_robot",
                "foot_friction",
                "encoder_bias",
                "base_com",
                "reset_base_xy_yaw",
            ],
        )
        self.assertEqual(spec["observation_mode"], "bare_unoise")
        self.assertEqual(spec["evidence_role"], "qualitative_only")
        stress = self.config.qualitative_profile_spec(
            "stress-qualitative", "Unitree-G1-Stairs", (0.5, 0.0, 0.0)
        )
        self.assertEqual(stress["removed_disturbances"], [])
        self.assertIn("push_robot", stress["retained_disturbances"])

    def test_profile_config_mutation_is_private_and_exact(self):
        event_names = (
            "push_robot",
            "foot_friction",
            "encoder_bias",
            "base_com",
            "reset_base",
        )
        events = {
            name: SimpleNamespace(
                params={"pose_range": {"x": (-1, 1), "y": (-1, 1), "yaw": (-1, 1)}}
            )
            for name in event_names
        }
        config = SimpleNamespace(
            scene=SimpleNamespace(
                terrain=SimpleNamespace(
                    terrain_generator=SimpleNamespace(curriculum=True)
                )
            ),
            curriculum={"terrain_levels": object()},
            commands=SimpleNamespace(
                __getitem__=lambda self, key: None,
            ),
            events=events,
            metrics={"command_progress_rate": object(), "other_metric": object()},
        )
        config.commands = {
            "twist": SimpleNamespace(
                ranges=SimpleNamespace(
                    lin_vel_x=None, lin_vel_y=None, ang_vel_z=None, heading=None
                ),
                heading_command=True,
                rel_standing_envs=0.5,
                resampling_time_range=(1.0, 2.0),
            )
        }
        spec = self.config.qualitative_profile_spec(
            "clean-qualitative", "Unitree-G1-Stairs", (0.5, 0.0, 0.0)
        )
        from scaldp.envs.recipe import _apply_qualitative_config

        _apply_qualitative_config(config, spec)
        self.assertEqual(set(config.events), {"reset_base"})
        self.assertEqual(
            config.events["reset_base"].params["pose_range"]["x"], (0.0, 0.0)
        )
        self.assertEqual(config.commands["twist"].ranges.lin_vel_x, (0.5, 0.5))
        self.assertFalse(config.commands["twist"].heading_command)
        self.assertTrue(config.scene.terrain.terrain_generator.curriculum)
        self.assertNotIn("terrain_levels", config.curriculum)
        self.assertNotIn("command_progress_rate", config.metrics)
        self.assertIn("other_metric", config.metrics)

    def test_tile_assignment_is_deterministic_and_legal(self):
        origins = _Array()
        terrain = SimpleNamespace(
            terrain_origins=origins,
            terrain_levels=_Array(),
            terrain_types=_ScalarArray(),
            env_origins=_Array(),
            cfg=SimpleNamespace(
                terrain_generator=SimpleNamespace(
                    sub_terrains={
                        "stairs": SimpleNamespace(proportion=0.5),
                        "flat": SimpleNamespace(proportion=0.5),
                    }
                )
            ),
        )
        env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
        first = self.mjlab._pin_qualitative_tile(env, 2, 3)
        second = self.mjlab._pin_qualitative_tile(env, 2, 3)
        self.assertEqual(first, second)
        self.assertEqual(terrain.terrain_levels.value, 2)
        self.assertEqual(terrain.terrain_types.value, 3)
        self.assertEqual(terrain.env_origins.value, ("origin", 2, 3))
        with self.assertRaises(ValueError):
            self.mjlab._pin_qualitative_tile(env, 3, 0)

    def test_sidecar_records_termination_and_unique_profile_media(self):
        clean_name = self.video.qualitative_clip_filename(
            "Unitree-G1-Stairs",
            "clean-qualitative",
            0,
            1,
            7,
            "abcdef1234567890deadbeef",
        )
        stress_name = self.video.qualitative_clip_filename(
            "Unitree-G1-Stairs", "stress-qualitative", 0, 1, 7
        )
        self.assertNotEqual(clean_name, stress_name)
        self.assertNotIn("evaluation/clip", clean_name)
        self.assertIn("ckptabcdef1234567890", clean_name)
        spec = self.config.qualitative_profile_spec(
            "clean-qualitative", "Unitree-G1-Stairs", (0.5, 0.0, 0.0)
        )
        sidecar = self.video.build_qualitative_sidecar(
            spec,
            {"row": 0, "column": 1, "subterrain": "stairs"},
            row=0,
            column=1,
            environment_seed=11,
            policy_seed=7,
            episode_length=4,
            termination=self.video.qualitative_termination_record(True, False),
            output=Path("media/qualitative_clean_level") / clean_name,
            media_key="media/qualitative_clean_level",
            checkpoint_identity="abcdef1234567890deadbeef",
        )
        self.assertEqual(sidecar["termination"]["kind"], "terminated")
        self.assertEqual(sidecar["episode_length"], 4)
        self.assertEqual(sidecar["evidence_role"], "qualitative_only")
        self.assertEqual(sidecar["media_key"], "media/qualitative_clean_level")
        self.assertEqual(sidecar["checkpoint_sha256"], "abcdef1234567890deadbeef")

    def test_default_evaluate_path_has_no_qualitative_profile_override(self):
        source = (ROOT / "src/scaldp/training_eval/training.py").read_text(
            encoding="utf-8"
        )
        evaluate_source = source[: source.index("def action_matching_")] + (
            ROOT / "src/scaldp/training_eval/monitor.py"
        ).read_text(encoding="utf-8")
        # Matched against the `build_kwargs` dict the evaluation path now assembles.
        # These were keyword arguments until the dict refactor; the behaviour is the
        # same and the intent of the assertion is unchanged -- the default path fixes
        # the terrain spread and captures the twist snapshot.
        self.assertIn('"capture_twist_snapshot": twist_metrics', evaluate_source)
        self.assertIn("capture_twist_snapshot=True", evaluate_source)
        self.assertIn('"curriculum": False if fix_terrain else None', evaluate_source)
        self.assertNotIn("qualitative_profile", evaluate_source)

    def test_invalid_commands_are_rejected(self):
        with self.assertRaises(ValueError):
            self.config.qualitative_profile_spec(
                "clean-qualitative", "Unitree-G1-Stairs", (math.inf, 0.0, 0.0)
            )
        with self.assertRaises(ValueError):
            self.config.qualitative_profile_spec(
                "clean-qualitative", "Unitree-G1-Stairs-Clean", (0.5, 0.0, 0.0)
            )

    def test_public_profiles_exclude_internal_task_default_and_post_step_done(self):
        self.assertEqual(
            self.config.PUBLIC_QUALITATIVE_PROFILES,
            ("clean-qualitative", "stress-qualitative"),
        )
        self.assertTrue(self.video.should_render_qualitative_frame(False, False))
        self.assertFalse(self.video.should_render_qualitative_frame(True, False))
        self.assertFalse(self.video.should_render_qualitative_frame(False, True))

    def test_selected_levels_are_one_table_at_one_wandb_step(self):
        from scaldp.runs.telemetry import RunLogger

        class Table:
            def __init__(self, columns):
                self.columns = columns
                self.rows = []

            def add_data(self, *values):
                self.rows.append(values)

        wandb = types.SimpleNamespace(
            Table=Table,
            Video=lambda path, format: (path, format),
        )

        class Run:
            def __init__(self):
                self.calls = []

            def log(self, payload, step=None):
                self.calls.append((payload, step))

        logger = RunLogger.__new__(RunLogger)
        logger.run = Run()
        setattr(logger, "_wandb", wandb)
        with patch.dict(sys.modules, {"yaml": types.ModuleType("yaml")}):
            logger.log_qualitative_videos(
                [
                    {
                        "profile": "clean-qualitative",
                        "media_key": "media/qualitative_clean_level",
                        "path": "low.mp4",
                        "sidecar": "low.json",
                        "metadata": {"row": 0, "column": 0},
                        "status": "ok",
                        "checkpoint_identity": "a" * 64,
                        "row": 0,
                        "column": 0,
                        "error": None,
                    },
                    {
                        "profile": "clean-qualitative",
                        "media_key": "media/qualitative_clean_level",
                        "path": "high.mp4",
                        "sidecar": "high.json",
                        "metadata": {"row": 9, "column": 0},
                        "status": "ok",
                        "checkpoint_identity": "a" * 64,
                        "row": 9,
                        "column": 0,
                        "error": None,
                    },
                ],
                profile="clean-qualitative",
                step=100,
            )
        self.assertEqual(len(logger.run.calls), 1)
        payload, step = logger.run.calls[0]
        self.assertIsNone(step)
        self.assertEqual(len(payload["media/qualitative_clean_level"].rows), 2)
        self.assertEqual(
            payload["media/qualitative_clean_level"].rows[0][2][0], "low.mp4"
        )

    def test_checkpoint_specific_manifests_retain_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_identity = "a" * 64
            second_identity = "b" * 64
            fake_yaml = types.ModuleType("yaml")
            fake_yaml.safe_load = lambda stream: {}
            with patch.dict(sys.modules, {"yaml": fake_yaml}):
                first = self.video.write_qualitative_media_manifest(
                    root,
                    "clean-qualitative",
                    [
                        {
                            "path": "first.mp4",
                            "checkpoint_identity": first_identity,
                            "status": "error",
                        }
                    ],
                    first_identity,
                )
                second = self.video.write_qualitative_media_manifest(
                    root,
                    "clean-qualitative",
                    [
                        {
                            "path": "second.mp4",
                            "checkpoint_identity": second_identity,
                            "status": "error",
                        }
                    ],
                    second_identity,
                )
            self.assertNotEqual(first, second)
            self.assertIn("ckpt" + first_identity[:16], first.name)
            self.assertIn("ckpt" + second_identity[:16], second.name)
            self.assertEqual(
                json.loads(first.read_text())["checkpoint_identity"], first_identity
            )
            self.assertEqual(
                json.loads(second.read_text())["checkpoint_identity"], second_identity
            )


if __name__ == "__main__":
    unittest.main()
