"""CPU-only contracts for Base TruDi video scheduling and launch overrides."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scaldp.runs.launch_base import (
    apply_video_override,
    nonnegative_int,
    resolve_video_override,
)
from scaldp.media.schedule import assert_video_artifact, assert_video_schedule
from scaldp.training_eval.monitor import (
    select_training_current_terrain,
    snapshot_monitor_current_occupancy,
)
from scaldp.media.video import (
    TRAINING_CURRENT_SIDECAR_SCHEMA_V2,
    _burn_deployment_label,
    build_training_current_sidecar,
    record_deployment_clip,
    resolved_difficulty_band,
    resolved_disturbance_manifest,
    training_current_clip_label,
)


class VideoOverrideTests(unittest.TestCase):
    def test_unset_keeps_the_config_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(resolve_video_override(None))
        config = {"training": {"video_every_n_evaluations": 2}}
        self.assertEqual(apply_video_override(config, None), 2)
        self.assertEqual(config["training"]["video_every_n_evaluations"], 2)

    def test_zero_and_positive_values_forward(self) -> None:
        for value in (0, 3):
            with self.subTest(value=value), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(resolve_video_override(value), value)
                config = {"training": {"video_every_n_evaluations": 2}}
                self.assertEqual(apply_video_override(config, value), value)

    def test_invalid_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "nope"):
            with self.subTest(value=value):
                with self.assertRaises(Exception):
                    nonnegative_int(value)


class EvaluationIntervalOverrideTests(unittest.TestCase):
    def test_cli_interval_and_absent_flag(self):
        from scaldp.runs.launch_base import parser, apply_evaluation_interval_override

        for flags, expected in (
            ([], 13107200),
            (["--evaluation-interval-transitions", "524288"], 524288),
        ):
            with self.subTest(flags=flags):
                args = parser().parse_args(["task", "--config", "unused.yaml", *flags])
                config = {"training": {"evaluation_interval_transitions": 13107200}}
                apply_evaluation_interval_override(
                    config, args.evaluation_interval_transitions
                )
                self.assertEqual(
                    config["training"]["evaluation_interval_transitions"], expected
                )

    def test_cli_refuses_nonpositive_interval(self):
        from scaldp.runs.launch_base import parser

        for value in ("0", "-1"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                parser().parse_args(
                    [
                        "task",
                        "--config",
                        "unused.yaml",
                        "--evaluation-interval-transitions",
                        value,
                    ]
                )


class VideoScheduleTests(unittest.TestCase):
    def test_positive_cadence_that_cannot_fire_names_all_schedule_fields(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            r"evaluation iteration count=1.*video interval=2.*video burn-in=0 evaluation iterations",
        ):
            assert_video_schedule(
                total_transitions=100,
                rollout_steps=10,
                num_envs=1,
                evaluation_interval_transitions=100,
                video_every_n_evaluations=2,
            )

    def test_zero_is_not_guarded(self) -> None:
        self.assertEqual(
            assert_video_schedule(
                total_transitions=100,
                rollout_steps=10,
                num_envs=1,
                evaluation_interval_transitions=100,
                video_every_n_evaluations=0,
            ),
            (1,),
        )

    def test_post_run_assertion_accepts_resumed_clip(self) -> None:
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "videos").mkdir()
            clip = run_dir / "videos" / "clip_100.mp4"
            clip.touch()
            snapshot = {
                "occupancy": [[0] * 20 for _ in range(10)],
                "source": {"num_envs": 1},
            }
            snapshot["occupancy"][3][7] = 1
            selected = select_training_current_terrain(snapshot)
            metadata = build_training_current_sidecar(
                task_id="Unitree-G1-Stairs",
                transition=100,
                selected=selected,
                snapshot=snapshot,
                output=clip,
            )
            clip.with_suffix(".metadata.json").write_text(json.dumps(metadata))
            assert_video_artifact(run_dir, 2)

    def test_post_run_assertion_rejects_missing_clip(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "video artifact missing"):
                assert_video_artifact(Path(directory), 2)


class TrainingCurrentContractTests(unittest.TestCase):
    def test_explicit_mixed_depth_deployment_clip_uses_the_run_builder(self) -> None:
        class StopAfterBuild(RuntimeError):
            pass

        config = {
            "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
            "terrain": {"families": ["stairs", "slopes", "rough", "waves"]},
            "diffusion": {"deployment_seed": 123},
        }
        with (
            patch("scaldp.media.video._patch_large_renderer"),
            patch(
                "scaldp.runs.environments.build_mixed_run_env",
                side_effect=StopAfterBuild,
            ) as build,
        ):
            with self.assertRaises(StopAfterBuild):
                record_deployment_clip(
                    SimpleNamespace(), config, "cpu", Path("unused.mp4")
                )
        args, kwargs = build.call_args
        self.assertEqual(args, (config, 1, "cpu", 123))
        self.assertFalse(kwargs["terrain_levels_curriculum"])
        self.assertEqual(kwargs["render_mode"], "rgb_array")
        self.assertEqual(kwargs["viewer_size"], (960, 540))

    def test_waves_label_renders_the_w_glyph(self) -> None:
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        rendered = _burn_deployment_label(
            frame, training_current_clip_label("Unitree-G1-Waves", 0, 0, 1)
        )
        self.assertTrue(
            np.array_equal(rendered[22, 22], np.array([245, 241, 225], dtype=np.uint8))
        )

    def test_label_states_clip_terrain_contract_and_transition(self) -> None:
        self.assertEqual(
            training_current_clip_label("Unitree-G1-Stairs", 3, 7, 10_485_760),
            (
                "Stairs | training-current clip",
                "selected row 3 | terrain column 7",
                "recording curriculum frozen",
                "training transition 10,485,760",
            ),
        )

    def test_extended_label_identifies_episode_and_status(self) -> None:
        label = training_current_clip_label(
            "Unitree-G1-Stairs", 3, 7, 10_485_760, episode=2, status="FALL"
        )
        self.assertIn("training transition 10,485,760", label)
        self.assertIn("selected row 3 | terrain column 7", label)
        self.assertIn("episode 2", label)
        self.assertIn("status FALL", label)

    def test_modal_selection_is_deterministic_and_occupied(self) -> None:
        occupancy = [[0] * 20 for _ in range(10)]
        occupancy[2][4] = occupancy[2][6] = 3
        occupancy[1][8] = 6
        selected = select_training_current_terrain({"occupancy": occupancy})
        self.assertEqual((selected["row"], selected["column"]), (1, 8))
        occupancy[1][8] = 0
        selected = select_training_current_terrain({"occupancy": occupancy})
        self.assertEqual((selected["row"], selected["column"]), (2, 4))
        self.assertGreater(selected["live_count"], 0)

    def test_old_wrong_metadata_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "videos").mkdir()
            clip = run_dir / "videos" / "clip_1.mp4"
            clip.touch()
            clip.with_suffix(".metadata.json").write_text(
                '{"schema_version":"trudi-deployment-clip/v1", "fixed_difficulty":0.8}'
            )
            with self.assertRaisesRegex(RuntimeError, "contract invalid"):
                assert_video_artifact(run_dir, 1)

    def test_live_row_snapshot_does_not_mutate_training_labels(self) -> None:
        levels = torch.tensor([0, 1, 0])
        columns = torch.tensor([2, 3, 2])
        env = SimpleNamespace(
            scene=SimpleNamespace(
                terrain=SimpleNamespace(terrain_levels=levels, terrain_types=columns)
            )
        )
        snapshot_monitor_current_occupancy(env)
        self.assertTrue(torch.equal(levels, torch.tensor([0, 1, 0])))
        self.assertTrue(torch.equal(columns, torch.tensor([2, 3, 2])))

    def test_sidecar_distinguishes_recreated_condition_from_live_state(self) -> None:
        snapshot = {
            "occupancy": [[0] * 20 for _ in range(10)],
            "source": {"num_envs": 2},
        }
        snapshot["occupancy"][2][4] = 2
        selected = select_training_current_terrain(snapshot)
        metadata = build_training_current_sidecar(
            task_id="Unitree-G1-Stairs",
            transition=100,
            selected=selected,
            snapshot=snapshot,
            output=Path("clip.mp4"),
            episode_count=2,
            termination_events=[{"event": "fall", "status": "FALL"}],
            visible_overlay_fields={"transition": 100, "row": 2, "column": 4},
        )
        self.assertEqual(metadata["terrain_source"], "recreated_training_condition")
        self.assertTrue(metadata["recording_environment_is_separate"])
        self.assertFalse(metadata["terrain_is_literal_live_simulator_state"])
        self.assertIn(
            "not literal live simulator state", metadata["terrain_contract_statement"]
        )
        self.assertEqual(metadata["episode_count"], 2)
        self.assertEqual(metadata["termination_events"][0]["event"], "fall")
        self.assertEqual(metadata["visible_overlay_fields"]["column"], 4)

    def test_sidecar_v2_carries_every_v1_field_plus_the_new_declarations(self) -> None:
        """v2 (2026-09-06 §5) is a strict superset of v1: nothing a v1 reader used
        may disappear, and the new fields declare sampler, disturbances, difficulty
        band, condition, and the wandb run the clip belongs to."""
        snapshot = {
            "occupancy": [[0] * 20 for _ in range(10)],
            "source": {"num_envs": 2},
        }
        snapshot["occupancy"][5][11] = 2
        selected = select_training_current_terrain(snapshot)
        metadata = build_training_current_sidecar(
            task_id="Unitree-G1-Stairs",
            transition=100,
            selected=selected,
            snapshot=snapshot,
            output=Path("clip.mp4"),
            sampler="ode",
            disturbances={
                "push_robot": {
                    "enabled": True,
                    "mode": "interval",
                    "interval_range_s": [5.0, 6.0],
                }
            },
            difficulty_band=[0.5, 0.6],
            wandb_run_id="72e7b9p3",
        )
        self.assertEqual(metadata["schema_version"], TRAINING_CURRENT_SIDECAR_SCHEMA_V2)
        # Every v1 field survives. Spot the identity set a v1 reader checks.
        for key in (
            "task_id",
            "transition",
            "role",
            "selected_terrain",
            "source_occupancy",
            "selection_rule",
            "tie_break",
            "curriculum_updates_disabled",
            "terrain_contract_statement",
            "termination_events",
            "episode_count",
            "overlay_labels",
            "visible_overlay_fields",
        ):
            self.assertIn(key, metadata)
        # The v2 declarations.
        self.assertEqual(metadata["condition"], "training-current")
        self.assertEqual(metadata["sampler"], "ode")
        self.assertEqual(
            metadata["disturbances"]["push_robot"]["interval_range_s"], [5.0, 6.0]
        )
        self.assertEqual(metadata["difficulty_band"], [0.5, 0.6])
        self.assertEqual(metadata["wandb_run_id"], "72e7b9p3")

    def test_sidecar_v2_fields_default_to_null_not_fabricated(self) -> None:
        snapshot = {
            "occupancy": [[0] * 20 for _ in range(10)],
            "source": {"num_envs": 1},
        }
        snapshot["occupancy"][0][0] = 1
        selected = select_training_current_terrain(snapshot)
        metadata = build_training_current_sidecar(
            task_id="Unitree-G1-Stairs",
            transition=1,
            selected=selected,
            snapshot=snapshot,
            output=Path("clip.mp4"),
        )
        self.assertIsNone(metadata["sampler"])
        self.assertIsNone(metadata["disturbances"])
        self.assertIsNone(metadata["difficulty_band"])
        self.assertIsNone(metadata["wandb_run_id"])

    def test_disturbance_manifest_reads_the_resolved_config(self) -> None:
        """push_robot must appear with its ~5 s interval; a popped term is off."""
        events = {
            "reset_base": SimpleNamespace(mode="reset", interval_range_s=None),
            "push_robot": SimpleNamespace(mode="interval", interval_range_s=(5.0, 6.0)),
        }
        env = SimpleNamespace(env=SimpleNamespace(cfg=SimpleNamespace(events=events)))
        manifest = resolved_disturbance_manifest(env)
        self.assertEqual(
            manifest["push_robot"],
            {
                "enabled": True,
                "mode": "interval",
                "interval_range_s": [5.0, 6.0],
            },
        )
        self.assertEqual(manifest["reset_base"]["mode"], "reset")
        self.assertNotIn("interval_range_s", manifest["reset_base"])

    def test_disturbance_manifest_and_band_return_none_without_a_config(self) -> None:
        env = SimpleNamespace(env=SimpleNamespace())  # test double: no cfg
        self.assertIsNone(resolved_disturbance_manifest(env))
        self.assertIsNone(resolved_difficulty_band(env, 0))

    def test_difficulty_band_maps_the_row_into_the_resolved_range(self) -> None:
        env = SimpleNamespace(
            env=SimpleNamespace(
                cfg=SimpleNamespace(
                    scene=SimpleNamespace(
                        terrain=SimpleNamespace(
                            terrain_generator=SimpleNamespace(
                                difficulty_range=(0.0, 1.0)
                            )
                        )
                    )
                )
            )
        )
        for row, low, high in ((0, 0.0, 0.1), (5, 0.5, 0.6), (9, 0.9, 1.0)):
            with self.subTest(row=row):
                band = resolved_difficulty_band(env, row)
                self.assertAlmostEqual(band[0], low)
                self.assertAlmostEqual(band[1], high)

    def test_difficulty_band_honours_a_narrowed_range(self) -> None:
        env = SimpleNamespace(
            env=SimpleNamespace(
                cfg=SimpleNamespace(
                    scene=SimpleNamespace(
                        terrain=SimpleNamespace(
                            terrain_generator=SimpleNamespace(
                                difficulty_range=(0.0, 0.6)
                            )
                        )
                    )
                )
            )
        )
        self.assertEqual(resolved_difficulty_band(env, 2), [0.12, 0.18])

    def test_recording_tracks_fall_timeout_and_reset_across_episodes(self) -> None:
        class Writer:
            def __init__(self) -> None:
                self.frames = []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def append_data(self, frame):
                self.frames.append(frame)

        class FakeEnv:
            device = torch.device("cpu")
            num_envs = 1

            def __init__(self) -> None:
                self.env = self
                self.step_dt = 0.02
                self.steps = [
                    (
                        True,
                        False,
                        {
                            "_trudi_e3_twist_snapshot": {
                                "fell_over": torch.tensor([True])
                            }
                        },
                    ),
                    (False, True, {}),
                    (False, False, {}),
                ]

            def reset(self):
                return torch.zeros(1, 2), None

            def step(self, action):
                terminated, truncated, info = self.steps.pop(0)
                return (
                    torch.zeros(1, 2),
                    torch.zeros(1, 2),
                    torch.zeros(1),
                    torch.tensor([terminated]),
                    torch.tensor([truncated]),
                    info,
                )

            def render(self):
                return torch.zeros(32, 32, 3, dtype=torch.uint8).numpy()

            def close(self):
                pass

        class Actor:
            def sample(self, observation, *, sampler, generator):
                return torch.zeros(1, 1)

        fake_writer = Writer()
        fake_env = FakeEnv()
        trainer = SimpleNamespace(
            actor=Actor(), actor_normalizer=lambda observation: observation
        )
        snapshot = {
            "occupancy": [[0] * 20 for _ in range(10)],
            "source": {"num_envs": 1},
        }
        snapshot["occupancy"][2][4] = 1
        selected = select_training_current_terrain(snapshot)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "clip.mp4"
            with (
                patch("scaldp.media.video._patch_large_renderer"),
                patch("scaldp.envs.mjlab.build_mjlab_env", return_value=fake_env),
                patch("imageio.v2.get_writer", return_value=fake_writer),
                patch(
                    "scaldp.media.video._burn_deployment_label",
                    side_effect=lambda frame, label: frame,
                ) as burn,
            ):
                record_deployment_clip(
                    trainer,
                    {
                        "task_id": "Unitree-G1-Stairs",
                        "diffusion": {"deployment_sampler": "ode"},
                    },
                    "cpu",
                    output,
                    seconds=0.06,
                    fps=50,
                    training_transition=100,
                    source_snapshot=snapshot,
                    selected_terrain=selected,
                )
            labels = [call.args[1] for call in burn.call_args_list]
            self.assertEqual(
                [label[-1] for label in labels],
                [
                    "status FALL AFTER ACTION",
                    "status RESET",
                    "status TIMEOUT AFTER ACTION",
                    "status RESET",
                    "status RUN",
                ],
            )
            self.assertEqual(
                [label[-2] for label in labels],
                ["episode 1", "episode 2", "episode 2", "episode 3", "episode 3"],
            )
            metadata = json.loads(output.with_suffix(".metadata.json").read_text())
            self.assertEqual(metadata["episode_count"], 3)
            self.assertEqual(
                [event["event"] for event in metadata["termination_events"]],
                ["fall", "reset", "timeout", "reset"],
            )
            self.assertEqual(metadata["termination_events"][0]["status"], "FALL")
            self.assertEqual(
                metadata["termination_events"][0]["overlay"][-1],
                "status FALL AFTER ACTION",
            )
            self.assertEqual(len(fake_writer.frames), 5)
            # The recording path writes v2: the resolved sampler is declared, and the
            # run id plus the config-only fields are null when the caller has none.
            self.assertEqual(
                metadata["schema_version"], TRAINING_CURRENT_SIDECAR_SCHEMA_V2
            )
            self.assertEqual(metadata["sampler"], "ode")
            self.assertEqual(metadata["condition"], "training-current")
            self.assertIsNone(metadata["wandb_run_id"])

    def test_standard_runner_forwards_live_pair_without_fixed_difficulty(self) -> None:
        from scaldp.runs.runner import CTrudiMjlabRunner

        levels = torch.tensor([2, 2, 1])
        columns = torch.tensor([5, 5, 4])
        runner = object.__new__(CTrudiMjlabRunner)
        runner.trainer = SimpleNamespace(global_transitions=12)
        runner.config = {"task_id": "Unitree-G1-Stairs"}
        runner.env = SimpleNamespace(
            device="cpu",
            scene=SimpleNamespace(
                terrain=SimpleNamespace(terrain_levels=levels, terrain_types=columns)
            ),
        )
        runner.video_seconds = 1.0
        runner.log_dir = Path("videos")
        runner.logger = SimpleNamespace(
            enabled=True, log_video=lambda *args, **kwargs: None
        )
        received = {}
        with patch(
            "scaldp.media.video.record_deployment_clip",
            lambda *args, **kwargs: received.update(kwargs),
        ):
            runner.record_clip()
        self.assertEqual(
            (
                received["selected_terrain"]["row"],
                received["selected_terrain"]["column"],
            ),
            (2, 5),
        )
        self.assertIsNone(received["difficulty"])
        self.assertIs(received["curriculum"], True)
        self.assertTrue(torch.equal(levels, torch.tensor([2, 2, 1])))


if __name__ == "__main__":
    unittest.main()
