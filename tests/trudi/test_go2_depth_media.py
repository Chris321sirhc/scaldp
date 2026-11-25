"""Depth media preserves the packed actor input and refuses flat-only tools."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.eval_trudi_mjlab import validate_depth_eval_schema
from scripts.probes.critic_teacher_probe import _reject_depth_probe_config
from scripts.viewers.trudi import reject_depth_viewer
from scaldp.observations.depth_transport import CAMERA_SHAPE, TRANSPORT_DIM
from scaldp.media.training import build_training_env
from scaldp.media.video import record_deployment_clip


TASK = "Unitree-Go2-Rough-G1Cmd-Depth"


class DepthMediaInputTests(unittest.TestCase):
    def test_diagnostic_clip_forwards_config_and_packed_camera_unchanged(self):
        packed = torch.arange(TRANSPORT_DIM, dtype=torch.float32).view(1, -1)
        critic = torch.zeros(1, 261)
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        raw_env = SimpleNamespace(
            step_dt=0.02, render=lambda: frame, close=lambda: None
        )
        raw_env.reset = lambda: (packed, critic)
        raw_env.step = lambda _action: (
            packed,
            critic,
            torch.zeros(1),
            torch.zeros(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            {},
        )
        adapter = SimpleNamespace(
            env=raw_env, reset=raw_env.reset, step=raw_env.step, close=raw_env.close
        )
        seen = []

        class Actor:
            def sample(self, observation, **_kwargs):
                self.observation = observation
                return torch.zeros(1, 12)

        class Writer:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def append_data(self, _frame):
                pass

        config = {
            "task_id": TASK,
            "contract": {"camera_shape": list(CAMERA_SHAPE)},
            "diffusion": {"deployment_seed": 0, "deployment_sampler": "ode"},
            "evaluation": {"terrain_seed": 0},
        }
        trainer = SimpleNamespace(
            actor=Actor(), actor_normalizer=lambda value: (seen.append(value), value)[1]
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scaldp.envs.mjlab.build_mjlab_env", return_value=adapter) as builder,
            patch("imageio.v2.get_writer", return_value=Writer()),
            patch("scaldp.media.video._patch_large_renderer"),
        ):
            record_deployment_clip(
                trainer,
                config,
                "cpu",
                Path(directory) / "clip.mp4",
                seconds=0.04,
                fps=50,
            )
        self.assertIs(builder.call_args.kwargs["trudi_config"], config)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(torch.equal(value, packed) for value in seen))
        self.assertTrue(torch.equal(trainer.actor.observation, packed))

    def test_stairs_depth_training_current_clip_records_frames_and_sidecar(self):
        # H-E68 smoke 7554284 died on the old refusal, after training, because
        # assert_video_artifact (trudi/runs/runner.py:261) found no clip. The stand-in
        # env hands back the adapter's packed schema-2 row; the GPU render stays
        # the resubmitted smoke's proof.
        import json

        from scaldp.training_eval.monitor import select_training_current_terrain

        packed = torch.rand(1, TRANSPORT_DIM) - 0.5
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        steps = [(True, False), (False, False), (False, False)]
        env = SimpleNamespace(
            step_dt=0.02,
            render=lambda: frame,
            close=lambda: None,
            device=torch.device("cpu"),
            num_envs=1,
        )
        env.env = env
        env.reset = lambda: (packed, torch.zeros(1, 1222))
        env.step = lambda _action: (
            packed,
            torch.zeros(1, 1222),
            torch.zeros(1),
            torch.tensor([steps[0][0]]),
            torch.tensor([steps.pop(0)[1]]),
            {},
        )
        seen, frames = [], []

        class Actor:
            def sample(self, observation, *, sampler, generator):
                return torch.zeros(1, 12)

        class Writer:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def append_data(self, value):
                frames.append(value)

        snapshot = {
            "occupancy": [[0] * 20 for _ in range(10)],
            "source": {"num_envs": 1},
        }
        snapshot["occupancy"][3][7] = 1
        selected = select_training_current_terrain(snapshot)
        trainer = SimpleNamespace(
            actor=Actor(), actor_normalizer=lambda value: (seen.append(value), value)[1]
        )
        config = {
            "task_id": "Unitree-Go2-Stairs-G1Cmd-Depth",
            "diffusion": {"deployment_sampler": "ode"},
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scaldp.envs.mjlab.build_mjlab_env", return_value=env) as builder,
            patch("imageio.v2.get_writer", return_value=Writer()),
            patch("scaldp.media.video._patch_large_renderer"),
            patch(
                "scaldp.media.video._burn_deployment_label",
                side_effect=lambda value, label: value,
            ),
        ):
            output = Path(directory) / "clip.mp4"
            record_deployment_clip(
                trainer,
                config,
                "cpu",
                output,
                seconds=0.06,
                fps=50,
                training_transition=2097152,
                source_snapshot=snapshot,
                selected_terrain=selected,
            )
            metadata = json.loads(output.with_suffix(".metadata.json").read_text())
        build = builder.call_args.kwargs
        self.assertTrue(build["monitor_current"])
        self.assertEqual((build["terrain_rows"], build["terrain_columns"]), ([3], [7]))
        self.assertGreater(len(frames), 0)
        self.assertTrue(seen and all(torch.equal(value, packed) for value in seen))
        self.assertEqual(
            (metadata["condition"], metadata["episode_count"]), ("training-current", 2)
        )
        self.assertEqual(metadata["task_id"], "Unitree-Go2-Stairs-G1Cmd-Depth")

    def test_mixed_training_current_clip_pins_live_tile_before_reset(self):
        import json
        from scaldp.training_eval.monitor import select_training_current_terrain

        packed = torch.rand(1, TRANSPORT_DIM) - 0.5
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        order, observations, frames = [], [], []
        raw = SimpleNamespace(step_dt=0.02, render=lambda: frame)
        env = SimpleNamespace(env=raw, close=lambda: order.append("close"))
        env.reset = lambda: (order.append("reset") or packed, torch.zeros(1, 1222))
        env.step = lambda action: (
            packed, torch.zeros(1, 1222), torch.zeros(1),
            torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool), {},
        )

        class Actor:
            def sample(self, observation, *, sampler, generator):
                observations.append(observation)
                return torch.zeros(1, 12)

        class Writer:
            def __enter__(self):
                return self
            def __exit__(self, *_args):
                return False
            def append_data(self, value):
                frames.append(value)

        config = {
            "task_id": TASK,
            "terrain": {"families": ["stairs", "slopes", "rough", "waves"],
                        "seed": 17, "family_allocation": "uniform"},
            "diffusion": {"deployment_seed": 123},
        }
        snapshot = {"occupancy": [[0] * 20 for _ in range(10)],
                    "source": {"num_envs": 2048}}
        snapshot["occupancy"][3][7] = 2048
        selected = select_training_current_terrain(snapshot)
        trainer = SimpleNamespace(actor=Actor(), actor_normalizer=lambda x: x)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scaldp.envs.builders.build_mixed_run_env", return_value=env) as build,
            patch("scaldp.media.video._pin_terrain_tiles",
                  side_effect=lambda *_args: order.append("pin")) as pin,
            patch("imageio.v2.get_writer", return_value=Writer()),
            patch("scaldp.media.video._patch_large_renderer"),
            patch("scaldp.media.video._burn_deployment_label", side_effect=lambda f, _: f),
        ):
            output = Path(directory) / "clip.mp4"
            record_deployment_clip(
                trainer, config, "cpu", output, seconds=0.04, fps=50,
                training_transition=1572864, source_snapshot=snapshot,
                selected_terrain=selected,
            )
            metadata = json.loads(output.with_suffix(".metadata.json").read_text())
        self.assertEqual(order, ["pin", "reset", "close"])
        pin.assert_called_once_with(raw, [3], [7])
        self.assertEqual(build.call_args.args, (config, 1, "cpu", 123))
        self.assertFalse(build.call_args.kwargs["terrain_levels_curriculum"])
        self.assertTrue(build.call_args.kwargs["capture_twist_snapshot"])
        self.assertEqual(build.call_args.kwargs["viewer_size"], (960, 540))
        self.assertEqual(len(frames), 2)
        self.assertTrue(all(torch.equal(value, packed) for value in observations))
        self.assertEqual(metadata["task_id"], TASK)
        self.assertEqual(metadata["condition"], "training-current")
        self.assertEqual(metadata["transition"], 1572864)

    def test_recorder_wrap_keeps_adapter_observation_and_teacher_apis(self):
        packed = torch.ones(1, TRANSPORT_DIM)
        teacher = torch.ones(1, 234)

        class RawEnv:
            reset = lambda self: "reset-result"
            step = lambda self, _action: "step-result"

        class Adapter:
            num_envs = 1

            def __init__(self):
                self.env, self.cached = RawEnv(), teacher

            def reset(self):
                return self.env.reset(), packed

            def step(self, action):
                return self.env.step(action), packed

            def teacher_observations(self):
                return self.cached

        class Recorder:
            def __init__(self, env, **_kwargs):
                self.env = env

            def reset(self):
                return self.env.reset()

            def step(self, action):
                return self.env.step(action)

        adapter = Adapter()
        returned = build_training_env(
            lambda **_kwargs: adapter,
            task_id=TASK,
            training_video=True,
            run_dir=Path("/tmp"),
            interval=10,
            length=2,
            recorder_cls=Recorder,
        )
        self.assertIs(returned, adapter)
        self.assertEqual(adapter.reset()[0], "reset-result")
        self.assertEqual(adapter.step(None)[0], "step-result")
        self.assertIs(adapter.teacher_observations(), teacher)


class DepthToolGuardTests(unittest.TestCase):
    def test_flat_viewer_and_action_matching_probe_reject_depth(self):
        config = {"task_id": TASK}
        with self.assertRaisesRegex(SystemExit, "flat RSL viewer"):
            reject_depth_viewer(config)
        with self.assertRaisesRegex(ValueError, "probe does not support depth"):
            _reject_depth_probe_config(config)

    def test_eval_rejects_state_depth_transfer_and_camera_schema_override(self):
        config = {"task_id": TASK, "contract": {"camera_shape": list(CAMERA_SHAPE)}}
        with self.assertRaisesRegex(SystemExit, "state/depth"):
            validate_depth_eval_schema(config, "Unitree-Go2-Rough-G1Cmd")
        config["contract"]["camera_shape"] = [1, 58, 86]
        with self.assertRaisesRegex(SystemExit, "camera schema"):
            validate_depth_eval_schema(config, TASK)


if __name__ == "__main__":
    unittest.main()
