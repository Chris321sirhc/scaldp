"""Deployment clips share evaluation's depth-history predictor and reset rules."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scaldp.media.video import record_deployment_clip
from scaldp.runs.launch_base import load_profile_config
from scaldp.trainers.base import create_base_trainer
from tests.trudi.test_go2_depth_checkpoint import depth_config

ROOT = Path(__file__).resolve().parents[2]


class DepthClipTests(unittest.TestCase):
    def test_single_and_window_campaigns_record_through_real_actors(self):
        cases = [
            ("candidate_a_go2_depth_stairs_php_kd001.yaml", None),
            ("candidate_a_go2_depth_stairs_php_window_kd001.yaml", None),
            ("candidate_a_go2_depth_stairs_privileged_php_window_kd001.yaml", None),
            ("candidate_a_go2_depth_stairs_php_window_kd001.yaml", 1),
        ]
        for filename, stride in cases:
            with self.subTest(filename=filename, stride=stride):
                campaign = load_profile_config(
                    ROOT / "configs/trudi" / filename, "canonical_reverse_base"
                )
                config = depth_config(0.0)
                config["network"]["depth_encoder"] = "php_small_v1"
                if "observations" in campaign:
                    config["observations"] = copy.deepcopy(campaign["observations"])
                    if stride is not None:
                        for name in ("proprio", "depth"):
                            config["observations"]["streams"][name]["history"][
                                "stride"
                            ] = stride
                trainer = create_base_trainer(config, 1, "cpu")

                class Env:
                    device = "cpu"
                    closed = False
                    step_dt = 0.02

                    def __init__(self):
                        self.env, self.index = self, 0

                    def row(self):
                        return torch.cat(
                            (
                                torch.full((1, 47), float(self.index)),
                                torch.full((1, 5046), self.index * 0.01),
                            ),
                            dim=1,
                        )

                    def reset(self):
                        return self.row(), torch.zeros(1, 1222)

                    def step(self, action):
                        self.index += 1
                        return (
                            self.row(),
                            torch.zeros(1, 1222),
                            torch.zeros(1),
                            torch.tensor([self.index == 2]),
                            torch.tensor([False]),
                            {},
                        )

                    def render(self):
                        return np.zeros((16, 16, 3), dtype=np.uint8)

                    def close(self):
                        self.closed = True

                class Writer:
                    def __init__(self):
                        self.frames = []

                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        pass

                    def append_data(self, frame):
                        self.frames.append(frame)

                env, writer = Env(), Writer()
                with (
                    TemporaryDirectory() as directory,
                    patch("scaldp.media.video._patch_large_renderer"),
                    patch(
                        "scaldp.envs.mjlab.build_mjlab_env", return_value=env
                    ) as build,
                    patch("imageio.v2.get_writer", return_value=writer),
                    patch.object(
                        trainer.actor, "sample", wraps=trainer.actor.sample
                    ) as sample,
                ):
                    result = record_deployment_clip(
                        trainer,
                        config,
                        "cpu",
                        Path(directory) / "clip.mp4",
                        seconds=0.06,
                        fps=50,
                    )
                    self.assertEqual(result.name, "clip.mp4")
                    self.assertEqual(len(writer.frames), 3)
                    self.assertEqual(sample.call_count, 3)
                    self.assertIs(build.call_args.kwargs["trudi_config"], config)
                    self.assertTrue(env.closed)
                    if trainer.window_layout is not None:
                        # Reset at step 2 must repeat that new episode's first frame.
                        from scaldp.inference.window import WindowEvalPredictor

                        predictor = WindowEvalPredictor(
                            trainer.actor,
                            trainer.actor_normalizer,
                            trainer.window_layout,
                        )
                        with patch.object(
                            trainer.actor, "sample", return_value=torch.zeros(1, 12)
                        ) as fresh:
                            predictor(
                                {
                                    "actor": torch.full((1, 47), 2.0),
                                    "camera": torch.full((1, 1, 58, 87), 0.02),
                                }
                            )
                        self.assertTrue(
                            torch.equal(
                                sample.call_args_list[2].args[0],
                                fresh.call_args.args[0],
                            )
                        )
