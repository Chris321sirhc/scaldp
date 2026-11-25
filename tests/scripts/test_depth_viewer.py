import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import view
from scripts.viewers.depth import load_policy

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
CHECKPOINT = Path(
    "/workspace/artifacts/go2_depth_ppo/go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt"
)
DIGEST = "cc6ec8a777603785596b1c055283385bf781e3e663306c15aa863821d99b3cd2"


class DepthViewerTests(unittest.TestCase):
    def test_parser_and_dispatch(self):
        self.assertEqual(
            view.build_parser().parse_args(["--family", "depth"]).family, "depth"
        )
        with patch("scripts.view.depth.main") as main:
            view.main(["--family", "depth", "--task", TASK, "--ckpt", "unused.pt"])
            main.assert_called_once()

    @unittest.skipUnless(
        CHECKPOINT.is_file(),
        "real Go2 stairs PPO checkpoint absent from approved image",
    )
    def test_native_ppo_matches_depth_teacher(self):
        from scaldp.supervision.depth_teacher import load_depth_ppo_teacher

        policy, loader, digest = load_policy(CHECKPOINT, TASK, "ode", "cpu")
        teacher = load_depth_ppo_teacher(CHECKPOINT, DIGEST, task_id=TASK)
        groups = {"actor": torch.randn(3, 47), "camera": torch.rand(3, 1, 58, 87) - 0.5}
        packed = torch.cat((groups["actor"], groups["camera"].flatten(1)), 1)
        self.assertEqual((loader, digest), ("go2_depth_ppo", DIGEST))
        action = policy(groups)
        self.assertEqual(action.shape, (3, 12))
        self.assertTrue(torch.equal(action, teacher(packed)))

    def test_trudi_ode_and_fail_closed_layouts(self):
        from scaldp.trainers.base import create_base_trainer
        from scaldp.config import load_config

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
        )
        config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=8, critic_width=8, auxiliary_feature_dim=4, critic_atoms=5
        )
        config["guided_distillation"]["smoothing_std"] = 0.1
        payload = create_base_trainer(config, 1, "cpu").checkpoint_payload()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "student.pt"
            torch.save(payload, path)
            policy, loader, _ = load_policy(path, TASK, "ode", "cpu")
            groups = {"actor": torch.zeros(2, 47), "camera": torch.zeros(2, 1, 58, 87)}
            action = policy(groups)
            self.assertEqual(loader, "go2_depth_trudi")
            self.assertEqual(action.shape, (2, 12))
            self.assertTrue(torch.isfinite(action).all())
            with self.assertRaisesRegex(ValueError, "task"):
                load_policy(path, "Unitree-Go2-Rough-G1Cmd-Depth", "ode", "cpu")
            torch.save({"unknown": True}, path)
            with self.assertRaisesRegex(ValueError, "layout"):
                load_policy(path, TASK, "ode", "cpu")
