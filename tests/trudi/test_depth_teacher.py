import unittest
from pathlib import Path

import torch
from torch import nn

from scaldp.supervision.depth_teacher import DepthPpoTeacher, load_depth_ppo_teacher
from scaldp.training_eval.depth_adapters import _groups

TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
CHECKPOINT = Path(
    "/workspace/artifacts/go2_depth_ppo/go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt"
)
DIGEST = "cc6ec8a777603785596b1c055283385bf781e3e663306c15aa863821d99b3cd2"


class CaptureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs_normalizer = nn.Module()
        self.obs_normalizer.eps = 0.01
        self.actor, self.camera = None, None

    def forward(self, obs):
        self.actor, self.camera = obs["actor"], obs["camera"]
        return self.actor.new_zeros((len(self.actor), 12))


class DepthTeacherTests(unittest.TestCase):
    def test_split_shape_and_refusal(self):
        model = CaptureModel()
        teacher = DepthPpoTeacher(model, "digest")
        actor, camera = torch.randn(3, 47), torch.rand(3, 1, 58, 87) - 0.5
        packed = torch.cat((actor, camera.flatten(1)), dim=1)
        output = teacher(packed)
        self.assertEqual(tuple(output.shape), (3, 12))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.equal(model.actor, actor))
        self.assertTrue(torch.equal(model.camera, camera))
        for bad in (torch.zeros(3, 5092), torch.zeros(5093)):
            with self.assertRaisesRegex(ValueError, "packed observations"):
                teacher(bad)

    @unittest.skipUnless(
        CHECKPOINT.is_file(),
        "real Go2 stairs PPO checkpoint is absent from the approved image",
    )
    def test_real_checkpoint_identity_and_live_normalization(self):
        from scaldp.training_eval.policy_adapters import sha256

        teacher = load_depth_ppo_teacher(CHECKPOINT, DIGEST, task_id=TASK)
        self.assertEqual(teacher.digest, DIGEST)
        self.assertEqual(
            teacher.normalization,
            {
                "kind": "rsl_rl.EmpiricalNormalization",
                "eps": 0.01,
                "formula": "(x-mean)/(std+eps)",
                "groups": ["actor"],
                "camera": "identity",
                "updates_enabled": False,
            },
        )
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_depth_ppo_teacher(CHECKPOINT, "0" * 64, task_id=TASK)
        with self.assertRaisesRegex(ValueError, "stamp mismatch"):
            load_depth_ppo_teacher(
                CHECKPOINT, sha256(CHECKPOINT), task_id="Unitree-Go2-Rough-G1Cmd-Depth"
            )
        from scaldp.supervision.ppo import FrozenPpoTeacher

        self.assertFalse(
            any(isinstance(module, FrozenPpoTeacher) for module in teacher.modules())
        )

    @unittest.skipUnless(
        CHECKPOINT.is_file(),
        "real Go2 stairs PPO checkpoint is absent from the approved image",
    )
    def test_real_queries_preserve_normalizer_and_match_evaluator(self):
        from scaldp.eval.adapters.depth import ppo_model

        teacher = load_depth_ppo_teacher(CHECKPOINT, DIGEST, task_id=TASK)
        payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        reference, _ = ppo_model(payload, TASK, "cpu")
        buffers = {
            key: value.clone()
            for key, value in teacher.model.obs_normalizer.named_buffers()
        }
        torch.manual_seed(73)
        groups = {"actor": torch.randn(4, 47), "camera": torch.rand(4, 1, 58, 87) - 0.5}
        packed = torch.cat((groups["actor"], groups["camera"].flatten(1)), dim=1)
        first = teacher(packed)
        self.assertEqual(tuple(first.shape), (4, 12))
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.equal(first, reference(_groups(groups))))
        for rows in (2, 5):
            teacher(
                torch.cat(
                    (torch.randn(rows, 47) * 3, torch.rand(rows, 5046) - 0.5), dim=1
                )
            )
        self.assertTrue(torch.equal(first, teacher(packed)))
        for key, value in teacher.model.obs_normalizer.named_buffers():
            self.assertTrue(torch.equal(buffers[key], value), key)

    @unittest.skipUnless(
        CHECKPOINT.is_file(),
        "real Go2 stairs PPO checkpoint is absent from the approved image",
    )
    def test_teacher_gate_uses_depth_bridge_for_both_kd_arms(self):
        from scaldp.config import load_config
        from scaldp.supervision.guided_kd import (
            TeacherGate,
            TeacherGateError,
            resolve_guided_config,
        )
        from scaldp.supervision.config import parse_guided_settings

        root = Path(__file__).resolve().parents[2]
        standalone = load_depth_ppo_teacher(
            CHECKPOINT, DIGEST, task_id=TASK, device="cpu"
        )
        torch.manual_seed(73)
        packed = torch.cat(
            (torch.randn(4, 47), (torch.rand(4, 1, 58, 87) - 0.5).flatten(1)), dim=1
        )
        expected = standalone(packed)
        for lambda_ in (0.01, 0.0):
            config = load_config(
                root / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
            )
            config["guided_distillation"]["lambda"] = lambda_
            resolve_guided_config(config, CHECKPOINT, root)
            settings = parse_guided_settings(config)
            gate = TeacherGate(
                settings,
                task_id=TASK,
                terrain_family="stairs",
                teacher_observation_dim=5093,
                device="cpu",
            )
            self.assertIsInstance(gate.teacher, DepthPpoTeacher)
            self.assertEqual(gate.teacher_normalization, standalone.normalization)
            self.assertTrue(torch.equal(gate.query(packed), expected))
            self.assertEqual(settings.active, lambda_ > 0.0)
            if lambda_ > 0.0:
                with self.assertRaisesRegex(TeacherGateError, "5093-d contract"):
                    gate.query(torch.zeros(4, 47))
                nonfinite = packed.clone()
                nonfinite[2, 0] = float("nan")
                with self.assertRaisesRegex(TeacherGateError, "non-finite observation"):
                    gate.query(nonfinite)
