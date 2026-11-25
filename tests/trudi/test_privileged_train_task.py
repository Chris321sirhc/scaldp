"""PF2b: the privileged teacher training task (nested unitree_rl_mjlab route).

Covers: the two registered task ids and their runner cfg, the untouched depth
cfgs, the train.py stamp builder, and the round trip stamp -> checkpoint ->
`load_privileged_ppo_teacher` -> `TeacherGate`. Needs the image (mjlab + rsl_rl).
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
STAIRS_PRIV = "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged"
ROUGH_PRIV = "Unitree-Go2-Rough-G1Cmd-Depth-Privileged"
PRIVILEGED_KD001 = (
    ROOT / "configs/trudi/candidate_a_go2_depth_stairs_privileged_kd001.yaml"
)
# The kd001 teacher block's joint identity (the env's live action term must agree).
JOINT_ORDER = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]
ACTION_SCALE = [0.25] * 12
ACTION_OFFSET = [-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8]


def train_module():
    import mjlab.tasks  # noqa: F401  (registry population)
    import src.tasks  # noqa: F401

    spec = importlib.util.spec_from_file_location(
        "privileged_train", ROOT / "unitree_rl_mjlab/scripts/train.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["privileged_train"] = module
    spec.loader.exec_module(module)
    return module


class FakeActionTerm:
    _target_names = list(JOINT_ORDER)
    scale = 0.25
    offset = list(ACTION_OFFSET)


class FakeEnv:
    action_manager = SimpleNamespace(get_term=lambda name: FakeActionTerm())


class TaskRegistrationTests(unittest.TestCase):
    def test_privileged_ids_registered_with_the_privileged_cfg(self):
        from mjlab.tasks.registry import list_tasks, load_rl_cfg

        tasks = list_tasks()
        self.assertIn(STAIRS_PRIV, tasks)
        self.assertIn(ROUGH_PRIV, tasks)
        for task_id in (STAIRS_PRIV, ROUGH_PRIV):
            with self.subTest(task=task_id):
                cfg = load_rl_cfg(task_id)
                self.assertEqual(
                    cfg.obs_groups, {"actor": ("critic",), "critic": ("critic",)}
                )
                self.assertEqual(cfg.actor.class_name, "MLPModel")
                self.assertEqual(tuple(cfg.actor.hidden_dims), (512, 256, 128))
                self.assertEqual(cfg.actor.activation, "elu")
                self.assertTrue(cfg.actor.obs_normalization)
                self.assertEqual(
                    cfg.actor.distribution_cfg,
                    {
                        "class_name": "GaussianDistribution",
                        "init_std": 1.0,
                        "std_type": "scalar",
                    },
                )
                self.assertEqual(tuple(cfg.critic.hidden_dims), (512, 256, 128))
                algorithm = cfg.algorithm
                self.assertEqual(
                    (algorithm.learning_rate, algorithm.schedule), (1.0e-3, "adaptive")
                )
                self.assertEqual(
                    (
                        algorithm.desired_kl,
                        algorithm.clip_param,
                        algorithm.entropy_coef,
                    ),
                    (0.01, 0.2, 0.01),
                )
                self.assertEqual(
                    (algorithm.num_learning_epochs, algorithm.num_mini_batches), (5, 4)
                )
                self.assertEqual(
                    (algorithm.gamma, algorithm.lam, algorithm.max_grad_norm),
                    (0.99, 0.95, 1.0),
                )
                self.assertEqual(
                    (algorithm.value_loss_coef, algorithm.use_clipped_value_loss),
                    (1.0, True),
                )
                self.assertEqual(
                    (cfg.num_steps_per_env, cfg.max_iterations, cfg.save_interval),
                    (24, 10001, 100),
                )
                self.assertEqual(cfg.experiment_name, "go2_depth_privileged_velocity")

    def test_depth_task_cfgs_stay_schema2(self):
        from mjlab.tasks.registry import load_rl_cfg

        for task_id in (
            "Unitree-Go2-Rough-G1Cmd-Depth",
            "Unitree-Go2-Stairs-G1Cmd-Depth",
        ):
            with self.subTest(task=task_id):
                cfg = load_rl_cfg(task_id)
                self.assertEqual(
                    cfg.obs_groups,
                    {"actor": ("actor", "camera"), "critic": ("critic",)},
                )
                self.assertEqual(cfg.actor.class_name, "CNNModel")
                self.assertEqual(cfg.algorithm.learning_rate, 3.0e-4)

    def test_loader_pinned_architecture_matches_the_runner_cfg(self):
        from scaldp.supervision.privileged_teacher import (
            PRIVILEGED_ACTOR_ACTIVATION,
            PRIVILEGED_ACTOR_HIDDEN_DIMS,
        )
        from mjlab.tasks.registry import load_rl_cfg

        cfg = load_rl_cfg(STAIRS_PRIV)
        self.assertEqual(
            (tuple(cfg.actor.hidden_dims), cfg.actor.activation),
            (PRIVILEGED_ACTOR_HIDDEN_DIMS, PRIVILEGED_ACTOR_ACTIVATION),
        )


class StampBuilderTests(unittest.TestCase):
    def test_stamp_matches_the_live_action_term(self):
        builder = train_module()
        stamp = builder._privileged_teacher_stamp(
            STAIRS_PRIV,
            FakeEnv(),
            {"obs_groups": {"actor": ("critic",), "critic": ("critic",)}},
        )
        self.assertEqual(
            stamp,
            {
                "kind": "privileged_critic",
                "observation_dim": 1222,
                "action_dim": 12,
                "joint_order": JOINT_ORDER,
                "action_scale": ACTION_SCALE,
                "action_offset": ACTION_OFFSET,
                "history_steps": 1,
            },
        )

    def test_other_ids_and_bad_groups_refuse(self):
        builder = train_module()
        self.assertIsNone(
            builder._privileged_teacher_stamp(
                "Unitree-Go2-Stairs-G1Cmd-Depth", FakeEnv(), {}
            )
        )
        self.assertIsNone(
            builder._privileged_teacher_stamp("Unitree-Go2-Flat", FakeEnv(), {})
        )
        with self.assertRaisesRegex(ValueError, "actor/critic groups"):
            builder._privileged_teacher_stamp(
                STAIRS_PRIV,
                FakeEnv(),
                {"obs_groups": {"actor": ("actor", "camera"), "critic": ("critic",)}},
            )

    def test_stamp_tolerates_scalar_terms_but_refuses_bad_widths(self):
        builder = train_module()
        # float64 tensor: the values survive the builder's float64 upcast exactly,
        # so the equality assertion documents the broadcast-row handling. A real
        # env's float32 offset lands in the stamp as the float32-resolved values.
        term = SimpleNamespace(
            _target_names=list(JOINT_ORDER),
            scale=0.25,
            offset=torch.tensor(ACTION_OFFSET, dtype=torch.float64).repeat(2, 1),
        )
        env = SimpleNamespace(
            action_manager=SimpleNamespace(get_term=lambda name: term)
        )
        stamp = builder._privileged_teacher_stamp(
            ROUGH_PRIV,
            env,
            {"obs_groups": {"actor": ("critic",), "critic": ("critic",)}},
        )
        self.assertEqual(stamp["action_offset"], ACTION_OFFSET)
        term.scale = [0.25] * 11
        with self.assertRaisesRegex(ValueError, "not a 12-wide finite vector"):
            builder._privileged_teacher_stamp(
                ROUGH_PRIV,
                env,
                {"obs_groups": {"actor": ("critic",), "critic": ("critic",)}},
            )


class StampRoundTripTests(unittest.TestCase):
    def _write_checkpoint(self, directory, stamp):
        from rsl_rl.models import MLPModel
        from tensordict import TensorDict
        from scaldp.training_eval.policy_adapters import sha256
        from scaldp.supervision.privileged_teacher import PRIVILEGED_ACTOR_HIDDEN_DIMS

        obs = TensorDict({"critic": torch.zeros(2, 1222)}, batch_size=[2])
        model = MLPModel(
            obs,
            {"actor": ("critic",)},
            "actor",
            12,
            hidden_dims=PRIVILEGED_ACTOR_HIDDEN_DIMS,
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        )
        with torch.no_grad():
            model.obs_normalizer.update(torch.randn(64, 1222) * 3.0 + 5.0)
        path = Path(directory) / "model_1.pt"
        torch.save(
            {
                "actor_state_dict": model.state_dict(),
                "optimizer_state_dict": {},
                "iter": 1,
                "infos": {"privileged_teacher": stamp},
            },
            path,
        )
        return path, sha256(path)

    def _settings(self, temp, path, digest):
        import yaml
        from scaldp.config import default_shared_path, load_config

        with PRIVILEGED_KD001.open(encoding="utf-8") as stream:
            tree = yaml.safe_load(stream)
        tree["guided_distillation"]["teacher"]["path"] = str(path)
        tree["guided_distillation"]["teacher"]["sha256"] = digest
        copy = Path(temp) / "privileged_kd001.yaml"
        with copy.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(tree, stream, sort_keys=True)
        from scaldp.config import load_config
        from scaldp.supervision.config import parse_guided_settings

        return parse_guided_settings(
            load_config(copy, shared=default_shared_path(PRIVILEGED_KD001))
        )

    def test_built_stamp_round_trips_through_loader_and_gate(self):
        from scaldp.supervision.guided_kd import TeacherGate
        from scaldp.supervision.privileged_teacher import (
            PrivilegedPpoTeacher,
            load_privileged_ppo_teacher,
        )

        builder = train_module()
        stamp = builder._privileged_teacher_stamp(
            STAIRS_PRIV,
            FakeEnv(),
            {"obs_groups": {"actor": ("critic",), "critic": ("critic",)}},
        )
        with tempfile.TemporaryDirectory() as temp:
            path, digest = self._write_checkpoint(temp, stamp)
            teacher = load_privileged_ppo_teacher(
                path, digest, task_id="Unitree-Go2-Stairs-G1Cmd-Depth"
            )
            self.assertIsInstance(teacher, PrivilegedPpoTeacher)
            self.assertEqual(teacher.contract.kind, stamp["kind"])
            self.assertEqual(teacher.contract.observation_dim, stamp["observation_dim"])
            self.assertEqual(teacher.contract.action_dim, stamp["action_dim"])
            self.assertEqual(teacher.contract.joint_order, tuple(stamp["joint_order"]))
            self.assertEqual(
                teacher.contract.action_scale, tuple(stamp["action_scale"])
            )
            self.assertEqual(
                teacher.contract.action_offset, tuple(stamp["action_offset"])
            )
            settings = self._settings(temp, path, digest)
            gate = TeacherGate(
                settings,
                task_id="Unitree-Go2-Stairs-G1Cmd-Depth",
                terrain_family="stairs",
                teacher_observation_dim=1222,
                device="cpu",
            )
            self.assertIsInstance(gate.teacher, PrivilegedPpoTeacher)
            torch.manual_seed(3)
            rows = torch.randn(3, 1222)
            self.assertEqual(tuple(gate.query(rows).shape), (3, 12))
            self.assertTrue(torch.isfinite(gate.query(rows)).all())

    def test_resume_validator_accepts_and_refuses(self):
        builder = train_module()
        stamp = builder._privileged_teacher_stamp(
            STAIRS_PRIV,
            FakeEnv(),
            {"obs_groups": {"actor": ("critic",), "critic": ("critic",)}},
        )
        with tempfile.TemporaryDirectory() as temp:
            path, _ = self._write_checkpoint(temp, stamp)
            builder._validate_privileged_resume_checkpoint(path, stamp)
            drifted = dict(stamp, action_scale=[0.5] * 12)
            with self.assertRaisesRegex(RuntimeError, "teacher stamp differs"):
                builder._validate_privileged_resume_checkpoint(path, drifted)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            payload["actor_state_dict"] = {"mlp.0.weight": torch.zeros(8, 5093)}
            narrow = Path(temp) / "narrow.pt"
            torch.save(payload, narrow)
            with self.assertRaisesRegex(RuntimeError, "width 1222"):
                builder._validate_privileged_resume_checkpoint(narrow, stamp)


if __name__ == "__main__":
    unittest.main()
