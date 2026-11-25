from __future__ import annotations

import copy
import math
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.trainers.base import create_base_trainer
from scaldp.config import load_config, validate_config
from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM
from scaldp.observations.normalizer import DepthNormalizer
from scaldp.trainers.storage.depth import DepthGuidedRolloutStorage, DepthRolloutStorage
from scaldp.observations.normalizer import EmpiricalNormalizer
from scaldp.runs.runner import CTrudiMjlabRunner


ROOT = Path(__file__).resolve().parents[2]
DEPTH_TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
UNION_LOG_DET = 10.311815916045688


def depth_config(lambda_: float = 0.01) -> dict:
    config = load_config(ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml")
    single = load_config(ROOT / "configs/trudi/candidate_a_go2_stairs_kd.yaml")
    config["task_id"] = DEPTH_TASK
    config["contract"].update(
        actor_observation_dim=47,
        critic_observation_dim=261,
        action_dim=12,
        control_frequency_hz=50,
        observation_schema_version=1,
        teacher_observation_dim=234,
        camera_shape=list(CAMERA_SHAPE),
    )
    config["perception"] = {
        "sensor": "front_depth",
        "near": 0.3,
        "far": 3.0,
        "fovy": 58.0,
        "latency_steps": 7,
        "parent_body": "robot/base_link",
        "pos": [0.350, 0.0, 0.100],
        "quat": [0.6472, 0.2848, -0.2848, -0.6472],
        "storage_dtype": "float32",
    }
    config["guided_distillation"]["lambda"] = lambda_
    config["guided_distillation"]["smoothing_std"] = 0.1
    config["guided_distillation"]["teacher"] = copy.deepcopy(
        single["guided_distillation"]["teacher"]
    )
    config["guided_distillation"]["teacher"]["family"] = "mixed"
    config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8, critic_width=8, auxiliary_feature_dim=4, critic_atoms=5
    )
    return config


class DepthTrainerConstructionTests(unittest.TestCase):
    def test_depth_candidate_a_selects_depth_components_and_keeps_pinned_box(
        self,
    ) -> None:
        trainer = create_base_trainer(depth_config(), 3, "cpu")
        self.assertEqual(
            (trainer.actor.observation_dim, trainer.critic.observation_dim), (47, 261)
        )
        self.assertEqual(
            trainer.actor.forward_score.depth_encoder.cnn[0].in_channels, 1
        )
        self.assertIsInstance(trainer.actor_normalizer, DepthNormalizer)
        self.assertEqual(tuple(trainer.actor_normalizer.mean.shape), (47,))
        self.assertIsInstance(trainer.critic_normalizer, EmpiricalNormalizer)
        self.assertEqual(tuple(trainer.critic_normalizer.mean.shape), (261,))
        self.assertIsInstance(trainer.storage, DepthGuidedRolloutStorage)
        self.assertEqual(tuple(trainer.storage.actor_observations.shape), (2, 3, 47))
        self.assertEqual(
            tuple(trainer.storage.camera_observations.shape), (2, 3, *CAMERA_SHAPE)
        )
        self.assertEqual(tuple(trainer.storage.next_features.shape), (2, 3, 4))
        self.assertEqual(tuple(trainer.storage.teacher_actions.shape), (2, 3, 12))
        encoder_weight = trainer.actor.forward_score.depth_encoder.cnn[0].weight
        self.assertTrue(
            any(
                parameter is encoder_weight
                for group in trainer.actor_optimizer.param_groups
                for parameter in group["params"]
            )
        )
        reference_weight = trainer.reference_actor.forward_score.depth_encoder.cnn[
            0
        ].weight
        self.assertNotEqual(encoder_weight.data_ptr(), reference_weight.data_ptr())
        self.assertFalse(
            any(
                parameter.requires_grad
                for parameter in trainer.reference_actor.forward_score.depth_encoder.parameters()
            )
        )
        self.assertEqual(trainer.actor.bounds_log_det, UNION_LOG_DET)

    def test_depth_zero_kd_keeps_camera_storage_without_teacher_columns(self) -> None:
        trainer = create_base_trainer(depth_config(0.0), 2, "cpu")
        self.assertIsNone(trainer.guided_kd)
        self.assertIsInstance(trainer.storage, DepthRolloutStorage)
        self.assertEqual(
            tuple(trainer.storage.camera_observations.shape), (2, 2, *CAMERA_SHAPE)
        )
        self.assertFalse(hasattr(trainer.storage, "teacher_actions"))


class DepthTeacherCollectionTests(unittest.TestCase):
    def test_collection_queries_cached_raw_teacher_rows_with_pre_step_labels(
        self,
    ) -> None:
        labels = SimpleNamespace(
            labels=torch.tensor([2, 0]), valid=torch.tensor([True, False])
        )

        class Env:
            device = "cpu"
            episode_length_buf = torch.zeros(2)

            def __init__(self):
                self.teacher = torch.full((2, 234), 7.0)
                self.stepped = False

            def teacher_observations(self):
                return self.teacher

            def terrain_labels(self):
                self.assert_pre_step = not self.stepped
                return labels

            def step(self, action):
                self.stepped = True
                self.teacher = torch.full((2, 234), 99.0)
                return (
                    torch.zeros(2, 5093),
                    torch.zeros(2, 261),
                    torch.zeros(2),
                    torch.zeros(2, dtype=torch.bool),
                    torch.zeros(2, dtype=torch.bool),
                    {},
                )

        class Trainer:
            actor = SimpleNamespace(action_b=torch.zeros(12), action_c=torch.ones(12))

            def normalize_collection(self, actor, critic):
                return actor, critic

            def action_and_value(self, actor, critic, sampler):
                if not hasattr(self, "first_actor_input"):
                    self.first_actor_input = actor.clone()
                return torch.zeros(2, 12), torch.zeros(2)

            def add_transition(self, *args, guided_kd_columns=None, **kwargs):
                self.columns = guided_kd_columns

            def update(self):
                return {}

        class Gate:
            routing = object()

            def query(self, observation, route_labels):
                self.observation = observation.clone()
                self.labels = route_labels.clone()
                return route_labels[:, None].float().expand(-1, 12)

        class Stats:
            def observe(self, *args):
                pass

            def observe_routes(self, *args):
                pass

            def drain(self):
                return {}

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env, runner.trainer = Env(), Trainer()
        runner.config = {
            "training": {"rollout_steps": 1},
            "contract": {"actor_observation_dim": 47, "teacher_observation_dim": 234},
        }
        runner.actor_raw, runner.critic_raw = torch.zeros(2, 5093), torch.zeros(2, 261)
        runner.actor_obs, runner.critic_obs = (
            torch.full_like(runner.actor_raw, 0.25),
            runner.critic_raw,
        )
        runner.episode_return, runner.episode_length = torch.zeros(2), torch.zeros(2)
        runner.curriculum_audit, runner._double_normalizer_update = None, False
        runner._guided_gate, runner._guided_collection_stats = Gate(), Stats()

        runner.collect_and_update()

        self.assertEqual(tuple(runner._guided_gate.observation.shape), (2, 234))
        self.assertTrue(
            torch.equal(runner._guided_gate.observation, torch.full((2, 234), 7.0))
        )
        self.assertTrue(
            torch.equal(runner.trainer.first_actor_input, torch.full((2, 5093), 0.25))
        )
        self.assertTrue(runner.env.assert_pre_step)
        self.assertTrue(
            torch.equal(runner.trainer.columns["teacher_labels"], labels.labels)
        )
        self.assertTrue(
            torch.equal(
                runner.trainer.columns["teacher_actions"][:, 0], labels.labels.float()
            )
        )
        self.assertTrue(
            torch.equal(runner.trainer.columns["teacher_valid"], labels.valid)
        )


class DepthRunnerInputTests(unittest.TestCase):
    def test_teacher_distance_gets_cached_rows_and_pre_step_routing(self):
        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.config = {
            "contract": {"actor_observation_dim": 47, "teacher_observation_dim": 234}
        }
        privileged, labels = (
            torch.full((2, 234), 9.0),
            SimpleNamespace(
                labels=torch.tensor([1, 3]), valid=torch.tensor([True, False])
            ),
        )

        class Env:
            stepped = False

            def teacher_observations(self):
                return privileged

            def terrain_labels(self):
                self.read_before_step = not self.stepped
                return labels

        class Distance:
            def observe(self, *args):
                self.args = args

        env, distance = Env(), Distance()
        runner._observe_teacher_distance(
            env,
            torch.zeros(2, 5093),
            torch.zeros(2, 12),
            torch.ones(2, dtype=torch.bool),
            distance,
            True,
        )
        self.assertTrue(env.read_before_step)
        self.assertIs(distance.args[0], privileged)
        self.assertTrue(torch.equal(distance.args[3], labels.labels))
        self.assertTrue(torch.equal(distance.args[4], labels.valid))

    def test_depth_preflight_rejects_unsupported_flags_at_zero_kd(self):
        config = depth_config(0.0)
        config["training"]["diagnostic_value_heads"] = True
        with self.assertRaisesRegex(
            ValueError, "depth tasks do not support diagnostic_value_heads"
        ):
            validate_config(config)
        config = depth_config(0.0)
        config.pop("guided_distillation")
        config["monitor_current"] = {"enabled": True}
        with self.assertRaisesRegex(
            ValueError, "depth tasks do not support monitor_current"
        ):
            validate_config(config)


class DepthUpdateTests(unittest.TestCase):
    def _fill(self, trainer, valid):
        rows = 4
        labels = torch.arange(rows)
        images = torch.tensor([0.125, 0.25, 0.5, 0.75])
        for step in range(2):
            actor = torch.zeros(rows, TRANSPORT_DIM)
            actor[:, :PROPRIO_DIM] = torch.arange(rows).view(-1, 1) / 10 + step
            actor[:, PROPRIO_DIM:] = images[:, None]
            next_actor = actor.clone()
            next_actor[:, PROPRIO_DIM:] += 0.03125
            critic_raw = (
                torch.arange(rows * 261, dtype=torch.float32).view(rows, 261) / 100
            )
            actor, critic = trainer.normalize_collection(actor, critic_raw)
            next_actor, next_critic = trainer.normalize_collection(
                next_actor, critic_raw.clone()
            )
            trainer.add_transition(
                actor,
                critic,
                next_actor,
                next_critic,
                torch.zeros(rows, 12),
                torch.tensor([1.0, 0.5, 1.5, 0.75]),
                torch.zeros(rows, dtype=torch.bool),
                torch.zeros(rows, dtype=torch.bool),
                torch.zeros(rows),
                torch.zeros(rows),
                torch.full((rows,), step, dtype=torch.long),
                guided_kd_columns={
                    "teacher_actions": labels[:, None].float().expand(-1, 12) * 0.05,
                    "teacher_valid": valid.clone(),
                    "teacher_labels": labels,
                },
            )

    def test_canonical_update_keeps_camera_aligned_and_trains_cnn_from_q_and_kd(self):
        config = depth_config()
        mixed = load_config(ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml")
        config["guided_distillation"]["teacher"] = copy.deepcopy(
            mixed["guided_distillation"]["teacher"]
        )
        config["guided_distillation"]["smoothing_std"] = {
            family: 0.1 for family in ("stairs", "slopes", "rough", "waves")
        }
        config["guided_distillation"]["diagnostics_every"] = 1
        config["training"]["term_grad_norm_every"] = 1
        trainer = create_base_trainer(config, 4, "cpu")
        valid = torch.tensor([True, False, True, False])
        self._fill(trainer, valid)
        storage = trainer.storage
        self.assertTrue(
            torch.equal(
                storage.camera_observations[0, :, 0, 0, 0],
                torch.tensor([0.125, 0.25, 0.5, 0.75]),
            )
        )
        self.assertEqual(tuple(storage.actor_observations.shape), (2, 4, PROPRIO_DIM))
        self.assertEqual(
            tuple(storage.camera_observations.shape), (2, 4, *CAMERA_SHAPE)
        )
        normalizers = [
            copy.deepcopy(item.state_dict())
            for item in (trainer.actor_normalizer, trainer.critic_normalizer)
        ]
        cnn = trainer.actor.forward_score.depth_encoder.cnn[0].weight
        before_cnn = cnn.detach().clone()
        next_inputs, actor_batches, kd_batches = [], [], []
        sample = trainer.actor.sample_with_log_prob
        trajectory = trainer.objective
        kd = trainer.guided_kd

        def capture_sample(observation, **kwargs):
            next_inputs.append(observation.detach().clone())
            return sample(observation, **kwargs)

        def capture_trajectory(*args, **kwargs):
            actor_batches.append(args[1].detach().clone())
            return trajectory(*args, **kwargs)

        def capture_kd(
            actor, features, teacher_actions, teacher_valid, violated, **kwargs
        ):
            kd_batches.append(
                (
                    features.detach().clone(),
                    kwargs["teacher_labels"].clone(),
                    teacher_valid.clone(),
                )
            )
            return kd(
                actor, features, teacher_actions, teacher_valid, violated, **kwargs
            )

        trainer.actor.sample_with_log_prob = capture_sample
        trainer.objective = capture_trajectory
        trainer.guided_kd = capture_kd
        metrics = trainer.update()
        self.assertEqual(len(next_inputs), 2)
        self.assertTrue(all(value.shape == (4, TRANSPORT_DIM) for value in next_inputs))
        self.assertTrue(
            torch.equal(
                torch.cat(next_inputs)[:, PROPRIO_DIM],
                torch.tensor([0.15625, 0.28125, 0.53125, 0.78125] * 2),
            )
        )
        self.assertTrue(
            torch.equal(
                actor_batches[0][:, PROPRIO_DIM].sort().values,
                torch.tensor([0.125, 0.25, 0.5, 0.75] * 2).sort().values,
            )
        )
        features, routed_labels, routed_valid = kd_batches[0]
        self.assertEqual(tuple(features.shape), (8, TRANSPORT_DIM))
        image_values = torch.tensor([0.125, 0.25, 0.5, 0.75])
        for image, label, is_valid in zip(
            features[:, PROPRIO_DIM], routed_labels, routed_valid
        ):
            index = int(torch.argmin((image_values - image).abs()))
            self.assertEqual(int(label), index)
            self.assertEqual(bool(is_valid), bool(valid[index]))
        layer = "guided_kd/grad/layer/forward_score.depth_encoder.cnn.0.weight/"
        self.assertGreater(metrics[layer + "q_norm_postclip"], 0.0)
        self.assertGreater(metrics[layer + "kd_norm_postclip"], 0.0)
        self.assertFalse(torch.equal(cnn, before_cnn))
        self.assertEqual(storage.cursor, 0)
        for normalizer, state in zip(
            (trainer.actor_normalizer, trainer.critic_normalizer), normalizers
        ):
            self.assertTrue(
                all(
                    torch.equal(value, normalizer.state_dict()[key])
                    for key, value in state.items()
                )
            )

        names, parameters = zip(*trainer.actor.named_parameters())
        kd_loss, _ = kd(
            trainer.actor,
            features[:4],
            torch.zeros(4, 12),
            torch.ones(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
            teacher_labels=torch.arange(4),
        )
        gradients = torch.autograd.grad(kd_loss, parameters, allow_unused=True)
        reached = {
            name
            for name, grad in zip(names, gradients)
            if grad is not None and bool(grad.abs().sum() > 0)
        }
        self.assertTrue(reached)
        self.assertTrue(
            all(name.startswith("forward_score.") for name in reached), reached
        )
        self.assertTrue(any("depth_encoder" in name for name in reached))
        self.assertTrue(
            all(
                name not in reached
                for name in ("raw_friction", "log_temperature", "log_lagrangian")
            )
        )

        trainer.actor.sample_with_log_prob = sample
        trainer.objective = trajectory
        trainer.guided_kd = kd
        trainer.guided_settings = replace(trainer.guided_settings, diagnostics_every=0)
        self._fill(trainer, torch.zeros(4, dtype=torch.bool))
        zero_valid = trainer.update()
        self.assertEqual(zero_valid["guided_kd/active_fraction"], 0.0)
        self.assertEqual(zero_valid["guided_kd/loss_weighted"], 0.0)
        self.assertTrue(
            all(
                math.isfinite(zero_valid[key])
                for key in ("actor_loss", "critic_loss", "guided_kd/loss_weighted")
            )
        )
        self.assertEqual(storage.cursor, 0)


class StairsSchema2TeacherAlignmentTests(unittest.TestCase):
    """H-E68 package 12: the stairs depth PPO teacher reads the student's own inputs."""

    TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"

    def _groups(self, seed: int = 0) -> dict:
        generator = torch.Generator().manual_seed(seed)
        return {
            "actor": torch.randn(3, PROPRIO_DIM, generator=generator),
            "camera": torch.rand(3, *CAMERA_SHAPE, generator=generator) - 0.5,
            "critic": torch.randn(3, 1222, generator=generator),
        }

    def _runner(self, gate, stats, packed: torch.Tensor):
        class Env:
            device = "cpu"
            episode_length_buf = torch.zeros(2)
            stepped = False

            def teacher_observations(self):
                self.read_before_step = not self.stepped
                return packed

            def step(self, action):
                self.stepped = True
                return (
                    torch.zeros(2, 5093),
                    torch.zeros(2, 1222),
                    torch.zeros(2),
                    torch.zeros(2, dtype=torch.bool),
                    torch.zeros(2, dtype=torch.bool),
                    {},
                )

        class Trainer:
            actor = SimpleNamespace(action_b=torch.zeros(12), action_c=torch.ones(12))
            columns = None

            def normalize_collection(self, actor, critic):
                return actor, critic

            def action_and_value(self, actor, critic, sampler):
                return torch.zeros(2, 12), torch.zeros(2)

            def add_transition(self, *args, guided_kd_columns=None, **kwargs):
                self.columns = guided_kd_columns

            def update(self):
                return {}

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env, runner.trainer = Env(), Trainer()
        runner.config = {
            "task_id": self.TASK,
            "terrain_family": "stairs",
            "training": {"rollout_steps": 1},
            "contract": {"actor_observation_dim": 47, "teacher_observation_dim": 5093},
        }
        runner.actor_raw, runner.critic_raw = packed.clone(), torch.zeros(2, 1222)
        runner.actor_obs, runner.critic_obs = runner.actor_raw, runner.critic_raw
        runner.episode_return, runner.episode_length = torch.zeros(2), torch.zeros(2)
        runner.curriculum_audit, runner._double_normalizer_update = None, False
        runner._guided_gate, runner._guided_collection_stats = gate, stats
        return runner

    def test_adapter_teacher_row_is_the_actor_input_and_ignores_the_critic(
        self,
    ) -> None:
        from scaldp.envs.mjlab import MjlabAdapter
        from scaldp.tasks import get_task_spec

        adapter = MjlabAdapter.__new__(MjlabAdapter)
        adapter.task_id, adapter.task_spec = self.TASK, get_task_spec(self.TASK)
        adapter._teacher_observation = None
        groups = self._groups()
        actor, critic = adapter.refresh_observations(groups)
        teacher = adapter.teacher_observations()
        self.assertEqual(tuple(teacher.shape), (3, TRANSPORT_DIM))
        self.assertTrue(torch.equal(actor, teacher))
        self.assertTrue(
            torch.equal(
                teacher,
                torch.cat((groups["actor"], groups["camera"].flatten(1)), dim=1),
            )
        )
        self.assertNotEqual(actor.data_ptr(), teacher.data_ptr())
        self.assertTrue(torch.equal(critic, groups["critic"]))
        # Critic-only changes (the clean scan lives there) cannot move the teacher row.
        adapter.refresh_observations(groups | {"critic": groups["critic"] + 100.0})
        self.assertTrue(torch.equal(adapter.teacher_observations(), teacher))

    def test_single_teacher_collection_queries_the_pre_step_actor_row(self) -> None:
        class Gate:
            routing = None

            def query(self, observation):
                self.observation = observation.clone()
                return torch.full((observation.shape[0], 12), 0.5)

        stats = SimpleNamespace(observe=lambda *args: None, drain=lambda: {})
        packed = torch.rand(2, TRANSPORT_DIM) - 0.5
        runner = self._runner(Gate(), stats, packed)
        runner.collect_and_update()
        self.assertTrue(runner.env.read_before_step)
        self.assertTrue(torch.equal(runner._guided_gate.observation, packed))
        self.assertTrue(
            torch.equal(
                runner.trainer.columns["teacher_actions"], torch.full((2, 12), 0.5)
            )
        )
        self.assertTrue(bool(runner.trainer.columns["teacher_valid"].all()))

    def test_zero_kd_with_distance_diagnostic_builds_the_gate_but_never_queries_it_in_rollouts(
        self,
    ) -> None:
        from unittest import mock

        built = []

        class Gate:
            routing = None

            def __init__(self, settings, **kwargs):
                self.kwargs, self.queries = kwargs, 0
                built.append(self)

            def validate_environment(self, env):
                return {}

            def query(self, *args):
                self.queries += 1
                raise AssertionError("lambda 0 queried the teacher during collection")

        runner = self._runner(None, None, torch.rand(2, TRANSPORT_DIM) - 0.5)
        runner.trainer.guided_settings = SimpleNamespace(
            active=False, teacher_action_distance=True, routing=None
        )
        with mock.patch("scaldp.supervision.guided_kd.TeacherGate", Gate):
            runner._setup_guided_teacher(runner.env)
        self.assertEqual(len(built), 1)
        self.assertEqual(built[0].kwargs["teacher_observation_dim"], 5093)
        self.assertIsNone(runner._guided_collection_stats)
        runner.collect_and_update()
        self.assertEqual(built[0].queries, 0)
        self.assertIsNone(runner.trainer.columns)


if __name__ == "__main__":
    unittest.main()
