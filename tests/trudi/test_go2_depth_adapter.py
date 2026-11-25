import unittest
from types import SimpleNamespace

import torch

from scaldp.envs.mjlab import MjlabAdapter
from scaldp.observations.extract import (
    extract_depth_observation_groups,
    extract_observation_groups,
)

TASK = "Unitree-Go2-Rough-G1Cmd-Depth"


def groups(marker: float = 0.0, critic_dim: int = 1222):
    return {
        "actor": torch.full((2, 47), marker),
        "camera": torch.full((2, 1, 58, 87), marker),
        "critic": torch.full((2, critic_dim), marker + 1),
    }


class FakeEnv:
    device = "cpu"
    num_envs = 2
    episode_length_buf = torch.zeros(2, dtype=torch.long)
    action_manager = SimpleNamespace(total_action_dim=12)
    step_dt = 0.02

    def __init__(self):
        self.observation = groups()

    def reset(self):
        return self.observation, {}

    def step(self, action):
        return (
            self.observation,
            torch.zeros(2),
            torch.tensor([True, False]),
            torch.zeros(2, dtype=torch.bool),
            {},
        )


class DepthAdapterTests(unittest.TestCase):
    def test_reset_step_transport_and_teacher_cache_use_the_same_result(self):
        env = FakeEnv()
        adapter = MjlabAdapter(env, TASK)
        actor, critic = adapter.reset()
        self.assertEqual(tuple(actor.shape), (2, 5093))
        self.assertTrue(torch.equal(actor[:, :47], env.observation["actor"]))
        self.assertTrue(
            torch.equal(actor[:, 47:].reshape(2, 1, 58, 87), env.observation["camera"])
        )
        self.assertTrue(torch.equal(critic, env.observation["critic"]))
        teacher = adapter.teacher_observations()
        expected = torch.cat(
            (env.observation["actor"], env.observation["camera"].flatten(1)), dim=1
        )
        self.assertEqual(tuple(teacher.shape), (2, 5093))
        self.assertTrue(torch.equal(teacher, actor))
        self.assertTrue(torch.equal(teacher, expected))
        actor.fill_(9)
        self.assertTrue(torch.equal(teacher, expected))
        previous = teacher.clone()
        env.observation = groups(0.25)
        env.observation["actor"][0].fill_(0.3)
        env.observation["camera"][0].fill_(0.4)
        actor, _, _, terminated, _, _ = adapter.step(torch.zeros(2, 12))
        self.assertEqual(terminated.tolist(), [True, False])
        self.assertTrue(torch.equal(previous, torch.zeros_like(previous)))
        self.assertTrue(torch.equal(adapter.teacher_observations(), actor))
        self.assertTrue(torch.equal(actor[0, :47], torch.full((47,), 0.3)))
        self.assertTrue(torch.equal(actor[0, 47:], torch.full((58 * 87,), 0.4)))

    def test_depth_extraction_is_strict_and_teacher_is_not_transport(self):
        observation = groups(-0.25)
        proprio, camera, critic, teacher = extract_depth_observation_groups(
            observation, task_id=TASK
        )
        packed, packed_critic = extract_observation_groups(observation, task_id=TASK)
        self.assertEqual(tuple(packed.shape), (2, 5093))
        self.assertTrue(torch.equal(packed[:, :47], proprio))
        self.assertTrue(torch.equal(packed[:, 47:].reshape_as(camera), camera))
        self.assertTrue(torch.equal(packed_critic, critic))
        self.assertEqual(tuple(teacher.shape), (2, 5093))
        self.assertTrue(torch.equal(teacher, packed))
        for key in ("actor", "camera", "critic"):
            missing = dict(observation)
            del missing[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                extract_depth_observation_groups(missing, task_id=TASK)
        observation["teacher"] = torch.zeros(2, 234)
        with self.assertRaisesRegex(ValueError, "forbids a separate teacher"):
            extract_depth_observation_groups(observation, task_id=TASK)
        observation.pop("teacher")
        observation["camera"].fill_(0.6)
        with self.assertRaises(ValueError):
            extract_depth_observation_groups(observation, task_id=TASK)

    def test_shape_device_and_finiteness_checks_cover_all_schema2_groups(self):
        for field, value, message in (
            ("camera", torch.zeros(1, 1, 58, 87), "share batch size"),
            (
                "camera",
                torch.empty(2, 1, 58, 87, device="meta"),
                "share batch size and device",
            ),
            ("critic", torch.full((2, 1222), float("nan")), "must be finite"),
        ):
            observation = groups()
            observation[field] = value
            with (
                self.subTest(field=field, message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                extract_depth_observation_groups(observation, task_id=TASK)

    def test_schema1_requires_its_raw_scan_teacher_explicitly(self):
        observation = groups(critic_dim=261)
        observation["teacher"] = torch.full((2, 234), 3.0)
        _, _, critic, teacher = extract_depth_observation_groups(
            observation, task_id=TASK, observation_schema_version=1
        )
        self.assertEqual(tuple(critic.shape), (2, 261))
        self.assertEqual(tuple(teacher.shape), (2, 234))
        self.assertTrue(torch.equal(teacher, observation["teacher"]))
        packed, old_critic = extract_observation_groups(
            observation, task_id=TASK, observation_schema_version=1
        )
        self.assertEqual(tuple(packed.shape), (2, 5093))
        self.assertTrue(torch.equal(old_critic, critic))
        with self.assertRaisesRegex(ValueError, "requires teacher shape"):
            extract_depth_observation_groups(
                {key: value for key, value in observation.items() if key != "teacher"},
                task_id=TASK,
                observation_schema_version=1,
            )


if __name__ == "__main__":
    unittest.main()
