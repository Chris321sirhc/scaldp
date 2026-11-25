"""Structural checks for the Go2 depth PPO runner config."""

import unittest

import torch
from tensordict import TensorDict

try:
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401

    HAS_MJLAB = True
except ImportError:
    HAS_MJLAB = False


@unittest.skipUnless(HAS_MJLAB, "Go2 depth PPO config requires mjlab")
class DepthPpoConfigTests(unittest.TestCase):
    def test_actor_camera_critic_groups_and_smoke_override_surface(self):
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )

        cfg = unitree_go2_depth_ppo_runner_cfg()
        self.assertEqual(
            cfg.obs_groups, {"actor": ("actor", "camera"), "critic": ("critic",)}
        )
        self.assertEqual(cfg.actor.class_name, "CNNModel")
        self.assertEqual(cfg.actor.hidden_dims, (2048, 1024, 512, 256, 128))
        self.assertTrue(cfg.actor.obs_normalization)
        self.assertEqual(cfg.actor.cnn_cfg["output_channels"], [16, 32, 64])
        self.assertEqual(cfg.critic.hidden_dims, (512, 256, 128))
        self.assertTrue(cfg.critic.obs_normalization)
        self.assertEqual(cfg.num_steps_per_env, 24)
        self.assertLess(cfg.max_iterations, 1_000_000)
        self.assertFalse(hasattr(cfg, "teacher"))


@unittest.skipUnless(HAS_MJLAB, "Go2 depth PPO model requires mjlab")
class DepthPpoModelTests(unittest.TestCase):
    def test_registered_cnn_actor_and_privileged_critic_train_on_cpu(self):
        import copy

        from mjlab.tasks.registry import load_rl_cfg
        from rsl_rl.models import CNNModel, MLPModel
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )

        torch.manual_seed(7)
        cfg = unitree_go2_depth_ppo_runner_cfg()
        registered = load_rl_cfg("Unitree-Go2-Rough-G1Cmd-Depth")
        self.assertEqual(registered.obs_groups, cfg.obs_groups)
        obs = TensorDict(
            {
                "actor": torch.randn(2, 47),
                "camera": torch.zeros(2, 1, 58, 87),
                "critic": torch.randn(2, 1222),
            },
            batch_size=[2],
        )
        groups = {key: list(value) for key, value in cfg.obs_groups.items()}
        actor = CNNModel(
            obs,
            groups,
            "actor",
            12,
            hidden_dims=cfg.actor.hidden_dims,
            activation=cfg.actor.activation,
            obs_normalization=cfg.actor.obs_normalization,
            distribution_cfg=copy.deepcopy(cfg.actor.distribution_cfg),
            cnn_cfg=cfg.actor.cnn_cfg,
        )
        critic = MLPModel(
            obs,
            groups,
            "critic",
            1,
            hidden_dims=cfg.critic.hidden_dims,
            activation=cfg.critic.activation,
            obs_normalization=cfg.critic.obs_normalization,
        )
        self.assertEqual(
            (actor.obs_dim, actor.obs_groups, actor.obs_groups_2d),
            (47, ["actor"], ["camera"]),
        )
        expected_normalizer = copy.deepcopy(actor.obs_normalizer)
        expected_normalizer.update(obs["actor"])
        expected_normalizer.update(obs["actor"])
        actor.update_normalization(obs)
        changed = TensorDict(
            {key: value.clone() for key, value in obs.items()}, batch_size=[2]
        )
        changed["camera"].fill_(0.5)
        actor.update_normalization(changed)
        self.assertTrue(
            all(
                torch.equal(value, actor.obs_normalizer.state_dict()[key])
                for key, value in expected_normalizer.state_dict().items()
            )
        )
        means, values = actor(obs), critic(obs)
        self.assertEqual(means.shape, (2, 12))
        self.assertTrue(torch.equal(means, actor(obs)))
        self.assertEqual(values.shape, (2, 1))
        self.assertTrue(torch.isfinite(means).all() and torch.isfinite(values).all())
        self.assertFalse(torch.allclose(means, actor(changed)))
        (means.square().mean() + values.square().mean()).backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in actor.parameters())
        )
        self.assertTrue(
            all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in actor.parameters()
            )
        )
        torch.optim.Adam(
            list(actor.parameters()) + list(critic.parameters()), lr=1e-3
        ).step()
        import copy, tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/depth-ppo.pt"
            torch.save(
                {
                    "actor_state_dict": actor.state_dict(),
                    "critic_state_dict": critic.state_dict(),
                },
                path,
            )
            saved = torch.load(path, map_location="cpu", weights_only=False)
            restored_actor, restored_critic = (
                copy.deepcopy(actor),
                copy.deepcopy(critic),
            )
            restored_actor.load_state_dict(saved["actor_state_dict"], strict=True)
            restored_critic.load_state_dict(saved["critic_state_dict"], strict=True)
            self.assertTrue(torch.equal(actor(obs), restored_actor(obs)))
            self.assertTrue(torch.equal(critic(obs), restored_critic(obs)))

    def test_native_depth_resume_restores_optimizer_and_updates_both_networks(self):
        import copy, tempfile
        from dataclasses import asdict
        from unittest.mock import patch
        from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )
        from tests.scripts.test_ppo_logging_axes import RecordingWriter, replace_init
        from tests.scripts.test_ppo_logging_manifest import CpuEnv

        torch.manual_seed(7)
        cfg = asdict(unitree_go2_depth_ppo_runner_cfg())
        cfg["actor"]["hidden_dims"] = [16]
        cfg["critic"]["hidden_dims"] = [16]
        cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
        cfg.update(
            num_steps_per_env=2,
            logger="wandb",
            obs_groups={"actor": ["actor", "camera"], "critic": ["critic"]},
        )

        class DepthEnv(CpuEnv):
            num_actions = 12

            def get_observations(self):
                return TensorDict(
                    {
                        "actor": torch.rand(4, 47),
                        "camera": torch.rand(4, 1, 58, 87),
                        "critic": torch.rand(4, 1222),
                    },
                    batch_size=[4],
                )

            def step(self, actions):
                return (
                    self.get_observations(),
                    torch.ones(4),
                    torch.ones(4, dtype=torch.bool),
                    {},
                )

        def build(directory):
            runner = VelocityOnPolicyRunner(
                DepthEnv(), copy.deepcopy(cfg), log_dir=directory, device="cpu"
            )
            replace_init(runner, RecordingWriter())
            return runner

        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            first = build(directory)
            first.learn(1)
            payload = first.alg.save()
            payload.update(iter=0, infos={})
            checkpoint = f"{directory}/model_0.pt"
            torch.save(payload, checkpoint)
            resumed = build(directory)
            resumed.load(checkpoint)
            resumed.current_learning_iteration = 1
            restored = copy.deepcopy(resumed.alg.save())
            self.assertTrue(
                any("obs_normalizer" in k for k in payload["actor_state_dict"])
            )
            self.assertTrue(
                all(
                    torch.equal(v, restored[name][k])
                    for name in ("actor_state_dict", "critic_state_dict")
                    for k, v in payload[name].items()
                )
            )
            key = next(iter(payload["optimizer_state_dict"]["state"]))
            self.assertTrue(
                torch.equal(
                    payload["optimizer_state_dict"]["state"][key]["exp_avg"],
                    restored["optimizer_state_dict"]["state"][key]["exp_avg"],
                )
            )
            resumed.learn(1)
            updated = resumed.alg.save()
            self.assertTrue(
                any(
                    not torch.equal(v, updated["actor_state_dict"][k])
                    for k, v in restored["actor_state_dict"].items()
                    if k.startswith("cnns.camera.")
                )
            )
            self.assertTrue(
                any(
                    not torch.equal(v, updated["critic_state_dict"][k])
                    for k, v in restored["critic_state_dict"].items()
                )
            )


if __name__ == "__main__":
    unittest.main()
