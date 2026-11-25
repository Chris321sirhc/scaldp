import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.trainers.base import (
    create_base_trainer,
    create_base_trainer_from_checkpoint,
)
from scaldp.checkpoints.io import (
    save_checkpoint,
    save_numbered_checkpoint,
)
from scaldp.runs.complete import enforce_complete_run
from tests.trudi.test_go2_depth_guided import depth_config as _depth_config


def depth_config(lambda_: float = 0.01) -> dict:
    config = _depth_config(lambda_)
    config["contract"].update(
        critic_observation_dim=1222,
        observation_schema_version=2,
        teacher_observation_dim=5093,
        teacher_kind="actor_camera",
        forward_scan_rays=961,
    )
    config["perception"].update(
        camera_noise={
            "kind": "gaussian",
            "units": "normalized",
            "mean": 0.0,
            "std": 0.0115470054,
        },
        camera_clip=[-0.5, 0.5],
    )
    return config


class DepthCheckpointSchemaTests(unittest.TestCase):
    def test_v5_depth_roundtrip_and_stat_shape(self) -> None:
        trainer = create_base_trainer(depth_config(), 1, "cpu")
        payload = trainer.checkpoint_payload()
        self.assertIn("depth_encoder", payload["score_architecture"])
        restored, _ = create_base_trainer_from_checkpoint(payload, 1, "cpu")
        self.assertEqual(restored.actor_normalizer.mean.shape, (47,))

    def test_stairs_depth_format5_roundtrip_keeps_its_task_identity(self) -> None:
        config = depth_config()
        config.update(task_id="Unitree-Go2-Stairs-G1Cmd-Depth", terrain_family="stairs")
        config["guided_distillation"]["teacher"]["family"] = "stairs"
        trainer = create_base_trainer(config, 1, "cpu")
        payload = trainer.checkpoint_payload()
        self.assertEqual(payload["observation_schema"]["task_id"], config["task_id"])
        restored, _ = create_base_trainer_from_checkpoint(payload, 1, "cpu")
        self.assertEqual(restored.actor_normalizer.mean.shape, (47,))
        self.assertEqual(tuple(restored.critic_normalizer.mean.shape), (1222,))

    def test_261_critic_statistics_and_cross_schema_resume_are_rejected(self) -> None:
        payload = create_base_trainer(depth_config(), 1, "cpu").checkpoint_payload()
        payload["critic_normalizer"]["mean"] = torch.zeros(261)
        with self.assertRaisesRegex(ValueError, "critic_normalizer statistics"):
            create_base_trainer_from_checkpoint(payload, 1, "cpu")
        payload = create_base_trainer(depth_config(), 1, "cpu").checkpoint_payload()
        payload["resolved_config"]["contract"]["observation_schema_version"] = 1
        with self.assertRaises(ValueError):
            create_base_trainer_from_checkpoint(payload, 1, "cpu")

    def test_wrong_shape_delay_mount_task_schema_and_flat_version_fail(self) -> None:
        payload = create_base_trainer(depth_config(), 1, "cpu").checkpoint_payload()
        cases = (
            ("resolved_config.contract.camera_shape", [1, 57, 87]),
            ("resolved_config.perception.latency_steps", 6),
            ("resolved_config.perception.pos", [0.35, 0.0, 0.11]),
            ("resolved_config.task_id", "state-student"),
            ("observation_schema.task_id", "state-student"),
            ("score_architecture.depth_encoder.latent_dim", 32),
            ("format_version", 4),
        )
        for path, value in cases:
            malformed = copy.deepcopy(payload)
            target = malformed
            for part in path.split(".")[:-1]:
                target = target[part]
            target[path.split(".")[-1]] = value
            with self.assertRaises(ValueError):
                create_base_trainer_from_checkpoint(malformed, 1, "cpu")


class DepthResumeTests(unittest.TestCase):
    def _fill(self, trainer):
        for step in range(trainer.storage.rollout_steps):
            raw = torch.zeros((2, 5093))
            raw[:, :47] = step / 10
            raw[:, 47:] = 0.2 + step / 20
            critic_raw = torch.full((2, 1222), step / 10)
            actor, critic = trainer.normalize_collection(raw, critic_raw)
            next_actor, next_critic = trainer.normalize_collection(
                raw + 0.01, critic_raw.clone()
            )
            trainer.add_transition(
                actor,
                critic,
                next_actor,
                next_critic,
                torch.zeros(2, 12),
                torch.ones(2),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2),
                torch.zeros(2),
                torch.zeros(2, dtype=torch.long),
            )

    def test_seeded_resume_matches_next_update_and_action(self):
        torch.manual_seed(31)
        config = depth_config(0.0)
        source = create_base_trainer(config, 2, "cpu")
        source.normalize_collection(torch.ones((2, 5093)), torch.ones((2, 1222)))
        payload = source.checkpoint_payload()
        self.assertEqual(payload["storage"], {"cursor": 0})
        baseline, _ = create_base_trainer_from_checkpoint(
            payload, 2, "cpu", restore_rng=True, load_training_state=True
        )
        self.assertTrue(
            torch.equal(source.actor_normalizer.mean, baseline.actor_normalizer.mean)
        )
        self._fill(baseline)
        baseline.update()
        resumed, _ = create_base_trainer_from_checkpoint(
            payload, 2, "cpu", restore_rng=True, load_training_state=True
        )
        self._fill(resumed)
        resumed.update()
        for name in (
            "actor",
            "reference_actor",
            "critic",
            "actor_normalizer",
            "critic_normalizer",
        ):
            left, right = (
                getattr(baseline, name).state_dict(),
                getattr(resumed, name).state_dict(),
            )
            self.assertEqual(left.keys(), right.keys())
            self.assertTrue(
                all(torch.equal(left[key], right[key]) for key in left), name
            )
        obs = torch.zeros((2, 5093))
        generator = torch.Generator().manual_seed(7)
        baseline_action = baseline.actor.sample(obs, generator=generator)
        generator.manual_seed(7)
        self.assertTrue(
            torch.equal(baseline_action, resumed.actor.sample(obs, generator=generator))
        )

    def test_large_rollout_checkpoint_contains_no_image_rows(self):
        config = depth_config(0.0)
        config["training"]["rollout_steps"] = 128
        payload = create_base_trainer(config, 2, "cpu").checkpoint_payload()
        self.assertEqual(payload["storage"], {"cursor": 0})

    def test_completion_gate_rejects_depth_architecture_mismatch(self):
        config = depth_config(0.0)
        config["training"].update(
            total_transitions=4, evaluation_interval_transitions=0
        )
        payload = create_base_trainer(config, 2, "cpu").checkpoint_payload(
            {"task_id": config["task_id"]}
        )
        payload["score_architecture"]["depth_encoder"]["latent_dim"] = 32
        runner = SimpleNamespace(
            trainer=SimpleNamespace(global_transitions=4, iteration=1),
            _stop_requested=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final = root / "model_final.pt"
            save_checkpoint(final, payload)
            with self.assertRaises(SystemExit):
                enforce_complete_run(
                    root,
                    config,
                    runner,
                    final,
                    stop_requested=False,
                    target_transitions=4,
                    expected_iterations=1,
                    task=config["task_id"],
                    profile=config["algorithm_profile"],
                    seed=0,
                    algorithm="ctrudi",
                    wandb_run_id=None,
                    wandb_project="test",
                    resolved_config_sha256=None,
                )
            self.assertFalse((root / "run_complete.json").exists())

    def test_reusable_final_requires_v5_depth_identity(self):
        from scaldp.runs.runner import CTrudiMjlabRunner

        for version, should_reuse in ((5, True), (4, False)):
            with (
                self.subTest(version=version),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                config = depth_config(0.0)
                trainer = create_base_trainer(config, 2, "cpu")
                payload = trainer.checkpoint_payload({"task_id": config["task_id"]})
                payload["format_version"] = version
                save_numbered_checkpoint(root / "model_0.pt", payload)
                runner = object.__new__(CTrudiMjlabRunner)
                runner.log_dir, runner.config, runner.trainer = root, config, trainer
                runner._stop_requested = True
                runner.close = lambda: None
                runner.save = lambda: self.fail("invalid depth checkpoint was reused")
                if should_reuse:
                    self.assertEqual(runner.train(), root / "model_0.pt")
                else:
                    with self.assertRaises(AssertionError):
                        runner.train()
