import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scaldp.runs.depth_witness import FLAG, TASK, write_initial_encoder


class EncoderSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name).resolve()
        self.encoder = torch.nn.Conv2d(1, 2, 3)

    def test_snapshot_is_cpu_clone_and_does_not_mutate_rng_or_gradients(self):
        before = {
            key: value.detach().clone()
            for key, value in self.encoder.state_dict().items()
        }
        self.encoder.weight.grad = torch.ones_like(self.encoder.weight)
        gradient, rng = self.encoder.weight.grad.clone(), torch.random.get_rng_state()
        with patch.dict(os.environ, {FLAG: "1"}):
            path = write_initial_encoder(
                task_id=TASK, encoder=self.encoder, run_dir=self.directory
            )
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(set(saved), set(before))
        self.assertTrue(
            all(
                value.device.type == "cpu" and torch.equal(value, before[key])
                for key, value in saved.items()
            )
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertTrue(torch.equal(self.encoder.weight.grad, gradient))
        with torch.no_grad():
            self.encoder.weight.add_(1)
        self.assertTrue(
            torch.equal(torch.load(path, weights_only=True)["weight"], before["weight"])
        )
        with patch.dict(os.environ, {FLAG: "1"}), self.assertRaises(FileExistsError):
            write_initial_encoder(
                task_id=TASK, encoder=self.encoder, run_dir=self.directory
            )

    def test_stairs_depth_task_writes_initial_encoder(self):
        with patch.dict(os.environ, {FLAG: "1"}):
            path = write_initial_encoder(
                task_id="Unitree-Go2-Stairs-G1Cmd-Depth",
                encoder=self.encoder,
                run_dir=self.directory,
            )
        self.assertTrue(path.is_file())

    def test_disabled_dry_run_bad_flag_and_invalid_identity(self):
        self.assertIsNone(
            write_initial_encoder(task_id=None, encoder=None, run_dir="relative")
        )
        with patch.dict(os.environ, {FLAG: "1"}):
            self.assertIsNone(
                write_initial_encoder(
                    task_id=TASK,
                    encoder=self.encoder,
                    run_dir=self.directory,
                    dry_run=True,
                )
            )
            for task, run_dir in (("other", self.directory), (TASK, Path("relative"))):
                with self.assertRaises(ValueError):
                    write_initial_encoder(
                        task_id=task, encoder=self.encoder, run_dir=run_dir
                    )
        with patch.dict(os.environ, {FLAG: "true"}), self.assertRaises(ValueError):
            write_initial_encoder(
                task_id=TASK, encoder=self.encoder, run_dir=self.directory
            )
        self.assertFalse((self.directory / "depth_encoder_init.pt").exists())


class ProducerCallSiteTests(unittest.TestCase):
    def test_ppo_writes_before_inherited_learning(self):
        import copy

        from mjlab.rl.runner import MjlabOnPolicyRunner
        from mjlab.tasks.registry import load_rl_cfg
        from rsl_rl.models import CNNModel
        from tensordict import TensorDict
        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner

        cfg = load_rl_cfg(TASK)
        obs = TensorDict(
            {
                "actor": torch.randn(2, 47),
                "camera": torch.zeros(2, 1, 58, 87),
                "critic": torch.randn(2, 261),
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
        self.assertIsInstance(actor.cnns, torch.nn.ModuleDict)
        self.assertIn("camera", actor.cnns)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {FLAG: "1"}),
            patch("os.getcwd", return_value=directory),
        ):
            runner = object.__new__(VelocityOnPolicyRunner)
            runner.cfg = {
                "obs_groups": {"actor": ("actor", "camera"), "critic": ("critic",)}
            }
            runner.alg = SimpleNamespace(get_policy=lambda: actor)
            run_dir = Path(
                "logs/rsl_rl/go2_depth_velocity/go2.g1cmd.smoke.ppo-mixed-uniformnoise-s0-job42-0"
            )
            runner._metrics_mirror_path = run_dir / "metrics.jsonl"

            def inherited_learn(*args, **kwargs):
                self.assertTrue((Path(directory) / run_dir).is_dir())
                self.assertTrue((Path(directory) / run_dir).is_absolute())
                self.assertTrue(
                    (Path(directory) / run_dir / "depth_encoder_init.pt").is_file()
                )
                return "learned"

            with patch.object(
                MjlabOnPolicyRunner, "learn", side_effect=inherited_learn
            ) as learn:
                self.assertEqual(runner.learn(2), "learned")
            learn.assert_called_once_with(2)
            saved = torch.load(
                Path(directory) / run_dir / "depth_encoder_init.pt", weights_only=True
            )
            self.assertEqual(set(saved), set(actor.cnns["camera"].state_dict()))
            self.assertTrue(
                all(
                    torch.equal(saved[key], value)
                    for key, value in actor.cnns["camera"].state_dict().items()
                )
            )

    def test_ppo_reports_missing_camera_encoder_explicitly(self):
        from mjlab.rl.runner import MjlabOnPolicyRunner
        from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner

        runner = object.__new__(VelocityOnPolicyRunner)
        runner.cfg = {
            "obs_groups": {"actor": ("actor", "camera"), "critic": ("critic",)}
        }
        runner.alg = SimpleNamespace(
            get_policy=lambda: SimpleNamespace(cnns=torch.nn.ModuleDict())
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {FLAG: "1"}),
            patch.object(MjlabOnPolicyRunner, "learn"),
        ):
            runner._metrics_mirror_path = Path(directory) / "metrics.jsonl"
            with self.assertRaisesRegex(
                KeyError, "Go2 depth PPO policy is missing the 'camera' CNN encoder"
            ):
                runner.learn(2)

    def test_dagger_and_guided_choose_their_encoder_before_updates(self):
        from scaldp.runs.launch_depth_dagger import save_initial_depth_encoder
        from scaldp.runs.runner import CTrudiMjlabRunner
        from scaldp.policies.interfaces import EncoderWitness

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {FLAG: "1"}),
        ):
            path = Path(directory).resolve()
            dagger_encoder = torch.nn.Conv2d(1, 2, 3)
            save_initial_depth_encoder(
                SimpleNamespace(
                    student=SimpleNamespace(cnns={"camera": dagger_encoder})
                ),
                {"task_id": TASK},
                path,
            )
            self.assertTrue(
                torch.equal(
                    torch.load(path / "depth_encoder_init.pt", weights_only=True)[
                        "weight"
                    ],
                    dagger_encoder.weight,
                )
            )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {FLAG: "1"}),
        ):
            encoder, path = torch.nn.Conv2d(1, 2, 3), Path(directory).resolve()
            runner = object.__new__(CTrudiMjlabRunner)
            runner.config = {
                "task_id": TASK,
                "training": {
                    "total_transitions": 10,
                    "checkpoint_interval_transitions": 5,
                    "evaluation_interval_transitions": 10,
                },
            }
            runner.trainer = SimpleNamespace(
                global_transitions=0,
                iteration=0,
                actor=SimpleNamespace(
                    encoder_witness=lambda: EncoderWitness(
                        tuple(
                            (k, v.detach().cpu().clone())
                            for k, v in encoder.state_dict().items()
                        )
                    )
                ),
            )
            runner.log_dir, runner._stop_requested = path, False
            runner.save = lambda: path / "model_0.pt"
            runner.train(max_iterations=0)
            self.assertTrue(
                torch.equal(
                    torch.load(path / "depth_encoder_init.pt", weights_only=True)[
                        "weight"
                    ],
                    encoder.weight,
                )
            )
