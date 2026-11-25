"""Normalized applied-action metrics and actual preconstruction builder routes."""

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from mjlab.managers.metrics_manager import MetricsManager
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import src.tasks  # noqa: F401
from src.envs.action_metrics import (
    action_abs_mean,
    action_nominal_exceedance,
    action_saturation,
    configure_action_metrics,
)
from scaldp.actions.bounds import resolve_action_bounds
from scaldp.envs.mjlab import build_mjlab_env
from scaldp.runs.environments import build_flat_task_env, build_mixed_family_env

ROOT = Path(__file__).resolve().parents[2]


def fake_env(actions):
    return SimpleNamespace(
        action_manager=SimpleNamespace(action=actions),
        num_envs=actions.shape[0],
        device="cpu",
        scene={},
    )


class StopBuild(Exception):
    pass


class ActionMetricTests(unittest.TestCase):
    def test_abs_and_strict_nominal_per_environment(self):
        env = fake_env(torch.tensor([[1.0, -1.0, 0.0, 2.0], [-1.1, 0.0, 0.0, 0.0]]))
        torch.testing.assert_close(action_abs_mean(env), torch.tensor([1.0, 0.275]))
        torch.testing.assert_close(
            action_nominal_exceedance(env), torch.tensor([0.25, 0.25])
        )

    def test_scalar_and_asymmetric_boundary_tolerance(self):
        for lower, upper in [(-1.0, 1.0), ([-3.0, 0.2], [1.0, 2.2])]:
            low, high = torch.broadcast_tensors(
                torch.tensor(lower, dtype=torch.float64),
                torch.tensor(upper, dtype=torch.float64),
            )
            low, high = low.reshape(-1), high.reshape(-1)
            tol = 0.001 * (high - low) / 2
            actions = torch.stack(
                [
                    low - tol,
                    low,
                    low + tol,
                    low + 1.01 * tol,
                    high - 1.01 * tol,
                    high - tol,
                    high,
                    high + tol,
                ]
            )
            result = action_saturation(fake_env(actions), lower=lower, upper=upper)
            torch.testing.assert_close(
                result, torch.tensor([1, 1, 1, 0, 0, 1, 1, 1], dtype=torch.float64)
            )
            self.assertTrue(torch.isfinite(result).all())

    def test_malformed_support_refused_before_manager(self):
        for lower, upper in [
            (None, 1),
            (0, 0),
            (1, -1),
            (float("nan"), 1),
            (-1, float("inf")),
            ([], []),
            ([[0]], [[1]]),
            ([0, 0], [1, 1, 1]),
        ]:
            with self.subTest(lower=lower, upper=upper), self.assertRaises(ValueError):
                configure_action_metrics(
                    SimpleNamespace(metrics={}), lower=lower, upper=upper
                )
        with self.assertRaises(ValueError):
            action_saturation(fake_env(torch.zeros(2, 3)), lower=[-1, -1], upper=[1, 1])

    def test_real_manager_reset_is_mean_of_episode_step_averages(self):
        cfg = SimpleNamespace(metrics={})
        configure_action_metrics(cfg, lower=-1, upper=1)
        env = fake_env(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
        manager = MetricsManager(cfg.metrics, env)
        # Config and term initialization may validate CPU bounds, never the hot path.
        with (
            patch(
                "src.envs.action_metrics._support",
                side_effect=AssertionError("per-step bounds validation"),
            ),
            patch(
                "torch.isfinite", side_effect=AssertionError("per-step finite guard")
            ),
            patch.object(
                torch.Tensor,
                "__bool__",
                side_effect=AssertionError("tensor host readback"),
            ),
        ):
            manager.compute()
        manager.reset(torch.tensor([0]))  # unequal episode lengths at the next reset
        env.action_manager.action[:] = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
        with (
            patch(
                "src.envs.action_metrics._support",
                side_effect=AssertionError("per-step bounds validation"),
            ),
            patch(
                "torch.isfinite", side_effect=AssertionError("per-step finite guard")
            ),
            patch.object(
                torch.Tensor,
                "__bool__",
                side_effect=AssertionError("tensor host readback"),
            ),
        ):
            manager.compute()
        result = manager.reset(torch.tensor([0, 1]))
        self.assertEqual(float(result["Episode_Metrics/action_abs_mean"]), 0.25)
        self.assertEqual(float(result["Episode_Metrics/action_saturation"]), 0.125)
        self.assertEqual(
            float(result["Episode_Metrics/action_nominal_exceedance"]), 0.125
        )
        self.assertTrue((manager._step_count == 0).all())

    def test_unknown_support_skipped_at_actual_manager_initialization(self):
        cfg = SimpleNamespace(metrics={})
        configure_action_metrics(cfg)
        self.assertIsNone(cfg.metrics["action_saturation"])
        manager = MetricsManager(cfg.metrics, fake_env(torch.zeros(2, 3)))
        manager.compute()
        self.assertNotIn("action_saturation", manager.active_terms)
        self.assertNotIn("Episode_Metrics/action_saturation", manager.reset())

    def test_real_ant_g1_go2_config_defaults(self):
        for task in ("Ant-Flat", "Unitree-G1-Rough", "Unitree-Go2-Rough"):
            cfg = load_env_cfg(task)
            self.assertIs(cfg.metrics["action_abs_mean"].func, action_abs_mean)
            self.assertIs(
                cfg.metrics["action_nominal_exceedance"].func, action_nominal_exceedance
            )
            if task == "Ant-Flat":
                self.assertEqual(
                    cfg.metrics["action_saturation"].params,
                    {"lower": -1.0, "upper": 1.0},
                )
            else:
                self.assertIsNone(cfg.metrics["action_saturation"])


class PrebuildSupportTests(unittest.TestCase):
    def test_student_launcher_passes_actual_support_for_mixed_and_flat(self):
        import scaldp.runs.launch_action_matching as launcher

        for name, flat in [
            ("action_matching_student.yaml", False),
            ("action_matching_ant_flat.yaml", True),
        ]:
            with self.subTest(config=name), tempfile.TemporaryDirectory() as directory:
                # These builder tests continue a historical fixture through the
                # real preflight gate; managed-launch admission has its own suite.
                checkpoint = Path(directory) / "model_0.pt"
                torch.save({"resolved_config": {}}, checkpoint)
                argv = [
                    "student",
                    "--config",
                    str(ROOT / "configs/trudi" / name),
                    "--run-dir",
                    directory,
                    "--device",
                    "cpu",
                    "--action-bounds",
                    "2.5",
                    "--resume",
                    str(checkpoint),
                    "--legacy-eval-resume",
                ]
                if flat:
                    argv += ["--teacher", str(Path(directory) / "teacher.pt")]
                captured = []

                def build(builder, *args, **kwargs):
                    captured.append(kwargs)
                    if flat:
                        self.assertIs(builder, launcher.build_flat_task_env)
                        self.assertEqual(
                            kwargs["trudi_config"]["diffusion"]["action_bounds"], 2.5
                        )
                    else:
                        self.assertIs(builder, launcher.build_mixed_family_env)
                        self.assertEqual(kwargs["action_support"].c, (2.5,) * 29)
                    raise StopBuild

                identity = {
                    "checkpoint": checkpoint,
                    "identity": {},
                    "start_transitions": 0,
                    "start_iterations": 0,
                }
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(launcher, "prepare_run", return_value=identity),
                    patch.object(launcher, "persist_run"),
                    patch.object(launcher, "start_leg"),
                    patch.object(launcher, "build_training_env", side_effect=build),
                    patch.object(launcher, "finish_leg", side_effect=StopBuild),
                    self.assertRaises(StopBuild),
                ):
                    launcher.main()
                self.assertEqual(len(captured), 1)

    def test_base_trudi_identity_scalar_and_perjoint_before_constructor(self):
        for bounds in (None, 2.0, {"b": [0.2] * 8, "c": [1.0, 2.0] * 4}):
            cfg = {"diffusion": {"action_bounds": bounds}}
            support = resolve_action_bounds(bounds, 8)

            def construct(config, **kwargs):
                self.assertEqual(
                    config.metrics["action_saturation"].params,
                    {"lower": list(support.lower), "upper": list(support.upper)},
                )
                raise StopBuild

            with (
                patch("mjlab.envs.ManagerBasedRlEnv", side_effect=construct),
                self.assertRaises(StopBuild),
            ):
                build_mjlab_env("Ant-Flat", 2, "cpu", 0, trudi_config=cfg)

    def test_mixed_support_composes_with_existing_callback(self):
        support = resolve_action_bounds(
            {"b": [0.1] * 29, "c": [1.0, 2.0, 3.0] * 9 + [1.0, 2.0]}, 29
        )
        seen = []

        def callback(config):
            config.viewer.width = 987
            seen.append("callback")

        def construct(config, **kwargs):
            self.assertEqual(seen, ["callback"])
            self.assertEqual(config.viewer.width, 987)
            self.assertEqual(
                config.metrics["action_saturation"].params["upper"], list(support.upper)
            )
            raise StopBuild

        with (
            patch("mjlab.envs.ManagerBasedRlEnv", side_effect=construct),
            self.assertRaises(StopBuild),
        ):
            build_mixed_family_env(
                2, "cpu", 0, action_support=support, configure_env_cfg=callback
            )

    def test_flat_forwards_actual_config_to_base_builder(self):
        cfg = {"diffusion": {"action_bounds": 2.5}}

        def construct(config, **kwargs):
            self.assertEqual(
                config.metrics["action_saturation"].params["upper"], [2.5] * 8
            )
            raise StopBuild

        with (
            patch("mjlab.envs.ManagerBasedRlEnv", side_effect=construct),
            self.assertRaises(StopBuild),
        ):
            build_flat_task_env(
                2,
                "cpu",
                0,
                task_id="Ant-Flat",
                family="ant",
                expected_contract=(48, 48, 8),
                expected_step_dt=1 / 60,
                trudi_config=cfg,
            )

    def test_actual_fork_launcher_resolves_clip_before_construction(self):
        spec = importlib.util.spec_from_file_location(
            "action_metrics_fork_train", ROOT / "unitree_rl_mjlab/scripts/train.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        for task, clip in [
            ("Ant-Flat", None),
            ("Ant-Flat", 2.0),
            ("Unitree-G1-Rough", None),
            ("Unitree-Go2-Rough", 0.5),
        ]:
            with (
                self.subTest(task=task, clip=clip),
                tempfile.TemporaryDirectory() as directory,
            ):
                checkpoint = Path(directory) / "model_0.pt"
                torch.save({"resolved_config": {}}, checkpoint)
                cfg = module.TrainConfig(
                    env=load_env_cfg(task),
                    agent=load_rl_cfg(task),
                    legacy_eval_resume=True,
                )
                cfg.agent.resume = True
                cfg.agent.clip_actions = clip

                def construct(*args, **kwargs):
                    term = kwargs["cfg"].metrics["action_saturation"]
                    if clip is None and task != "Ant-Flat":
                        self.assertIsNone(term)
                    else:
                        bound = 1.0 if clip is None else clip
                        self.assertEqual(term.params, {"lower": -bound, "upper": bound})
                    raise StopBuild

                with (
                    patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}),
                    patch.object(module, "configure_torch_backends"),
                    patch.object(module, "ManagerBasedRlEnv", side_effect=construct),
                    self.assertRaises(StopBuild),
                ):
                    module.run_train(task, cfg, Path(directory))


if __name__ == "__main__":
    unittest.main()
