"""P9 lifted two hard-coded checks in MjlabAdapter into parameters.

The checks were `(285, 300, 29)` and `step_dt == 0.02`, which is G1 and only G1, so
`trudi/runs/runner.py` could never be pointed at a second mjlab task. Ant-Flat is
`(48, 48, 8)` at 60 Hz and failed both. What must not change is what every existing
caller gets: these tests pin the defaults to G1 and pin the failure mode to loud.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scaldp.envs.mjlab import (
    E3_TWIST_SNAPSHOT_KEY,
    G1_CONTRACT,
    G1_STEP_DT,
    _resolved_evaluation_metadata,
    MjlabAdapter,
)
from scaldp.runs.runner import CTrudiMjlabRunner
from scaldp.training_eval.common import _evaluation_max_episode_steps
from scaldp.tasks import get_task_spec


ROOT = Path(__file__).resolve().parents[2]


def fake_env(
    actor_dim: int, critic_dim: int, action_dim: int, step_dt: float, num_envs: int = 4
):
    """The smallest object MjlabAdapter.__init__ actually touches."""
    observation = {
        "actor": torch.zeros(num_envs, actor_dim),
        "critic": torch.zeros(num_envs, critic_dim),
    }
    return SimpleNamespace(
        device="cpu",
        num_envs=num_envs,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
        action_manager=SimpleNamespace(total_action_dim=action_dim),
        step_dt=step_dt,
        reset=lambda: (observation, {}),
    )


class DefaultsAreG1Tests(unittest.TestCase):
    def test_the_named_constants_are_the_values_that_were_hard_coded(self):
        self.assertEqual(G1_CONTRACT, (285, 300, 29))
        self.assertEqual(G1_STEP_DT, 0.02)

    def test_a_caller_that_names_nothing_still_gets_g1(self):
        adapter = MjlabAdapter(fake_env(285, 300, 29, 0.02), "Unitree-G1-Stairs")
        self.assertEqual(adapter.task_id, "Unitree-G1-Stairs")

    def test_a_non_g1_contract_is_still_rejected_by_default(self):
        # The default is the task's registry row now (H-E27 Phase B), so the P9
        # blocker -- Ant-Flat refused through an un-parameterised call -- is gone
        # on purpose: the registry says Ant-Flat is (48, 48, 8) at 60 Hz and an
        # Ant env passes with nothing named. The fact this test protected is
        # asserted through the registry: an un-parameterised call is still loud
        # the moment the env contradicts its task's row, from either side.
        adapter = MjlabAdapter(fake_env(48, 48, 8, 1 / 60), "Ant-Flat")
        self.assertEqual(adapter.task_id, "Ant-Flat")
        with self.assertRaises(ValueError) as raised:
            MjlabAdapter(fake_env(285, 300, 29, 0.02), "Ant-Flat")
        self.assertIn("(48, 48, 8)", str(raised.exception))
        with self.assertRaises(ValueError) as raised:
            MjlabAdapter(fake_env(48, 48, 8, 1 / 60), "Unitree-G1-Stairs")
        self.assertIn("(48, 48, 8)", str(raised.exception))

    def test_a_non_g1_rate_is_still_rejected_by_default(self):
        with self.assertRaises(ValueError) as raised:
            MjlabAdapter(fake_env(285, 300, 29, 1 / 60), "Unitree-G1-Stairs")
        self.assertIn("step_dt", str(raised.exception))


class NamedContractTests(unittest.TestCase):
    def test_ant_passes_once_it_states_its_own_contract(self):
        adapter = MjlabAdapter(
            fake_env(48, 48, 8, 1 / 60),
            "Ant-Flat",
            expected=(48, 48, 8),
            expected_step_dt=1 / 60,
        )
        self.assertEqual(adapter.num_envs, 4)

    def test_the_check_is_relaxed_not_removed(self):
        # Naming a contract must not become a way to accept anything: a task that
        # disagrees with the contract it declared is still an error.
        with self.assertRaises(ValueError):
            MjlabAdapter(
                fake_env(48, 48, 8, 1 / 60),
                "Ant-Flat",
                expected=(285, 300, 29),
                expected_step_dt=1 / 60,
            )
        with self.assertRaises(ValueError):
            MjlabAdapter(
                fake_env(48, 48, 8, 1 / 60),
                "Ant-Flat",
                expected=(48, 48, 8),
                expected_step_dt=0.02,
            )

    def test_the_rate_message_reports_the_expected_frequency(self):
        with self.assertRaises(ValueError) as raised:
            MjlabAdapter(
                fake_env(48, 48, 8, 0.02),
                "Ant-Flat",
                expected=(48, 48, 8),
                expected_step_dt=1 / 60,
            )
        self.assertIn("60 Hz", str(raised.exception))


class RunnerEvaluationConfigTests(unittest.TestCase):
    @staticmethod
    def _config() -> dict:
        return {
            "task_id": "Unitree-G1-Stairs",
            "evaluation": {"terrain_seed": 0, "command_seed": 0, "sampler": "ode"},
        }

    @staticmethod
    def _env(num_envs: int = 1):
        observations = (torch.zeros(num_envs, 285), torch.zeros(num_envs, 300))
        return SimpleNamespace(
            device="cpu",
            num_envs=num_envs,
            reset=lambda: observations,
        )

    @staticmethod
    def _trainer():
        return SimpleNamespace(
            normalize_collection=lambda actor, critic: (actor, critic),
        )

    def test_100m_identity_overlays_explicitly_request_both_bridges(self) -> None:
        import yaml

        expected = ["play_headline", "training_bridge"]
        for family in ("stairs", "slopes", "rough", "waves"):
            with self.subTest(family=family):
                path = (
                    ROOT
                    / f"configs/campaigns/2026-09-01-base100m-identity-{family}.yaml"
                )
                overlay = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(overlay["evaluation"]["conditions"], expected)

    def _stub_runner(self, *, play: bool | None = None) -> CTrudiMjlabRunner:
        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = self._config()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        runner.log_dir = Path(temporary.name)
        runner.logger = SimpleNamespace(run_id=None)
        runner.trainer = SimpleNamespace(global_transitions=0)
        if play is not None:
            runner._eval_play_env = play
        return runner

    def test_runner_init_defaults_evaluation_to_the_play_config(self) -> None:
        with (
            TemporaryDirectory() as directory,
            patch(
                "scaldp.runs.runner.create_base_trainer", return_value=self._trainer()
            ),
        ):
            runner = CTrudiMjlabRunner(
                self._env(), self._config(), Path(directory), ROOT
            )

        self.assertTrue(runner._eval_play_env)
        self.assertFalse(runner._double_normalizer_update)

    def test_ant_flat_runner_can_use_play_without_terrain_fixing(self) -> None:
        adapter = MjlabAdapter(
            fake_env(48, 48, 8, 1 / 60),
            "Ant-Flat",
            expected=(48, 48, 8),
            expected_step_dt=1 / 60,
        )
        with (
            TemporaryDirectory() as directory,
            patch(
                "scaldp.runs.runner.create_base_trainer", return_value=self._trainer()
            ),
        ):
            runner = CTrudiMjlabRunner(
                adapter,
                self._config(),
                Path(directory),
                ROOT,
                expected_contract=(48, 48, 8),
                expected_step_dt=1 / 60,
                twist_metrics=False,
                fix_evaluation_terrain=False,
                eval_play_env=True,
            )

        self.assertTrue(runner._eval_play_env)
        self.assertFalse(runner._fix_evaluation_terrain)

    def test_ant_flat_overlay_runner_evaluates_with_the_monitoring_machinery_off(
        self,
    ) -> None:
        """The shipped ant_flat.yaml through the real trainer path: the runner
        constructs on the Ant contract, the flat-safe flags stay off, the stratified
        and bridged machinery never arms, and evaluate() runs end-to-end on a fake
        play env without a twist snapshot."""
        import yaml

        from scaldp.config import load_config
        from scaldp.training_eval.common import _requested_evaluation_conditions

        config = load_config(ROOT / "configs/trudi/ant_flat.yaml")
        config["evaluation"]["terrain_seed"] = 0
        config["evaluation"]["command_seed"] = 0
        self.assertEqual(_requested_evaluation_conditions(config), ())
        self.assertFalse(config["monitor_current"]["enabled"])

        class EvaluationEnv:
            def reset(self):
                return torch.zeros(1, 48), torch.zeros(1, 48)

            def step(self, action):
                self.action = action
                return (
                    torch.zeros(1, 48),
                    torch.zeros(1, 48),
                    torch.tensor([1.5]),
                    torch.ones(1, dtype=torch.bool),
                    torch.zeros(1, dtype=torch.bool),
                    {},
                )

            def close(self):
                pass

        adapter = MjlabAdapter(
            fake_env(48, 48, 8, 1 / 60, num_envs=1),
            "Ant-Flat",
            expected=(48, 48, 8),
            expected_step_dt=1 / 60,
        )
        with (
            TemporaryDirectory() as directory,
            patch(
                "scaldp.runs.runner.create_base_trainer", return_value=self._trainer()
            ),
        ):
            runner = CTrudiMjlabRunner(
                adapter,
                config,
                Path(directory),
                ROOT,
                expected_contract=(48, 48, 8),
                expected_step_dt=1 / 60,
                twist_metrics=False,
                fix_evaluation_terrain=False,
                eval_play_env=True,
            )

        self.assertFalse(runner._twist_metrics)
        self.assertFalse(runner._fix_evaluation_terrain)
        self.assertEqual(runner._expected_contract, (48, 48, 8))
        self.assertEqual(runner._expected_step_dt, 1 / 60)
        self.assertFalse(hasattr(runner, "_stratified_rows_checked"))
        runner.trainer = SimpleNamespace(
            global_transitions=0,
            actor=SimpleNamespace(
                sample=lambda observation, sampler, generator: torch.zeros(1, 8)
            ),
            actor_normalizer=lambda observation: observation,
        )
        eval_env = EvaluationEnv()
        with (
            TemporaryDirectory() as directory,
            patch("scaldp.envs.mjlab.build_mjlab_env", return_value=eval_env) as build,
        ):
            runner.log_dir = Path(directory)
            report = runner.evaluate(1)

        kwargs = build.call_args.kwargs
        self.assertTrue(kwargs["play"])
        self.assertIsNone(kwargs["curriculum"])
        self.assertFalse(kwargs["capture_twist_snapshot"])
        self.assertEqual(kwargs["expected_contract"], (48, 48, 8))
        self.assertEqual(kwargs["expected_step_dt"], 1 / 60)
        self.assertEqual(eval_env.action.shape, (1, 8))
        self.assertEqual(report["return_mean"], 1.5)
        # twist_metrics off: every metric derived from the E3 snapshot is a named
        # None, never a zero dressed up as a measurement.
        self.assertIsNone(report["fall_rate"])
        self.assertIsNone(report["velocity_tracking_error_mean"])
        self.assertIsNone(report["velocity_tracking_error_yaw_mean"])

    def test_stub_built_runner_keeps_the_training_config_fallback(self) -> None:
        runner = self._stub_runner()

        report = runner.evaluate(0)

        self.assertEqual(report["evaluation_config"], "training")

    def test_evaluation_horizon_must_be_a_positive_integer(self) -> None:
        config = self._config()
        self.assertEqual(_evaluation_max_episode_steps({}), 1000)
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value):
                config["evaluation"]["max_episode_steps"] = value
                with self.assertRaisesRegex(ValueError, "max_episode_steps"):
                    _evaluation_max_episode_steps(config)
        for value in (None, [], "invalid"):
            with self.subTest(evaluation=value):
                with self.assertRaisesRegex(ValueError, "evaluation must be a mapping"):
                    _evaluation_max_episode_steps({"evaluation": value})

    def test_evaluation_logs_play_and_training_config_values_without_a_campaign(
        self,
    ) -> None:
        play_report = self._stub_runner(play=True).evaluate(0)
        training_report = self._stub_runner(play=False).evaluate(0)

        self.assertEqual(play_report["evaluation_config"], "play")
        self.assertEqual(training_report["evaluation_config"], "training")

    def test_init_runner_passes_play_true_to_the_mjlab_builder(self) -> None:
        class EvaluationEnv:
            def reset(self):
                return torch.zeros(1, 285), torch.zeros(1, 300)

            def step(self, action):
                return (
                    torch.zeros(1, 285),
                    torch.zeros(1, 300),
                    torch.zeros(1),
                    torch.ones(1, dtype=torch.bool),
                    torch.zeros(1, dtype=torch.bool),
                    {},
                )

            def close(self):
                pass

        runner = self._stub_runner(play=True)
        runner._twist_metrics = False
        runner.trainer.actor = SimpleNamespace(
            sample=lambda observation, sampler, generator: torch.zeros(1, 1)
        )
        runner.trainer.actor_normalizer = lambda observation: observation

        with (
            TemporaryDirectory() as directory,
            patch(
                "scaldp.envs.mjlab.build_mjlab_env", return_value=EvaluationEnv()
            ) as build,
        ):
            runner.log_dir = Path(directory)
            runner.evaluate(1)

        self.assertTrue(build.call_args.kwargs["play"])
        self.assertNotIn("evaluation_profile", build.call_args.kwargs)

    def test_explicit_both_config_evaluation_builds_both_and_namespaces_results(
        self,
    ) -> None:
        class EvaluationEnv:
            def __init__(self, reward: float):
                self.reward = reward

            def reset(self):
                return torch.zeros(1, 285), torch.zeros(1, 300)

            def step(self, action):
                return (
                    torch.zeros(1, 285),
                    torch.zeros(1, 300),
                    torch.tensor([self.reward]),
                    torch.ones(1, dtype=torch.bool),
                    torch.zeros(1, dtype=torch.bool),
                    {},
                )

            def close(self):
                pass

        runner = self._stub_runner(play=True)
        runner._twist_metrics = False
        runner.trainer.actor = SimpleNamespace(
            sample=lambda observation, sampler, generator: torch.zeros(1, 1)
        )
        runner.trainer.actor_normalizer = lambda observation: observation

        with (
            TemporaryDirectory() as directory,
            patch(
                "scaldp.envs.mjlab.build_mjlab_env",
                side_effect=[EvaluationEnv(3.0), EvaluationEnv(7.0)],
            ) as build,
        ):
            runner.log_dir = Path(directory)
            report = runner.evaluate(1, both_configs=True)

        self.assertEqual(build.call_count, 2)
        self.assertEqual(
            [call.kwargs["play"] for call in build.call_args_list],
            [True, False],
        )
        self.assertEqual(report["play/return_mean"], 3.0)
        self.assertEqual(report["training/return_mean"], 7.0)
        self.assertEqual(report["play/evaluation_config"], "play")
        self.assertEqual(report["training/evaluation_config"], "training")

    def test_configured_bridges_run_at_each_requested_cadence_with_exact_namespaces(
        self,
    ) -> None:
        class EvaluationEnv:
            def __init__(self, reward: float):
                self.reward = reward

            def reset(self):
                return torch.zeros(1, 285), torch.zeros(1, 300)

            def step(self, action):
                del action
                return (
                    torch.zeros(1, 285),
                    torch.zeros(1, 300),
                    torch.tensor([self.reward]),
                    torch.ones(1, dtype=torch.bool),
                    torch.zeros(1, dtype=torch.bool),
                    {},
                )

            def close(self):
                pass

        runner = self._stub_runner(play=True)
        runner.config["evaluation"]["conditions"] = ["play_headline", "training_bridge"]
        runner.config["evaluation"]["max_episode_steps"] = 1000
        runner._twist_metrics = False
        runner.trainer.actor = SimpleNamespace(
            sample=lambda observation, sampler, generator: torch.zeros(1, 1)
        )
        runner.trainer.actor_normalizer = lambda observation: observation
        with (
            TemporaryDirectory() as directory,
            patch(
                "scaldp.envs.mjlab.build_mjlab_env",
                side_effect=[
                    EvaluationEnv(3.0),
                    EvaluationEnv(7.0),
                    EvaluationEnv(11.0),
                    EvaluationEnv(13.0),
                ],
            ) as build,
        ):
            runner.log_dir = Path(directory)
            first = runner.evaluate(1)
            second = runner.evaluate(1)

        self.assertEqual(build.call_count, 4)
        self.assertEqual(
            [call.kwargs["evaluation_profile"] for call in build.call_args_list],
            ["play_headline", "training_bridge"] * 2,
        )
        self.assertEqual(first["play_headline/return_mean"], 3.0)
        self.assertEqual(first["training_bridge/return_mean"], 7.0)
        self.assertEqual(second["play_headline/return_mean"], 11.0)
        self.assertEqual(second["training_bridge/return_mean"], 13.0)
        self.assertEqual(first["play_headline/max_episode_steps"], 1000)
        self.assertEqual(first["training_bridge/max_episode_steps"], 1000)
        self.assertTrue(
            all(
                key.startswith(("play_headline/", "training_bridge/"))
                for key in first
                if "/" in key
            )
        )

    def test_bridge_namespaces_emit_once_without_flat_keys(self) -> None:
        """V2 emits each condition once under the registry short name."""
        calls = []
        notes = []
        runner = self._stub_runner()
        runner.logger = SimpleNamespace(
            log=lambda report, prefix, step: calls.append((report, prefix, step)),
            note=lambda name, payload: notes.append((name, dict(payload))),
        )
        gate = {
            "episodes": 4,
            "transitions": 42,
            "return_mean": 1.0,
            "return_std": 0.2,
            "episode_length_mean": 500.0,
            "terminated_fraction": 0.0,
            "velocity_tracking_error_mean": None,
            "velocity_tracking_error_yaw_mean": None,
            "fall_rate": None,
        }
        metadata = {
            "sampler": "ode",
            "grid_shape": [5, 5],
            "difficulty_range": [0.0, 1.0],
        }
        report = {"episodes": 4, "evaluation_config": "bridged"}
        for prefix in ("play_headline", "training_bridge"):
            for key, value in gate.items():
                report[f"{prefix}/{key}"] = value
            report[f"{prefix}/condition_metadata"] = dict(metadata)
        runner._log_evaluation_report(report)

        self.assertEqual(len(calls), 2)
        self.assertEqual({call[1] for call in calls}, {"eval/play", "eval/bridge"})
        for prefix, namespace in (
            ("play_headline", "play"),
            ("training_bridge", "bridge"),
        ):
            emitted = next(call for call in calls if call[1] == f"eval/{namespace}")
            self.assertEqual(emitted[2], runner.trainer.global_transitions)
            self.assertEqual(emitted[0]["return_mean"], report[f"{prefix}/return_mean"])
            self.assertEqual(emitted[0]["episodes"], 4)
        self.assertEqual(
            sorted(name for name, _payload in notes),
            ["evaluation_conditions/bridge", "evaluation_conditions/play"],
        )
        self.assertEqual(notes[0][1]["sampler"], "ode")

    def test_bridged_sub_report_missing_a_gate_field_fails_loudly(self) -> None:
        runner = self._stub_runner()
        runner.logger = SimpleNamespace(log=lambda report, prefix, step: None)
        with self.assertRaisesRegex(RuntimeError, "gate field"):
            runner._log_evaluation_report({"play_headline/return_mean": 1.0})

    def test_bridged_reports_resolve_unoise_lateral_and_training_bridge_metadata(
        self,
    ) -> None:
        class Noise:
            n_min = -0.1
            n_max = 0.1

        def config(grid: tuple[int, int]):
            generator = SimpleNamespace(curriculum=False, difficulty_range=(0.0, 1.0))
            terrain = SimpleNamespace(terrain_generator=generator)
            group = SimpleNamespace(
                enable_corruption=True,
                terms={"height_scan": SimpleNamespace(noise=Noise())},
            )
            return (
                SimpleNamespace(
                    observations={"actor": group},
                    commands={
                        "twist": SimpleNamespace(
                            ranges=SimpleNamespace(lin_vel_y=(0.0, 0.0))
                        )
                    },
                    scene=SimpleNamespace(terrain=terrain),
                    episode_length_s=20.0,
                ),
                terrain,
                grid,
            )

        for profile, grid in (("play_headline", (5, 5)), ("training_bridge", (10, 20))):
            with self.subTest(profile=profile):
                resolved, terrain, expected = config(grid)
                env = SimpleNamespace(
                    cfg=resolved,
                    scene=SimpleNamespace(
                        terrain=SimpleNamespace(
                            terrain_origins=SimpleNamespace(shape=grid)
                        )
                    ),
                    step_dt=0.02,
                )
                # The metadata source is the task's registry row (H-E27 Phase C);
                # this pins the G1 facts through the row instead of literals.
                metadata = _resolved_evaluation_metadata(
                    env,
                    profile,
                    spec=get_task_spec("Unitree-G1-Stairs"),
                    expected_step_dt=0.02,
                )
                self.assertEqual(metadata["observation_mode"], "bare_unoise")
                self.assertTrue(metadata["bare_unoise"])
                self.assertEqual(metadata["lin_vel_y"], [0.0, 0.0])
                self.assertEqual(
                    metadata["terrain_source"],
                    "play_terrain_grid"
                    if profile == "play_headline"
                    else "recreated_training_condition",
                )
                self.assertEqual(metadata["grid_shape"], list(expected))
                self.assertEqual(metadata["max_episode_steps"], 1000)
                self.assertEqual(metadata["sampler"], "ode")

    def test_bridged_contract_rejects_noise_lateral_or_horizon_drift(self) -> None:
        class Noise:
            n_min = 0.0
            n_max = 0.1

        generator = SimpleNamespace(curriculum=False, difficulty_range=(0.0, 1.0))
        terrain = SimpleNamespace(terrain_generator=generator)
        cfg = SimpleNamespace(
            observations={
                "actor": SimpleNamespace(
                    enable_corruption=True,
                    terms={"height_scan": SimpleNamespace(noise=Noise())},
                )
            },
            commands={
                "twist": SimpleNamespace(ranges=SimpleNamespace(lin_vel_y=(0.0, 0.1)))
            },
            scene=SimpleNamespace(terrain=terrain),
            episode_length_s=20.0,
        )
        env = SimpleNamespace(
            cfg=cfg,
            scene=SimpleNamespace(
                terrain=SimpleNamespace(terrain_origins=SimpleNamespace(shape=(5, 5)))
            ),
            step_dt=0.02,
        )
        with self.assertRaisesRegex(ValueError, "Unoise"):
            _resolved_evaluation_metadata(
                env,
                "play_headline",
                spec=get_task_spec("Unitree-G1-Stairs"),
                expected_step_dt=0.02,
            )

    def test_effectively_infinite_play_episode_stops_at_declared_cap(self) -> None:
        class InfiniteEvaluationEnv:
            def __init__(self):
                self.steps = 0

            def reset(self):
                return torch.zeros(1, 285), torch.zeros(1, 300)

            def step(self, action):
                del action
                self.steps += 1
                return (
                    torch.zeros(1, 285),
                    torch.zeros(1, 300),
                    torch.ones(1),
                    torch.zeros(1, dtype=torch.bool),
                    torch.zeros(1, dtype=torch.bool),
                    {
                        E3_TWIST_SNAPSHOT_KEY: {
                            "velocity_error_xy": torch.ones(1),
                            "velocity_error_yaw": torch.ones(1),
                            "fell_over": torch.zeros(1, dtype=torch.bool),
                        }
                    },
                )

            def close(self):
                pass

        runner = self._stub_runner(play=True)
        runner.config["evaluation"]["max_episode_steps"] = 3
        runner.trainer.actor = SimpleNamespace(
            sample=lambda observation, sampler, generator: torch.zeros(1, 1)
        )
        runner.trainer.actor_normalizer = lambda observation: observation
        runner._twist_metrics = True
        eval_env = InfiniteEvaluationEnv()

        with (
            TemporaryDirectory() as directory,
            patch("scaldp.envs.mjlab.build_mjlab_env", return_value=eval_env),
        ):
            runner.log_dir = Path(directory)
            report = runner.evaluate(1)

        self.assertEqual(eval_env.steps, 3)
        self.assertEqual(report["max_episode_steps"], 3)
        self.assertEqual(report["episodes_detail"]["length"], [3.0])
        self.assertEqual(report["episodes_detail"]["terminated"], [0])
        self.assertEqual(report["episodes_detail"]["truncated"], [1])
        self.assertEqual(report["episodes_detail"]["fell"], [0])
        self.assertEqual(report["terminated_fraction"], 0.0)
        self.assertEqual(report["fall_rate"], 0.0)

    def test_termination_and_fall_at_or_before_cap_keep_their_classification(
        self,
    ) -> None:
        class EndingEvaluationEnv:
            def __init__(self, *, truncated: bool, end_step: int):
                self.truncated = truncated
                self.end_step = end_step
                self.steps = 0

            def reset(self):
                return torch.zeros(1, 285), torch.zeros(1, 300)

            def step(self, action):
                del action
                self.steps += 1
                ended = self.steps == self.end_step
                return (
                    torch.zeros(1, 285),
                    torch.zeros(1, 300),
                    torch.ones(1),
                    torch.tensor([ended and not self.truncated]),
                    torch.tensor([ended and self.truncated]),
                    {
                        E3_TWIST_SNAPSHOT_KEY: {
                            "velocity_error_xy": torch.ones(1),
                            "velocity_error_yaw": torch.ones(1),
                            "fell_over": torch.tensor([ended and not self.truncated]),
                        }
                    },
                )

            def close(self):
                pass

        for truncated in (False, True):
            for end_step in (2, 3):
                with (
                    self.subTest(truncated=truncated, end_step=end_step),
                    TemporaryDirectory() as directory,
                ):
                    runner = self._stub_runner(play=True)
                    runner.config["evaluation"]["max_episode_steps"] = 3
                    runner.trainer.actor = SimpleNamespace(
                        sample=lambda observation, sampler, generator: torch.zeros(1, 1)
                    )
                    runner.trainer.actor_normalizer = lambda observation: observation
                    runner._twist_metrics = True
                    eval_env = EndingEvaluationEnv(
                        truncated=truncated, end_step=end_step
                    )
                    with patch(
                        "scaldp.envs.mjlab.build_mjlab_env", return_value=eval_env
                    ):
                        report = runner.evaluate(1)

                    self.assertEqual(eval_env.steps, end_step)
                    self.assertEqual(
                        report["episodes_detail"]["length"], [float(end_step)]
                    )
                    self.assertEqual(
                        report["episodes_detail"]["terminated"], [int(not truncated)]
                    )
                    self.assertEqual(
                        report["episodes_detail"]["truncated"], [int(truncated)]
                    )
                    self.assertEqual(
                        report["episodes_detail"]["fell"], [int(not truncated)]
                    )

    def test_runner_double_normalizer_update_is_opt_in(self) -> None:
        class TrainingEnv:
            episode_length_buf = torch.zeros(1, dtype=torch.long)

            def step(self, action):
                return (
                    torch.ones(1, 285),
                    torch.ones(1, 300),
                    torch.zeros(1),
                    torch.zeros(1, dtype=torch.bool),
                    torch.zeros(1, dtype=torch.bool),
                    {},
                )

        class Trainer:
            def __init__(self):
                self.normalization_calls = 0

            def normalize_collection(self, actor, critic):
                self.normalization_calls += 1
                return actor, critic

            def action_and_value(self, actor, critic, sampler):
                return torch.zeros(1, 1), torch.zeros(1)

            def add_transition(self, *args):
                pass

            def update(self):
                return {}

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = TrainingEnv()
        runner.config = {"training": {"rollout_steps": 1}}
        runner.trainer = Trainer()
        runner.curriculum_audit = None
        runner.actor_obs = torch.zeros(1, 285)
        runner.critic_obs = torch.zeros(1, 300)
        runner.actor_raw = runner.actor_obs
        runner.critic_raw = runner.critic_obs
        runner.episode_return = torch.zeros(1)
        runner.episode_length = torch.zeros(1)

        runner.collect_and_update()
        self.assertEqual(runner.trainer.normalization_calls, 1)

        runner._double_normalizer_update = True
        runner.collect_and_update()
        self.assertEqual(runner.trainer.normalization_calls, 3)

    def test_double_normalizer_update_is_explicit_and_off_by_default(self) -> None:
        with (
            TemporaryDirectory() as directory,
            patch(
                "scaldp.runs.runner.create_base_trainer", return_value=self._trainer()
            ),
        ):
            runner = CTrudiMjlabRunner(
                self._env(), self._config(), Path(directory), ROOT
            )

        self.assertFalse(runner._double_normalizer_update)


if __name__ == "__main__":
    unittest.main()
