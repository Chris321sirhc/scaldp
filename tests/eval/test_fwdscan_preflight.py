"""Managed PPO admission for the Go2 forward-scan expert campaign."""

import copy
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from scaldp.eval.preflight import (
    PROMISES,
    PreflightError,
    TrainingIntent,
    _history,
    check_intent,
    describe_training_config,
)
from scaldp.eval.spec import load_suite

ROOT = Path(__file__).resolve().parents[2]


TASKS = {
    "stairs": "Unitree-Go2-Stairs-G1Cmd-FwdScan",
    "slopes": "Unitree-Go2-Slopes-G1Cmd-FwdScan",
    "rough": "Unitree-Go2-Rough-G1Cmd-FwdScan",
    "waves": "Unitree-Go2-Waves-G1Cmd-FwdScan",
}
NORMALIZATION = {
    "kind": "EmpiricalNormalization",
    "formula": "(x-mean)/(std+eps)",
    "eps": 0.01,
    "statistic_width": 388,
    "camera": None,
}


class ForwardScanPpoPreflightTests(unittest.TestCase):
    def setUp(self):
        self.suite = load_suite(
            ROOT / "eval/configs/suites/go2-fwdscan-experts-v1.yaml"
        )
        self.suite_ref = self.suite.source

    def intent(self, task_id, conditions, *, suite_ref=None, normalization=None):
        cfg = load_env_cfg(task_id)
        spec, observation, action = describe_training_config(task_id, cfg)
        self.assertEqual(spec.analysis_profile, "go2_fwdscan_velocity")
        return TrainingIntent(
            suite=suite_ref or self.suite_ref,
            conditions=tuple(conditions),
            actor_family="ppo_rsl_rl",
            profile="ppo",
            observation_profile="scan",
            robot="go2",
            control_hz=50,
            input_schema=observation,
            action=action,
            history=_history(observation),
            normalization=normalization or copy.deepcopy(NORMALIZATION),
            metadata_promises=PROMISES,
            training_task_id=task_id,
        )

    def test_all_four_expert_intents_are_admitted_by_matching_suite_conditions(self):
        for family, task_id in TASKS.items():
            with self.subTest(family=family):
                intent = self.intent(task_id, (family,))
                self.assertEqual(check_intent(intent).id, "go2-fwdscan-experts-v1")

    def test_historical_standard_scan_ppo_remains_rejected(self):
        with self.assertRaisesRegex(
            PreflightError, "flat PPO normalization unsupported"
        ):
            check_intent(
                TrainingIntent(
                    self.suite_ref,
                    ("stairs",),
                    "ppo_rsl_rl",
                    "ppo",
                    "scan",
                    "go2",
                    50,
                    {},
                    {},
                    {},
                    {},
                    PROMISES,
                    "Unitree-Go2-Stairs-G1Cmd",
                )
            )

    def test_wrong_eps_or_normalizer_width_is_rejected(self):
        for field, value in (("eps", 1e-8), ("statistic_width", 415)):
            normalization = copy.deepcopy(NORMALIZATION)
            normalization[field] = value
            with self.subTest(field=field):
                intent = self.intent(
                    TASKS["stairs"], ("stairs",), normalization=normalization
                )
                with self.assertRaisesRegex(PreflightError, "normalization mismatch"):
                    check_intent(intent)

    def test_suite_using_the_old_scan_task_is_rejected(self):
        wrong_suite = load_suite(
            ROOT / "eval/configs/suites/go2-native-stairs-v1.yaml"
        )
        intent = self.intent(
            TASKS["stairs"], ("stairs",), suite_ref=wrong_suite.source
        )
        with self.assertRaisesRegex(PreflightError, "actor input/schema/history"):
            check_intent(intent)

    def test_flat_eval_loader_keeps_the_loaded_observation_normalizer_and_raw_mean(self):
        from rsl_rl.modules import EmpiricalNormalization

        from scaldp.eval.adapters.flat import ppo_model
        from scaldp.inference.adapters.ppo import FrozenPpoTeacher

        torch.manual_seed(17)
        hidden = 5
        payload = {
            "actor_state_dict": {
                "mlp.0.weight": torch.randn(hidden, 388),
                "mlp.0.bias": torch.randn(hidden),
                "mlp.2.weight": torch.randn(12, hidden),
                "mlp.2.bias": torch.randn(12),
                "obs_normalizer._mean": torch.randn(1, 388),
                "obs_normalizer._std": torch.rand(1, 388) + 0.2,
                "obs_normalizer._var": torch.rand(1, 388) + 0.2,
                "obs_normalizer.count": torch.tensor(24.0),
            },
            "iter": 0,
        }
        checkpoint_sha = "f" * 64
        source = {
            "contract": {
                "actor_observation_dim": 388,
                "action_dim": 12,
                "control_frequency_hz": 50,
            },
            "trainer": {
                "num_envs": 1,
                "rollout_steps_per_env_per_iteration": 24,
            },
            "specialists": {
                "stairs": {
                    "checkpoint": {"sha256": checkpoint_sha},
                    "task_id_as_trained": TASKS["stairs"],
                    "seed": 0,
                    "transitions": 24,
                }
            },
        }
        spec = SimpleNamespace(
            actor_obs_dim=388, action_dim=12, control_frequency_hz=50
        )
        ref = SimpleNamespace(
            loader="ppo_rsl_rl",
            checkpoint=SimpleNamespace(sha256=checkpoint_sha),
            provenance={
                "training_task_id": TASKS["stairs"],
                "training_seed": 0,
                "transitions": 24,
            },
        )

        model, architecture, normalization, _ = ppo_model(
            payload, spec, source, ref, "cpu"
        )
        self.assertIsInstance(model, FrozenPpoTeacher)
        self.assertIsInstance(model.obs_normalizer, EmpiricalNormalization)
        self.assertEqual(model.obs_normalizer.eps, 0.01)
        self.assertEqual(architecture["action_output"], "raw_ppo_space_mean")
        torch.testing.assert_close(
            model.obs_normalizer._mean, payload["actor_state_dict"]["obs_normalizer._mean"]
        )
        torch.testing.assert_close(
            model.obs_normalizer._std, payload["actor_state_dict"]["obs_normalizer._std"]
        )
        x = torch.randn(3, 388)
        with torch.inference_mode():
            normalized = (x - payload["actor_state_dict"]["obs_normalizer._mean"]) / (
                payload["actor_state_dict"]["obs_normalizer._std"] + 0.01
            )
            hidden_state = torch.nn.functional.elu(
                torch.nn.functional.linear(
                    normalized,
                    payload["actor_state_dict"]["mlp.0.weight"],
                    payload["actor_state_dict"]["mlp.0.bias"],
                )
            )
            expected_raw_mean = torch.nn.functional.linear(
                hidden_state,
                payload["actor_state_dict"]["mlp.2.weight"],
                payload["actor_state_dict"]["mlp.2.bias"],
            )
            torch.testing.assert_close(model(x), expected_raw_mean)
        self.assertEqual(normalization["formula"], "(x-mean)/(std+eps)")
        self.assertEqual(normalization["eps"], 0.01)


if __name__ == "__main__":
    unittest.main()
