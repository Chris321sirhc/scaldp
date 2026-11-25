"""Frozen forward-scan factory admission without simulator allocation."""

from dataclasses import replace
from pathlib import Path
import unittest

from scaldp.eval.interfaces import EvalCell, FileRef, PolicyDescription, PolicyRef
from scaldp.eval.protocols.native import (
    actor_observation_signature, build_native_config, describe_config,
)
from scaldp.eval.resolve import resolve_cell
from scaldp.eval.spec import load_suite
from .test_adapters import PINS


ROOT = Path(__file__).resolve().parents[2]


class ForwardScanResolveTests(unittest.TestCase):
    def test_all_four_specialist_factories_resolve_at_each_declared_row(self):
        suite = load_suite(ROOT / "eval/configs/suites/go2-fwdscan-experts-v1.yaml")
        pins = replace(PINS, env_commit="e220d92b26d74d3d7b7ea4aae6d7858235b93134")
        for condition in suite.conditions.values():
            task_id = condition.observation_profiles["scan"]["task_id"]
            policy = PolicyRef(
                "expert", "ppo_rsl_rl", "scan", FileRef(Path("future"), ""),
                "deterministic_mean", {"training_task_id": task_id},
            )
            for row in condition.rows:
                with self.subTest(family=condition.id, row=row):
                    cell = EvalCell("forward", "forward", suite.id, policy, condition,
                                    row, condition.episodes, 1.0)
                    cfg = build_native_config(cell)
                    _, obs, action = describe_config(cfg, cell)
                    description = PolicyDescription(
                        policy.id, "go2", task_id, "scan",
                        actor_observation_signature(obs), action, 50, (), {}, {},
                        "deterministic_mean", {},
                    )
                    trial = resolve_cell(cell, description, pins)
                    self.assertEqual(trial.observation["groups"], {"actor": (388,)})
                    self.assertEqual(trial.provenance["target_task_id"], task_id)

    def test_mixed_forward_oracle_and_depth_share_world_and_teacher_signature(self):
        from scaldp.eval.protocols.mixed import build_mixed_config
        from scaldp.envs.scan_teacher import ScanTeacherObservation
        suite = load_suite(ROOT / "eval/configs/disagreement/fwdscan-smoke-suite.yaml")
        condition = suite.conditions["mixed"]
        pins = replace(PINS, env_commit="5a44d26bd288d61a62e639821fbebb80450d4137")
        trials, teacher_signature = [], None
        for profile in ("scan", "depth"):
            task = condition.observation_profiles[profile]["task_id"]
            policy = PolicyRef("actor", "ppo_rsl_rl" if profile == "scan" else "go2_depth_ppo",
                               profile, FileRef(Path("future"), ""), "deterministic_mean",
                               {"training_task_id": task})
            cell = EvalCell("mixed", "mixed", suite.id, policy, condition, 0, condition.episodes, 1.0)
            cfg = build_mixed_config(cell)
            _, obs, action = describe_config(cfg, cell)
            description = PolicyDescription(policy.id, "go2", task, profile,
                actor_observation_signature(obs), action, 50, (), {}, {}, "deterministic_mean", {})
            trials.append(resolve_cell(cell, description, pins))
            if profile == "scan":
                teacher_signature = description.observation
            else:
                provider = ScanTeacherObservation(cfg)
                self.assertEqual(provider._signature, teacher_signature)
                self.assertEqual(provider._observation_dim, 388)
        self.assertEqual(trials[0].world, trials[1].world)
        self.assertEqual(trials[0].action, trials[1].action)
