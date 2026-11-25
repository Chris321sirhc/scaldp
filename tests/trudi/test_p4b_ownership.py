"""P4b admission, restore ownership, and compatibility contracts."""

import copy
import importlib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tests.trudi.test_trudi_base_registry import tiny_base_config, tiny_forward_config
from scaldp.trainers.base.registry import create_base_trainer
from scaldp.trainers.base.forward import ForwardBaseTrainer
from scaldp.checkpoints.contracts import validate_base_checkpoint_payload

ROOT = Path(__file__).resolve().parents[2]


class P4bOwnershipTests(unittest.TestCase):
    def test_forward_active_kd_refused_before_actor_construction(self):
        cfg = tiny_forward_config()
        cfg["guided_distillation"] = {"lambda": 0.01}
        for constructor in (create_base_trainer, ForwardBaseTrainer):
            with (
                self.subTest(constructor=constructor),
                patch("scaldp.trainers.assembly.build_actor") as build,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "algorithm_profile forward_trajectory_kl_base.*guided_distillation.lambda",
                ):
                    constructor(cfg, 1, "cpu")
                build.assert_not_called()
        from scaldp.supervision.config import parse_guided_settings

        with self.assertRaisesRegex(
            ValueError,
            "algorithm_profile forward_trajectory_kl_base.*guided_distillation.lambda",
        ):
            parse_guided_settings(cfg)
        cfg["guided_distillation"]["lambda"] = 0
        # Registry refusal targets active KD; the pre-existing parser still owns block validation.
        from scaldp.checkpoints.contracts import _validate_forward_config

        _validate_forward_config(cfg)

    def test_current_and_legacy_restore_have_one_component_source(self):
        from scaldp.policies.diffusion import DiffusionActor
        from scaldp.policies.critic import DistributionalCritic

        cfg = tiny_base_config()
        trainer = create_base_trainer(cfg, 1, "cpu")
        payload = copy.deepcopy(trainer.checkpoint_payload())
        trainer.load_checkpoint_payload(payload)
        self.assert_components(trainer)
        # Historical v1 graph must replace both actor and critic identities on restore.
        legacy = create_base_trainer(cfg, 1, "cpu")
        c, n, d = cfg["contract"], cfg["network"], cfg["diffusion"]
        from scaldp.policies.factory import build_actor
        from scaldp.policies.specs import actor_spec_from_checkpoint

        old = copy.deepcopy(payload)
        old["format_version"] = 1
        old.pop("profile")
        old["actor"] = build_actor(actor_spec_from_checkpoint(old)).state_dict()
        old["reference_actor"] = copy.deepcopy(old["actor"])
        critic = DistributionalCritic(
            c["critic_observation_dim"],
            c["action_dim"],
            n["critic_width"],
            n["critic_atoms"],
            tuple(n["critic_support"]),
            n["auxiliary_feature_dim"],
            legacy=True,
        )
        old["critic"] = critic.state_dict()
        old["auxiliary_predictor"] = critic.auxiliary_predictor.state_dict()
        legacy.load_checkpoint_payload(
            old, restore_rng=False, load_training_state=False
        )
        self.assert_components(legacy)
        replacement = object()
        legacy.storage = replacement
        self.assertIs(legacy.components.storage, replacement)
        self.assertIs(legacy.storage, replacement)

    def assert_components(self, trainer):
        for attr, field in [
            ("actor", "actor"),
            ("reference_actor", "reference"),
            ("critic", "critic"),
            ("storage", "storage"),
            ("actor_optimizer", "actor_optimizer"),
            ("actor_normalizer", "actor_normalizer"),
            ("critic_normalizer", "critic_normalizer"),
        ]:
            self.assertIs(getattr(trainer, attr), getattr(trainer.components, field))

    def test_new_forwarders_export_identical_symbols(self):
        from importlib.util import find_spec

        for old, owner, name in [
            ("trudi.dppo", "scaldp.trainers.dppo", "DiffusionPPO"),
            ("trudi.student", "scaldp.policies.multihead", "MultiTeacherStudent"),
            (
                "trudi.student_algorithm",
                "scaldp.trainers.multihead",
                "MultiTeacherStudentTrainer",
            ),
            (
                "trudi.student_runner",
                "scaldp.runs.multihead_runner",
                "StudentMjlabRunner",
            ),
            ("trudi.depth_dagger", "scaldp.trainers.depth_dagger", "DepthDaggerRunner"),
            (
                "trudi.action_matching_runner",
                "scaldp.runs.action_matching_runner",
                "ActionMatchingMjlabRunner",
            ),
            ("trudi.checkpoint", "scaldp.checkpoints.io", "capture_rng_state"),
            (
                "trudi.action_matching",
                "scaldp.checkpoints.action_matching",
                "load_action_matching_checkpoint",
            ),
        ]:
            self.assertIsNone(find_spec(old), old)
            self.assertTrue(callable(getattr(importlib.import_module(owner), name)))
        self.assertIsNone(find_spec("trudi.algorithm"))

    def test_contracts_import_is_host_light_and_has_no_trainer_dependency(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """import sys
import scaldp.checkpoints.contracts
assert 'torch' not in sys.modules
assert not any(k.startswith('trudi.trainers') for k in sys.modules)
""",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
