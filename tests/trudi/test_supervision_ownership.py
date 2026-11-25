"""P3 historical aliases and the supervision/policy boundary."""

import importlib
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from scaldp.policies.specs import decode_actor_spec
from scaldp.supervision.guided_kd import GuidedKdLoss
from tests.trudi.test_trudi_candidate_a import kd_config
from scaldp.supervision.config import parse_guided_settings
from scaldp.trainers.base import create_base_trainer


class SupervisionOwnershipTests(unittest.TestCase):
    def test_historical_symbols_are_identical(self):
        moves = {
            "teachers": "ppo",
            "oracle": "oracle",
            "manifests": "manifests",
            "depth_teacher": "depth_teacher",
            "guided_kd": "guided_kd",
            "guided_kd_config": "config",
            "guided_distillation": "denoising_targets",
            "gaussian_kd": "gaussian_kd",
        }
        for old, owner in moves.items():
            alias = importlib.import_module("trudi." + old)
            canonical = importlib.import_module("scaldp.supervision." + owner)
            for name in alias.__all__:
                with self.subTest(module=old, symbol=name):
                    self.assertIs(getattr(alias, name), getattr(canonical, name))

    def test_decoder_requires_historical_schedule_keys(self):
        for kind in ("diffusion", "gaussian"):
            for version in (1, 2, 3, 4, 5):
                for missing in ("steps", "initial_std"):
                    diffusion = dict(steps=2, initial_std=2.5)
                    del diffusion[missing]
                    with self.subTest(kind=kind, version=version, missing=missing):
                        with self.assertRaises(KeyError) as error:
                            decode_actor_spec(
                                dict(actor_observation_dim=7, action_dim=3),
                                dict(actor_width=8, actor_layers=1),
                                diffusion,
                                kind=kind,
                                version=version,
                            )
                        self.assertEqual(error.exception.args, (missing,))

    def test_kd_uses_only_public_schedule_and_score_capabilities(self):
        config = kd_config(None)
        trainer = create_base_trainer(config, 4, "cpu")
        actor = trainer.actor

        class PublicActor:
            action_b = actor.action_b
            action_c = actor.action_c

            def schedule_snapshot(self):
                return actor.schedule_snapshot()

            def denoising_score(self, *args):
                return actor.denoising_score(*args)

        facade = PublicActor()
        kd = trainer.guided_kd
        live = actor.schedule_snapshot()
        self.assertEqual(kd.snapshot(facade).prior_variance, live.prior_variance)
        loss, _ = kd(
            facade,
            torch.zeros(4, 48),
            torch.zeros(4, 8),
            torch.tensor([True, False, True, True]),
            torch.tensor([False, False, True, False]),
        )
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in actor.parameters()))
        with patch.object(
            facade, "schedule_snapshot", return_value=replace(live, ordering="r_index")
        ):
            with self.assertRaisesRegex(ValueError, "sampler_step"):
                kd.snapshot(facade)

    def test_zero_kd_has_no_generator_or_teacher_columns(self):
        trainer = create_base_trainer(kd_config(None, lambda_=0.0), 4, "cpu")
        self.assertIsNone(trainer.guided_kd)
        self.assertFalse(hasattr(trainer.storage, "teacher_actions"))

    def test_routed_gaussian_resolution_reads_each_teacher_std_once(self):
        import tempfile
        from pathlib import Path
        from tests.trudi.test_trudi_candidate_a_routing import (
            write_manifest,
            g1_config,
            FAMILIES,
        )
        from scaldp.supervision.guided_kd import (
            resolve_guided_config,
            teacher_action_std,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_manifest(root)
            config = g1_config(root)
            config["algorithm_profile"] = "gaussian_reverse_base"
            with patch(
                "scaldp.supervision.guided_kd.teacher_action_std",
                wraps=teacher_action_std,
            ) as read:
                resolve_guided_config(config, None, root)
            self.assertEqual(read.call_count, len(FAMILIES))
            self.assertEqual(
                len({str(call.args[0]) for call in read.call_args_list}), len(FAMILIES)
            )

    def test_routed_gaussian_yaml_keeps_baseline_anchor_count(self):
        import tempfile
        from pathlib import Path
        import yaml
        from yaml.tokens import AnchorToken, AliasToken
        from tests.trudi.test_trudi_candidate_a_routing import g1_config, FAMILIES
        from scaldp.supervision.guided_kd import resolve_guided_config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = g1_config(root)
            config["algorithm_profile"] = "gaussian_reverse_base"
            resolve_guided_config(config, None, root)
            text = yaml.safe_dump(config, sort_keys=False)
            tokens = list(yaml.scan(text))
            # 2012834 writes one Gaussian action_half_range anchor with three
            # aliases. Teacher std provenance must not introduce more.
            self.assertEqual(sum(isinstance(t, AnchorToken) for t in tokens), 1)
            self.assertEqual(sum(isinstance(t, AliasToken) for t in tokens), 3)
            block = config["guided_distillation"]
            smoothing = block["smoothing_std_source"]["per_family"]
            gaussian = block["teacher"]["teacher_sigma_latent_source"]["per_family"]
            for family in FAMILIES:
                self.assertEqual(
                    smoothing[family]["teacher_std"], gaussian[family]["teacher_std"]
                )
                self.assertIsNot(
                    smoothing[family]["teacher_std"], gaussian[family]["teacher_std"]
                )
