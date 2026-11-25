from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import tempfile
from unittest.mock import patch
import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.trainers.base.reverse import (
    ReverseBaseTrainer as CTrudiTrainer,
)
from scaldp.trainers.base import (
    create_base_trainer,
    create_base_trainer_from_checkpoint,
    get_base_profile,
    validate_base_checkpoint_payload,
)
from scaldp.trainers.base import registry as base_registry
from scaldp.checkpoints.contracts import (
    BaseProfile,
    checkpoint_action_bounds,
    depth_checkpoint_schemas,
    checkpoint_format_for_config,
)
from scaldp.trainers.base.forward import ForwardBaseTrainer
from scaldp.trainers.base.reverse import ReverseBaseTrainer
from scaldp.config import load_config
from scaldp.policies.diffusion import DiffusionActor
from scaldp.policies.critic import DistributionalCritic
from scaldp.checkpoints.io import (
    load_checkpoint,
    save_checkpoint,
)
from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint


ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def tiny_base_config() -> dict:
    config = load_config(ROOT / "configs/trudi/stairs.yaml")
    config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8,
        actor_layers=1,
        critic_width=8,
        critic_atoms=5,
        auxiliary_feature_dim=4,
    )
    config["diffusion"].update(steps=2, initial_std=1.0)
    return config


def tiny_forward_config() -> dict:
    config = load_config(ROOT / "configs/trudi/forward.yaml")
    config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8,
        actor_layers=1,
        critic_width=8,
        critic_atoms=5,
        auxiliary_feature_dim=4,
    )
    config["diffusion"].update(steps=2, initial_std=1.0)
    return config


def depth_schema_config() -> dict:
    from scaldp.config import load_config_mapping

    return load_config_mapping(ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml")


class BaseRegistryTests(unittest.TestCase):
    def test_depth_schema_dispatch_keeps_historical_identity_and_schema2_contract(
        self,
    ) -> None:
        config = depth_schema_config()
        schemas = depth_checkpoint_schemas(config)
        self.assertEqual(schemas["observation_schema"]["version"], 2)
        self.assertEqual(schemas["observation_schema"]["critic_observation_dim"], 1222)
        self.assertEqual(
            schemas["observation_schema"]["groups"],
            {"actor": [47], "camera": [1, 58, 87], "critic": [1222]},
        )
        bad = copy.deepcopy(config)
        bad["contract"]["critic_observation_dim"] = 261
        with self.assertRaises(ValueError):
            depth_checkpoint_schemas(bad)
        old = copy.deepcopy(config)
        old["contract"].update(
            critic_observation_dim=261,
            observation_schema_version=1,
            teacher_observation_dim=234,
        )
        old["contract"].pop("teacher_kind")
        old["contract"].pop("forward_scan_rays")
        old["perception"].pop("camera_noise")
        old["perception"].pop("camera_clip")
        old_schemas = depth_checkpoint_schemas(old)
        self.assertEqual(
            (
                checkpoint_format_for_config(old),
                old_schemas["observation_schema"]["version"],
                old_schemas["observation_schema"]["critic_observation_dim"],
            ),
            (5, 1, 261),
        )

    def assert_payload_equal(self, left, right) -> None:
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif hasattr(left, "tolist") and type(left).__module__.startswith("numpy"):
            self.assertEqual(left.tolist(), right.tolist())
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_payload_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for left_item, right_item in zip(left, right, strict=True):
                self.assert_payload_equal(left_item, right_item)
        else:
            self.assertEqual(left, right)

    def test_host_light_rejection_imports_neither_torch_nor_trainer(self) -> None:
        source = """
from trudi.trainers.base.registry import create_base_trainer
try:
    create_base_trainer({'algorithm_profile': 'forward_base'}, 1, 'cpu')
except ValueError:
    pass
else:
    raise SystemExit('forward profile unexpectedly accepted')
assert 'torch' not in __import__('sys').modules
assert 'trudi.trainers.base.reverse' not in __import__('sys').modules
assert 'scaldp.trainers.base.reverse' not in __import__('sys').modules
"""
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src") + ":" + str(ROOT)
        result = subprocess.run(
            [sys.executable, "-c", source],
            capture_output=True,
            text=True,
            env=environment,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_compatibility_shim_identity_and_imports_have_no_cycle(self) -> None:
        self.assertIs(CTrudiTrainer, ReverseBaseTrainer)
        self.assertIs(
            CTrudiTrainer,
            __import__(
                "scaldp.trainers.base.reverse", fromlist=["ReverseBaseTrainer"]
            ).ReverseBaseTrainer,
        )
        source = """
import sys
from trudi.trainers.base.engine import BaseTrainer
from trudi.trainers.base.forward import ForwardBaseTrainer
from trudi.trainers.base.reverse import ReverseBaseTrainer
from trudi.trainers.base.reverse import ReverseBaseTrainer as CTrudiTrainer
assert CTrudiTrainer is ReverseBaseTrainer
assert issubclass(ReverseBaseTrainer, BaseTrainer)
assert issubclass(ForwardBaseTrainer, BaseTrainer)
assert sys.modules['trudi.trainers.base.engine'] is not None
"""
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src") + ":" + str(ROOT)
        result = subprocess.run(
            [sys.executable, "-c", source],
            capture_output=True,
            text=True,
            env=environment,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_initialized_profile_fixtures_preserve_state_keys_and_actions(self) -> None:
        # Regenerated 2026-08-29 under decision T30, which changed the actor's shape:
        # `configs/trudi/shared.yaml` now sets `time_embedding: fourier_mlp`,
        # `score_activation: gelu` and `actor_layers: 1`, so the score net's first layer
        # takes 330 inputs where it took 346 and carries a learnable Fourier time coder.
        # The fixture before that change ended `-0.2554343342781067` at index 14.
        #
        # Read the action assertion as a weak guard. Only 1 of these 29 values moved
        # across that architecture change, and by 2 ULPs, because `tiny_base_config`
        # samples an 8-wide net through the SDE path where injected noise dominates the
        # score. The half of this test that actually bites is the state-dict comparison
        # above: direct construction against registry routing must agree exactly.
        expected_action = torch.tensor(
            [
                [
                    -0.885241687297821,
                    0.8197544813156128,
                    0.7630898952484131,
                    -0.08859769254922867,
                    -0.0037779926788061857,
                    0.8571404814720154,
                    0.7433217167854309,
                    0.6478027701377869,
                    0.7651404738426208,
                    0.37531861662864685,
                    0.4878060519695282,
                    0.6027355790138245,
                    0.6284487843513489,
                    -0.3598901629447937,
                    -0.2554343640804291,
                    0.7895206809043884,
                    0.06612493097782135,
                    0.0511324368417263,
                    -0.2901540696620941,
                    0.4667317867279053,
                    -0.8243681788444519,
                    -0.8109958171844482,
                    0.517673134803772,
                    0.9417141079902649,
                    0.7936750650405884,
                    0.6505380272865295,
                    -0.9891738295555115,
                    0.8762774467468262,
                    -0.3890688121318817,
                ]
            ]
        )
        observation = torch.arange(285, dtype=torch.float32).reshape(1, 285) / 100.0
        for config, expected_class in (
            (tiny_base_config(), ReverseBaseTrainer),
            (tiny_forward_config(), ForwardBaseTrainer),
        ):
            torch.manual_seed(41)
            direct = expected_class(config, 1, "cpu")
            torch.manual_seed(41)
            routed = create_base_trainer(config, 1, "cpu")
            self.assertIs(type(routed), expected_class)
            for section in (
                "actor",
                "reference_actor",
                "critic",
                "auxiliary_predictor",
                "actor_normalizer",
                "critic_normalizer",
            ):
                if section == "auxiliary_predictor":
                    direct_state = direct.critic.auxiliary_predictor.state_dict()
                    routed_state = routed.critic.auxiliary_predictor.state_dict()
                else:
                    direct_state = getattr(direct, section).state_dict()
                    routed_state = getattr(routed, section).state_dict()
                self.assertEqual(direct_state.keys(), routed_state.keys(), section)
                for key in direct_state:
                    self.assertTrue(
                        torch.equal(direct_state[key], routed_state[key]),
                        f"{config['algorithm_profile']} {section}.{key}",
                    )
            action = routed.actor.sample(
                observation, sampler="sde", generator=torch.Generator().manual_seed(17)
            )
            self.assertTrue(torch.equal(action, expected_action))

    def test_static_reverse_factory_matches_direct_class_and_action(self) -> None:
        config = tiny_base_config()
        profile = get_base_profile("canonical_reverse_base")
        self.assertEqual(
            (profile.name, profile.format_version), ("canonical_reverse_base", 3)
        )
        torch.manual_seed(41)
        direct = CTrudiTrainer(config, 1, "cpu")
        torch.manual_seed(41)
        routed = create_base_trainer(config, 1, "cpu")
        self.assertIsInstance(routed, CTrudiTrainer)
        for left, right in zip(
            direct.actor.parameters(), routed.actor.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(left, right))
        observation = torch.zeros(1, 285)
        seed = torch.Generator().manual_seed(17)
        self.assertTrue(
            torch.equal(
                direct.actor.sample(observation, generator=seed),
                routed.actor.sample(
                    observation, generator=torch.Generator().manual_seed(17)
                ),
            )
        )
        for section in (
            "actor",
            "reference_actor",
            "critic",
            "auxiliary_predictor",
            "actor_normalizer",
            "critic_normalizer",
        ):
            left, right = (
                direct.checkpoint_payload()[section],
                routed.checkpoint_payload()[section],
            )
            self.assertEqual(left.keys(), right.keys(), section)
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]), f"{section}.{key}")
        self.assertEqual(
            direct.actor_optimizer.state_dict(), routed.actor_optimizer.state_dict()
        )
        self.assertEqual(
            direct.critic_optimizer.state_dict(), routed.critic_optimizer.state_dict()
        )
        # Empty rollout buffers are initialized explicitly so payload identity is
        # testing dispatch, not allocator contents.
        for trainer in (direct, routed):
            for field in trainer.storage.state_dict():
                if field != "cursor":
                    getattr(trainer.storage, field).zero_()
        self.assert_payload_equal(
            direct.checkpoint_payload(), routed.checkpoint_payload()
        )

    def test_unknown_forward_profile_fails_before_trainer_import(self) -> None:
        config = tiny_base_config()
        config["algorithm_profile"] = "forward_base"
        with self.assertRaisesRegex(ValueError, "unknown Base TruDi profile"):
            create_base_trainer(config, 1, "cpu")
        with self.assertRaisesRegex(ValueError, "unknown Base TruDi profile"):
            get_base_profile("forward_base")

    def _legacy_payload(self, version: int) -> dict:
        config = tiny_base_config()
        torch.manual_seed(123)
        legacy = DiffusionActor(
            285, 29, steps=2, initial_std=1.0, width=8, layers=1, legacy=True
        )
        reference = legacy.reference_copy()
        critic = DistributionalCritic(300, 29, 8, 5, (-10.0, 10.0), 4, legacy=True)
        seed = CTrudiTrainer(config, 1, "cpu")
        payload = seed.checkpoint_payload()
        payload.update(
            format_version=version,
            profile=None,
            actor=legacy.state_dict(),
            reference_actor=reference.state_dict(),
            critic=critic.state_dict(),
            auxiliary_predictor=critic.auxiliary_predictor.state_dict(),
        )
        payload.pop("profile", None)
        return payload

    def test_v1_v2_v3_evaluation_dispatch_and_resume_rules(self) -> None:
        for version in (1, 2):
            payload = self._legacy_payload(version)
            profile = validate_base_checkpoint_payload(payload)
            self.assertTrue(profile.evaluator_only_legacy)
            trainer, _ = create_base_trainer_from_checkpoint(payload, 1, "cpu")
            self.assertIsInstance(trainer, CTrudiTrainer)
            with self.assertRaisesRegex(RuntimeError, "evaluation-only"):
                create_base_trainer_from_checkpoint(
                    payload, 1, "cpu", load_training_state=True
                )

        config = tiny_base_config()
        payload = CTrudiTrainer(config, 1, "cpu").checkpoint_payload()
        self.assertFalse(
            validate_base_checkpoint_payload(payload).evaluator_only_legacy
        )
        trainer, _ = create_base_trainer_from_checkpoint(payload, 1, "cpu")
        self.assertIsInstance(trainer, CTrudiTrainer)
        resumed, _ = create_base_trainer_from_checkpoint(
            payload, 1, "cpu", load_training_state=True
        )
        self.assertEqual(resumed.iteration, trainer.iteration)

        forward_payload = create_base_trainer(
            tiny_forward_config(), 1, "cpu"
        ).checkpoint_payload()
        self.assertEqual(
            (forward_payload["format_version"], forward_payload["profile"]),
            (4, "forward_trajectory_kl_base"),
        )
        self.assertFalse(
            validate_base_checkpoint_payload(forward_payload).evaluator_only_legacy
        )
        forward, _ = create_base_trainer_from_checkpoint(forward_payload, 1, "cpu")
        self.assertIs(type(forward), ForwardBaseTrainer)
        resumed_forward, _ = create_base_trainer_from_checkpoint(
            forward_payload, 1, "cpu", restore_rng=False, load_training_state=True
        )
        self.assertEqual(
            resumed_forward.checkpoint_payload()["profile"],
            "forward_trajectory_kl_base",
        )

    def test_v1_v2_ctrudi_loader_preserves_sde_and_ode_goldens(self) -> None:
        observation = torch.arange(285, dtype=torch.float32).reshape(1, 285) / 100.0
        goldens = {
            "sde": [
                -0.8212642669677734,
                0.7372397184371948,
                0.6195895671844482,
                -0.5288969874382019,
                -0.20802980661392212,
                0.06066472455859184,
                -0.710503876209259,
                -0.9060544967651367,
                0.411615252494812,
                -0.3253476619720459,
                -0.39278659224510193,
                0.43255603313446045,
                0.5895972847938538,
                0.19296783208847046,
                -0.9805797934532166,
                0.2122049629688263,
                -0.04541793093085289,
                0.08120186626911163,
                0.7173646092414856,
                0.6833412647247314,
                0.8217648863792419,
                0.8714996576309204,
                0.7927386164665222,
                0.8241514563560486,
                0.17055609822273254,
                0.5905022025108337,
                0.7604684829711914,
                -0.8893242478370667,
                -0.39911770820617676,
            ],
            "ode": [
                -0.5157582759857178,
                0.32274290919303894,
                0.5589785575866699,
                -0.7938634157180786,
                -0.16443617641925812,
                0.3192179203033447,
                -0.41690048575401306,
                -0.5484651923179626,
                0.5476483106613159,
                -0.3812193274497986,
                -0.7412851452827454,
                -0.2909873425960541,
                0.5027357339859009,
                0.1610555648803711,
                -0.8021489381790161,
                0.47218894958496094,
                -0.004246835131198168,
                0.04228774458169937,
                0.15643517673015594,
                0.9448864459991455,
                0.6703566312789917,
                0.38498643040657043,
                0.808613121509552,
                0.7610300779342651,
                -0.7935075759887695,
                0.7570180296897888,
                0.8561680316925049,
                -0.6473038196563721,
                -0.2661876380443573,
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            for version in (1, 2):
                path = __import__("pathlib").Path(directory) / f"v{version}.pt"
                save_checkpoint(path, self._legacy_payload(version))
                trainer, _ = load_ctrudi_checkpoint(path, "cpu")
                for sampler, expected in goldens.items():
                    actual = trainer.actor.sample(
                        observation,
                        sampler=sampler,
                        generator=torch.Generator().manual_seed(7),
                    )
                    self.assertTrue(torch.equal(actual, torch.tensor([expected])))

    def test_v3_profile_mismatch_and_future_version_fail_before_construction(
        self,
    ) -> None:
        payload = CTrudiTrainer(tiny_base_config(), 1, "cpu").checkpoint_payload()
        for malformed in (
            {**payload, "profile": None},
            {**payload, "profile": "forward_base"},
            {**payload, "format_version": 4},
        ):
            with self.assertRaises(ValueError):
                validate_base_checkpoint_payload(malformed)
        malformed = copy.deepcopy(payload)
        malformed["resolved_config"]["algorithm_profile"] = "forward_base"
        with self.assertRaisesRegex(ValueError, "resolved_config"):
            create_base_trainer_from_checkpoint(malformed, 1, "cpu")

    def test_v5_canonical_identity_requires_depth_contract_independent_of_task_id(
        self,
    ) -> None:
        non_depth = CTrudiTrainer(tiny_base_config(), 1, "cpu").checkpoint_payload()
        self.assertEqual(
            (
                validate_base_checkpoint_payload(non_depth).name,
                validate_base_checkpoint_payload(non_depth).format_version,
            ),
            ("canonical_reverse_base", 3),
        )
        non_depth["format_version"] = 5
        with self.assertRaises(ValueError):
            validate_base_checkpoint_payload(non_depth)

        config = depth_schema_config()
        schemas = depth_checkpoint_schemas(config)
        depth_payload = {
            "format_version": 5,
            "profile": "canonical_reverse_base",
            "resolved_config": copy.deepcopy(config),
            "observation_schema": schemas["observation_schema"],
            "actor_normalizer_schema": schemas["actor_normalizer_schema"],
            "score_architecture": {"depth_encoder": schemas["depth_encoder"]},
            "action_bounds": copy.deepcopy(config["diffusion"]["action_bounds"]),
        }
        profile = validate_base_checkpoint_payload(depth_payload)
        self.assertEqual(
            (profile.name, profile.format_version), ("canonical_reverse_base", 5)
        )
        for task_id in (None, "Unitree-G1-Rough"):
            malformed = copy.deepcopy(depth_payload)
            if task_id is None:
                malformed["resolved_config"].pop("task_id")
            else:
                malformed["resolved_config"]["task_id"] = task_id
            malformed["resolved_config"].pop("perception")
            malformed["resolved_config"]["contract"].pop("camera_shape", None)
            with self.subTest(task_id=task_id), self.assertRaises(ValueError):
                validate_base_checkpoint_payload(malformed)

    def test_exact_identity_table_supports_synthetic_v4_without_forward_runtime(
        self,
    ) -> None:
        canonical = CTrudiTrainer(tiny_base_config(), 1, "cpu").checkpoint_payload()
        forward_spec = BaseProfile(
            "forward_base",
            4,
            trainer_factory=lambda *_args: (_ for _ in ()).throw(
                AssertionError("forward runtime")
            ),
            config_validator=lambda config: None,
        )
        with patch.dict(
            base_registry._IDENTITIES, {(4, "forward_base"): forward_spec}, clear=False
        ):
            forward_payload = copy.deepcopy(canonical)
            forward_payload["format_version"] = 4
            forward_payload["profile"] = "forward_base"
            forward_payload["resolved_config"]["algorithm_profile"] = "forward_base"
            self.assertIs(
                validate_base_checkpoint_payload(forward_payload), forward_spec
            )
            crossed_version = copy.deepcopy(forward_payload)
            crossed_version["format_version"] = 3
            with self.assertRaises(ValueError):
                validate_base_checkpoint_payload(crossed_version)
            crossed_profile = copy.deepcopy(forward_payload)
            crossed_profile["profile"] = "canonical_reverse_base"
            with self.assertRaises(ValueError):
                validate_base_checkpoint_payload(crossed_profile)
            crossed_config = copy.deepcopy(forward_payload)
            crossed_config["resolved_config"]["algorithm_profile"] = (
                "canonical_reverse_base"
            )
            with self.assertRaises(ValueError):
                validate_base_checkpoint_payload(crossed_config)

    def test_format_three_actual_save_resume_restores_full_state(self) -> None:
        config = tiny_base_config()
        trainer = CTrudiTrainer(config, 1, "cpu")
        trainer.global_transitions = 17
        trainer.iteration = 3
        trainer.support_restarts = 1
        payload = trainer.checkpoint_payload({"test": "save-resume"})
        with tempfile.TemporaryDirectory() as directory:
            path = __import__("pathlib").Path(directory) / "canonical.pt"
            save_checkpoint(path, payload)
            resumed, loaded_payload = create_base_trainer_from_checkpoint(
                load_checkpoint(path),
                1,
                "cpu",
                restore_rng=False,
                load_training_state=True,
            )
        for section in (
            "actor",
            "reference_actor",
            "critic",
            "auxiliary_predictor",
            "actor_normalizer",
            "critic_normalizer",
        ):
            self.assert_payload_equal(
                payload[section], resumed.checkpoint_payload()[section]
            )
        self.assertEqual(
            payload["actor_optimizer"], resumed.actor_optimizer.state_dict()
        )
        self.assertEqual(
            payload["critic_optimizer"], resumed.critic_optimizer.state_dict()
        )
        self.assertEqual(loaded_payload["metadata"], {"test": "save-resume"})
        self.assertEqual(
            (resumed.global_transitions, resumed.iteration, resumed.support_restarts),
            (17, 3, 1),
        )
        # W-0f section 6.7: an explicit `action_bounds: 1.0` config must produce and
        # resume to state dicts bit-identical to a run with the key absent. This is
        # the strongest end-to-end s=1 no-op proof because it exercises
        # shared.yaml -> config.py -> engine -> DiffusionActor.__init__, not the actor
        # in isolation.
        explicit_config = tiny_base_config()
        explicit_config["diffusion"]["action_bounds"] = 1.0
        torch.manual_seed(5)
        absent = CTrudiTrainer(tiny_base_config(), 1, "cpu")
        torch.manual_seed(5)
        explicit = CTrudiTrainer(explicit_config, 1, "cpu")
        self.assertEqual(
            absent.actor.state_dict().keys(), explicit.actor.state_dict().keys()
        )
        for key, value in absent.actor.state_dict().items():
            self.assertTrue(torch.equal(value, explicit.actor.state_dict()[key]), key)
        with tempfile.TemporaryDirectory() as directory:
            explicit_path = __import__("pathlib").Path(directory) / "explicit_bounds.pt"
            save_checkpoint(
                explicit_path, explicit.checkpoint_payload({"test": "save-resume"})
            )
            resumed_explicit, _ = create_base_trainer_from_checkpoint(
                load_checkpoint(explicit_path),
                1,
                "cpu",
                restore_rng=False,
                load_training_state=True,
            )
        self.assertEqual(resumed_explicit.actor.action_bounds.scalar, 1.0)
        for key, value in absent.actor.state_dict().items():
            self.assertTrue(
                torch.equal(value, resumed_explicit.actor.state_dict()[key]), key
            )


class ActionBoundsCheckpointTests(unittest.TestCase):
    """W-0f section 6.7: the bound travels with the payload and cannot disagree."""

    def _scaled_config(self) -> dict:
        config = tiny_base_config()
        config["diffusion"]["action_bounds"] = 3.5
        return config

    def test_payload_carries_bounds_and_round_trips_through_the_loader(self) -> None:
        trainer = CTrudiTrainer(self._scaled_config(), 1, "cpu")
        payload = trainer.checkpoint_payload()
        self.assertEqual(payload["action_bounds"], 3.5)
        self.assertEqual(payload["resolved_config"]["diffusion"]["action_bounds"], 3.5)
        with tempfile.TemporaryDirectory() as directory:
            path = __import__("pathlib").Path(directory) / "scaled.pt"
            save_checkpoint(path, payload)
            loaded, _ = load_ctrudi_checkpoint(path, "cpu")
        self.assertEqual(loaded.actor.action_bounds.scalar, 3.5)
        self.assertEqual(loaded.actor.bounds_log_det, 29 * math.log(3.5))
        observation = torch.randn(2, 285)
        original = trainer.actor.sample(
            observation, sampler="sde", generator=torch.Generator().manual_seed(3)
        )
        restored = loaded.actor.sample(
            observation, sampler="sde", generator=torch.Generator().manual_seed(3)
        )
        self.assertTrue(torch.equal(original, restored))

    def test_declared_bounds_disagreement_raises_without_importing_torch(self) -> None:
        # Extends the host-light assertion pattern at test_host_light_rejection...:
        # the payload consistency check is pure dict work and must stay torch-free.
        source = """
from trudi.trainers.base.registry import validate_base_checkpoint_payload
payload = {
    "format_version": 3,
    "profile": "canonical_reverse_base",
    "action_bounds": 1.0,
    "resolved_config": {
        "algorithm_profile": "canonical_reverse_base",
        "diffusion": {"action_bounds": 3.5},
    },
}
try:
    validate_base_checkpoint_payload(payload)
except ValueError as error:
    assert "action_bounds" in str(error), error
else:
    raise SystemExit("disagreeing action_bounds unexpectedly accepted")
assert 'torch' not in __import__('sys').modules
assert 'trudi.trainers.base.reverse' not in __import__('sys').modules
assert 'scaldp.trainers.base.reverse' not in __import__('sys').modules
"""
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src") + ":" + str(ROOT)
        result = subprocess.run(
            [sys.executable, "-c", source],
            capture_output=True,
            text=True,
            env=environment,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_v3_payload_without_bounds_validates_and_defaults_to_one(self) -> None:
        payload = CTrudiTrainer(tiny_base_config(), 1, "cpu").checkpoint_payload()
        self.assertNotIn("action_bounds", payload["resolved_config"]["diffusion"])
        profile = validate_base_checkpoint_payload(payload)
        self.assertEqual(
            (profile.name, profile.format_version), ("canonical_reverse_base", 3)
        )
        self.assertEqual(checkpoint_action_bounds(payload), 1.0)
        # Every pre-W-0f payload on disk has the key absent EVERYWHERE; simulate one
        # by dropping the newly written top-level twin and re-validating.
        stale = copy.deepcopy(payload)
        stale.pop("action_bounds")
        self.assertIs(validate_base_checkpoint_payload(stale), profile)
        self.assertEqual(checkpoint_action_bounds(stale), 1.0)


if __name__ == "__main__":
    unittest.main()
