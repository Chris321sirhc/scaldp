"""Actor admission/lifecycle tests, using generated checkpoints and runtime doubles."""

from __future__ import annotations
import copy
import json
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from scaldp.eval.adapters import describe_policy, load_actor, UnsupportedActor
from scaldp.eval.adapters.common import FrozenActor, admit, read_payload, source_recipe
from scaldp.eval.adapters.flat import base_model
from scaldp.eval.interfaces import (
    ActorContext,
    EvalCell,
    FileRef,
    ObservationBatch,
    ResolvedTrial,
    RuntimeOptions,
    RuntimePins,
    plan_batches,
)
from scaldp.eval.protocols.native import build_native_config, describe_config
from scaldp.eval.resolve import resolve_cell
from scaldp.eval.spec import load_suite
from scaldp.training_eval.policy_adapters import sha256

ROOT = Path(__file__).resolve().parents[2]
PINS = RuntimePins(
    "527d205271e10f0f3ec43f87efda4716ecabb6f1",
    "4513b535650b8fc9ab1f33806708bcc80afaea37",
    "sha256:a580149c25606988f17dcc82f1ebff412272348d01a9f4c06444f80940b17ecf",
)


def make_cell(ref, episodes=5, batch_envs=2):
    suite = load_suite(ROOT / "eval/configs/suites/go2-native-stairs-v1.yaml")
    condition = replace(
        suite.conditions["stairs"],
        episodes=episodes,
        batch_envs=batch_envs,
        horizon_steps=5,
    )
    return EvalCell(ref.id, "test", suite.id, ref, condition, 0, episodes, 1.0)


def trial_from_description(ref, desc, episodes=5, batch_envs=2):
    cell = make_cell(ref, episodes, batch_envs)
    cfg = build_native_config(cell)
    world, observation, action = describe_config(cfg, cell)
    return ResolvedTrial(
        cell,
        desc,
        PINS,
        world,
        observation,
        action,
        (),
        {},
        RuntimeOptions(),
        plan_batches(cell),
        lambda n, seed: None,
    )


def guards():
    stack = ExitStack()
    for target, label in (
        ("torch.optim.Adam", "torch.optim.Adam"),
        (
            "scaldp.trainers.storage.rollout.RolloutStorage.__init__",
            "trudi.trainers.storage.rollout.RolloutStorage.__init__",
        ),
        (
            "scaldp.trainers.storage.depth.DepthRolloutStorage.__init__",
            "trudi.trainers.storage.depth.DepthRolloutStorage.__init__",
        ),
        (
            "scaldp.trainers.base.engine.BaseTrainer.__init__",
            "trudi.trainers.base.engine.BaseTrainer.__init__",
        ),
        (
            "scaldp.checkpoints.io.restore_rng_state",
            "trudi.checkpoints.io.restore_rng_state",
        ),
    ):
        stack.enter_context(
            patch(
                target,
                side_effect=AssertionError(
                    "training allocation/restoration forbidden: " + label
                ),
            )
        )
    return stack


def batch(n=2, depth=False):
    x = torch.linspace(-0.2, 0.2, n * (47 if depth else 234)).reshape(n, -1)
    groups = {"actor": x}
    if depth:
        groups["camera"] = torch.linspace(-0.4, 0.4, n * 58 * 87).reshape(n, 1, 58, 87)
    return ObservationBatch(groups, tuple(range(n)))


class GeneratedActorTests(unittest.TestCase):
    def setUp(self):
        from scaldp.eval.interfaces import PolicyRef

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "teacher.pt"
        from scaldp.supervision.ppo import FrozenPpoTeacher

        self.reference = FrozenPpoTeacher(234, 12, [8], torch.nn.ELU).eval()
        from rsl_rl.modules import EmpiricalNormalization

        self.reference.obs_normalizer = EmpiricalNormalization(234).eval()
        self.reference.obs_normalizer._mean.fill_(0.15)
        self.reference.obs_normalizer._std.fill_(0.75)
        self.reference.obs_normalizer._var.fill_(0.75**2)
        self.reference.obs_normalizer.count.fill_(10)
        state = {"mlp." + k: v for k, v in self.reference.mlp.state_dict().items()}
        state.update(
            {
                "obs_normalizer." + k: v
                for k, v in self.reference.obs_normalizer.state_dict().items()
            }
        )
        torch.save({"actor_state_dict": state, "iter": 1}, self.path)
        self.source = self.root / "source.json"
        self.manifest = {
            "contract": {
                "actor_observation_dim": 234,
                "action_dim": 12,
                "control_frequency_hz": 50,
            },
            "trainer": {"num_envs": 2, "rollout_steps_per_env_per_iteration": 3},
            "specialists": {
                "stairs": {
                    "checkpoint": {"sha256": sha256(self.path)},
                    "task_id_as_trained": "Unitree-Go2-Stairs-G1Cmd",
                    "seed": 4,
                    "transitions": 12,
                }
            },
        }
        self.source.write_text(json.dumps(self.manifest))
        self.ref = PolicyRef(
            "scan",
            "ppo_rsl_rl",
            "scan",
            FileRef(self.path, sha256(self.path)),
            "deterministic_mean",
            {
                "training_task_id": "Unitree-Go2-Stairs-G1Cmd",
                "training_seed": 4,
                "transitions": 12,
                "source": FileRef(self.source, sha256(self.source)),
            },
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_generated_ppo_parity_freezing_and_no_training_allocations(self):
        with guards():
            desc = describe_policy(self.ref)
            trial = resolve_cell(make_cell(self.ref), desc, PINS)
            actor = load_actor(self.ref, trial, "cpu")
        before = {k: v.clone() for k, v in actor.model.state_dict().items()}
        actor.reset((0, 1))
        obs = batch()
        for active in ((0, 1), (1,)):
            actual = actor.act(obs, ActorContext("scan", active, 0, {}))
            expected = self.reference(obs.groups["actor"])
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            actor.reset((0,))
        self.assertFalse(actual.requires_grad)
        self.assertTrue(
            all(
                not p.requires_grad and p.grad is None for p in actor.model.parameters()
            )
        )
        self.assertTrue(
            all(torch.equal(before[k], v) for k, v in actor.model.state_dict().items())
        )
        actor.close()
        with self.assertRaises(RuntimeError):
            actor.act(obs, ActorContext("scan", (0, 1), 0, {}))

    def test_wrong_or_missing_hash_is_refused_before_deserialization(self):
        for value in ("", "0" * 64, None):
            with (
                self.subTest(value=value),
                patch("torch.load", side_effect=AssertionError("must not deserialize")),
            ):
                with self.assertRaises(ValueError):
                    describe_policy(
                        replace(self.ref, checkpoint=FileRef(self.path, value))
                    )
        with self.assertRaises(ValueError):
            describe_policy(
                replace(
                    self.ref,
                    provenance={
                        **self.ref.provenance,
                        "source": FileRef(self.source, "0" * 64),
                    },
                )
            )

    def test_missing_normalizer_is_not_replaced_with_identity(self):
        payload = read_payload(self.ref)
        payload["actor_state_dict"] = {
            k: v
            for k, v in payload["actor_state_dict"].items()
            if not k.startswith("obs_normalizer.")
        }
        with patch("scaldp.eval.adapters.read_payload", return_value=payload):
            with self.assertRaisesRegex(ValueError, "normalizer"):
                describe_policy(self.ref)

    def test_source_task_seed_budget_and_sampler_are_checked(self):
        cases = [
            {"training_task_id": "Unitree-Go2-Slopes-G1Cmd"},
            {"training_seed": 3},
            {"transitions": 11},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                describe_policy(
                    replace(self.ref, provenance={**self.ref.provenance, **change})
                )
        with self.assertRaises(ValueError):
            describe_policy(replace(self.ref, sampling="sde"))

    def test_target_schema_history_joint_robot_rate_refusals(self):
        desc = describe_policy(self.ref)
        trial = trial_from_description(self.ref, desc)
        changes = []
        obs = copy.deepcopy(dict(trial.observation))
        obs["schema_version"] = 99
        changes.append(replace(trial, observation=obs))
        obs = copy.deepcopy(dict(trial.observation))
        obs["manager"] = {}
        changes.append(replace(trial, observation=obs))
        obs = copy.deepcopy(dict(trial.observation))
        actor = dict(obs["manager"]["actor"])
        fields = dict(actor["fields"])
        fields["terms"] = dict(reversed(tuple(fields["terms"].items())))
        actor["fields"] = fields
        obs["manager"] = {**obs["manager"], "actor": actor}
        changes.append(replace(trial, observation=obs))
        action = dict(trial.action)
        action["joint_order"] = tuple(reversed(action["joint_order"]))
        changes.append(replace(trial, action=action))
        changes.append(
            replace(
                trial,
                cell=replace(
                    trial.cell, condition=replace(trial.cell.condition, robot="g1")
                ),
            )
        )
        changes.append(
            replace(
                trial,
                cell=replace(
                    trial.cell, condition=replace(trial.cell.condition, control_hz=60)
                ),
            )
        )
        for changed in changes:
            with (
                self.subTest(changed=changed),
                self.assertRaises((ValueError, KeyError)),
            ):
                admit(self.ref, changed, desc)

    def test_group_env_order_privileged_context_reset_and_active_guards(self):
        desc = describe_policy(self.ref)
        actor = load_actor(self.ref, trial_from_description(self.ref, desc), "cpu")
        obs = batch()
        for bad, context in (
            (replace(obs, env_ids=(1, 0)), ActorContext("scan", (0, 1), 0, {})),
            (obs, ActorContext("scan", (0, 1), 0, {"oracle_labels": object()})),
            (obs, ActorContext("scan", (0, 1), 7, {})),
        ):
            with self.assertRaises(ValueError):
                actor.act(bad, context)
        for ids in ((-1,), (2,), (1, 1)):
            with self.assertRaises(ValueError):
                actor.reset(ids)
        actor.close()

    def test_stub_loaders_remain_unsupported(self):
        for name in ("dppo", "lerobot_bc", "moe_teacher", "unknown"):
            with self.subTest(name=name), self.assertRaises(UnsupportedActor):
                describe_policy(replace(self.ref, loader=name))


class BaseConstructorTests(unittest.TestCase):
    def fixture(self, config_path="configs/trudi/candidate_a_go2_mixed_zero_kd.yaml"):
        from scaldp.config import load_config
        from scaldp.trainers.base import create_base_trainer

        config = load_config(ROOT / config_path)
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        if "guided_distillation" in config:
            config["guided_distillation"]["lambda"] = 0.0
        config["network"].update(
            actor_width=8,
            actor_layers=1,
            critic_width=8,
            critic_atoms=5,
            auxiliary_feature_dim=4,
        )
        trainer = create_base_trainer(config, 1, "cpu")
        trainer.actor_normalizer.mean.fill_(0.2)
        trainer.actor_normalizer.var.fill_(0.5)
        trainer.actor_normalizer.count.fill_(11)
        return trainer, trainer.checkpoint_payload()

    def test_canonical_forward_gaussian_depth_model_and_normalizer_parity(self):
        paths = (
            "configs/trudi/candidate_a_go2_mixed_zero_kd.yaml",
            "configs/trudi/forward.yaml",
            "configs/trudi/candidate_a_go2_mixed_gaussian_zero_kd.yaml",
            "configs/trudi/final_go2_depth_mixed_trudi_zero_kd.yaml",
        )
        for path in paths:
            with self.subTest(path=path):
                trainer, payload = self.fixture(path)
                with guards():
                    model, normalizer, profile, _ = base_model(payload, "cpu")
                width = (
                    5093
                    if "depth" in path
                    else payload["resolved_config"]["contract"]["actor_observation_dim"]
                )
                obs = torch.linspace(-0.2, 0.2, 2 * width).reshape(2, width)
                torch.testing.assert_close(
                    normalizer(obs), trainer.actor_normalizer(obs), atol=0, rtol=0
                )
                for sampler in ("ode", "sde"):
                    with torch.inference_mode():
                        expected = trainer.actor.sample(
                            trainer.actor_normalizer(obs),
                            sampler=sampler,
                            generator=torch.Generator().manual_seed(17),
                        )
                        actual = model.sample(
                            normalizer(obs),
                            sampler=sampler,
                            generator=torch.Generator().manual_seed(17),
                        )
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertFalse(normalizer.updates_enabled)
                mean = normalizer.mean.clone()
                normalizer.update(obs)
                self.assertTrue(torch.equal(mean, normalizer.mean))

    def test_legacy_v1_v2_model_graph_and_sampler_parity(self):
        from scaldp.policies.diffusion import DiffusionActor, DUAL_PARAMETER_KEYS
        from scaldp.observations.normalizer import EmpiricalNormalizer

        _, payload = self.fixture()
        c = payload["resolved_config"]
        k, n, d = c["contract"], c["network"], c["diffusion"]
        for version in (1, 2):
            old = DiffusionActor(
                k["actor_observation_dim"],
                k["action_dim"],
                d["steps"],
                d["initial_std"],
                n["actor_width"],
                n["actor_layers"],
                legacy=True,
                legacy_duals=version == 2,
            )
            payload["actor"] = old.state_dict()
            payload["format_version"] = version
            payload.pop("profile", None)
            with guards():
                model, normalizer, _, _ = base_model(payload, "cpu")
            obs = torch.full((2, 234), 0.3)
            for sampler in ("ode", "sde"):
                with torch.inference_mode():
                    expected = old.sample(
                        normalizer(obs),
                        sampler=sampler,
                        generator=torch.Generator().manual_seed(17),
                    )
                    actual = model.sample(
                        normalizer(obs),
                        sampler=sampler,
                        generator=torch.Generator().manual_seed(17),
                    )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_profile_architecture_normalizer_corruption_refused(self):
        _, payload = self.fixture()
        for key, value in (
            ("profile", "unknown"),
            ("format_version", 99),
            ("score_architecture", {}),
            ("actor_normalizer", {}),
        ):
            bad = {**payload, key: value}
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                base_model(bad, "cpu")

    def test_private_rng_advances_and_reset_does_not_reseed(self):
        _, payload = self.fixture()
        model, normalizer, _, _ = base_model(payload, "cpu")
        from scaldp.eval.interfaces import PolicyDescription, PolicyRef

        ref = PolicyRef(
            "base",
            "ctrudi",
            "scan",
            FileRef(Path("/unused"), "0" * 64),
            "sde",
            {"training_task_id": "Unitree-Go2-Stairs-G1Cmd"},
        )
        spec, _, obs, action = source_recipe(ref)
        desc = PolicyDescription(
            "base",
            "go2",
            ref.provenance["training_task_id"],
            "scan",
            obs,
            action,
            50,
            (),
            {},
            {},
            "sde",
            {},
        )
        trial = trial_from_description(ref, desc)
        actor = FrozenActor(
            trial,
            model,
            lambda g, c, r: model.sample(
                normalizer(g["actor"]), sampler="sde", generator=r
            ),
            normalizer=normalizer,
        )
        expected_rng = torch.Generator().manual_seed(0)
        observations = batch()
        for active in ((0, 1), (1,)):
            actual = actor.act(observations, ActorContext("base", active, 0, {}))
            with torch.inference_mode():
                expected = model.sample(
                    normalizer(observations.groups["actor"]),
                    sampler="sde",
                    generator=expected_rng,
                )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            actor.reset((0,))
        # New batch gets seed 1, independent of the previous batch's draws.
        actual = actor.act(observations, ActorContext("base", (0, 1), 1, {}))
        with torch.inference_mode():
            expected = model.sample(
                normalizer(observations.groups["actor"]),
                sampler="sde",
                generator=torch.Generator().manual_seed(1),
            )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # Final short batch keeps full env-index order for its one trial.
        actor.reset((0,))
        actual = actor.act(batch(1), ActorContext("base", (0,), 2, {}))
        self.assertEqual(actual.shape, (1, 12))
        actor.close()


class SourceOverrideTests(BaseConstructorTests):
    # Constructor parity belongs to BaseConstructorTests; keep this class's
    # source-admission tests distinct in the evidence log.
    test_canonical_forward_gaussian_depth_model_and_normalizer_parity = None
    test_legacy_v1_v2_model_graph_and_sampler_parity = None
    test_profile_architecture_normalizer_corruption_refused = None
    test_private_rng_advances_and_reset_does_not_reseed = None

    def prepared(self):
        from scaldp.eval.interfaces import PolicyRef

        _, payload = self.fixture()
        ref = PolicyRef(
            "base",
            "ctrudi",
            "scan",
            FileRef(Path("/unused"), "0" * 64),
            "ode",
            {
                "training_task_id": "Unitree-Go2-Rough-G1Cmd",
                "training_seed": payload["resolved_config"]["seed"],
                "transitions": 0,
            },
        )
        spec, cfg, observation, action = source_recipe(ref)
        c = payload["resolved_config"]
        t = c["guided_distillation"]["teacher"]
        t.update(
            joint_order=action["joint_order"],
            action_scale=action["resolved_scale"],
            action_offset=action["resolved_offset"],
            action_term=action["term"],
        )
        c["diffusion"]["action_bounds"]["joints"] = action["joint_order"]
        return ref, payload, spec, action

    def test_recorded_source_task_order_action_rate_and_dimensions_fail(self):
        from scaldp.eval.adapters.flat import validate_base_source

        ref, payload, spec, action = self.prepared()
        validate_base_source(ref, payload, spec, action)
        changes = (
            ("task_id", "Unitree-Go2-Stairs-G1Cmd"),
            ("contract.control_frequency_hz", 60),
            ("contract.actor_observation_dim", 233),
            (
                "guided_distillation.teacher.joint_order",
                list(reversed(action["joint_order"])),
            ),
            ("guided_distillation.teacher.action_scale", [0.5] * 12),
            ("guided_distillation.teacher.action_offset", [0.0] * 12),
        )
        for path, value in changes:
            bad = copy.deepcopy(payload)
            owner = bad["resolved_config"]
            for key in path.split(".")[:-1]:
                owner = owner[key]
            owner[path.split(".")[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_base_source(ref, bad, spec, action)

    def test_source_actor_overrides_unknown_layouts_are_explicitly_unsupported(self):
        from scaldp.eval.adapters.flat import validate_base_source

        ref, payload, spec, action = self.prepared()
        for owner, key, value in (
            ("resolved_config", "history", 2),
            ("metadata", "actor_observation_signature", {}),
            (
                "resolved_config",
                "observation_overrides",
                {"actor": {"history_length": 2}},
            ),
            (
                "metadata",
                "action_schema",
                {"joint_order": list(reversed(action["joint_order"]))},
            ),
        ):
            bad = copy.deepcopy(payload)
            bad.setdefault(owner, {})[key] = value
            with self.subTest(key=key), self.assertRaises(UnsupportedActor):
                validate_base_source(ref, bad, spec, action)

    def test_recorded_repr_or_structured_history_and_action_overrides_are_checked(self):
        from scaldp.eval.adapters.flat import validate_base_source
        from scaldp.eval.adapters.common import plain_recipe
        from mjlab.tasks.registry import load_env_cfg

        ref, payload, spec, action = self.prepared()
        cfg = load_env_cfg(ref.provenance["training_task_id"], play=False)
        payload["metadata"] = {
            "resolved_environment_config": {
                "type": type(cfg).__module__ + "." + type(cfg).__qualname__,
                "repr": repr(cfg),
            }
        }
        validate_base_source(ref, payload, spec, action)
        # A same-width change to history or action scale fails independently of weights.
        bad = copy.deepcopy(payload)
        bad["metadata"]["resolved_environment_config"]["repr"] = repr(cfg).replace(
            "history_length=1,", "history_length=2,"
        )
        with self.assertRaises(ValueError):
            validate_base_source(ref, bad, spec, action)
        bad = copy.deepcopy(payload)
        bad["metadata"]["resolved_environment_config"]["repr"] = repr(cfg).replace(
            "scale=0.25", "scale=0.5"
        )
        with self.assertRaises(ValueError):
            validate_base_source(ref, bad, spec, action)
        for key in ("observations", "actions"):
            bad = copy.deepcopy(payload)
            bad["resolved_config"][key] = plain_recipe(getattr(cfg, key))
            if key == "observations":
                bad["resolved_config"][key]["actor"]["history_length"] = 2
            else:
                bad["resolved_config"][key]["joint_pos"]["scale"] = 0.5
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_base_source(ref, bad, spec, action)

    def test_malformed_learned_base_normalizers_fail(self):
        _, payload = self.fixture()
        for key, value in (
            ("mean", torch.zeros(233)),
            ("var", torch.full((234,), -1.0)),
            ("mean", torch.full((234,), float("nan"))),
            ("count", torch.ones(1)),
            ("count", torch.tensor(-1.0)),
            ("var", torch.ones(234, dtype=torch.long)),
        ):
            bad = {
                **payload,
                "actor_normalizer": {**payload["actor_normalizer"], key: value},
            }
            with self.subTest(key=key), self.assertRaises(ValueError):
                base_model(bad, "cpu")


class OracleTests(GeneratedActorTests):
    test_generated_ppo_parity_freezing_and_no_training_allocations = None
    test_wrong_or_missing_hash_is_refused_before_deserialization = None
    test_missing_normalizer_is_not_replaced_with_identity = None
    test_source_task_seed_budget_and_sampler_are_checked = None
    test_target_schema_history_joint_robot_rate_refusals = None
    test_group_env_order_privileged_context_reset_and_active_guards = None
    test_stub_loaders_remain_unsupported = None

    def oracle_ref(self):
        from scaldp.eval.interfaces import PolicyRef

        state = torch.load(self.path, weights_only=False)
        second = self.root / "slopes.pt"
        # Generated second expert, never a copy of a dispatched real artifact.
        state["actor_state_dict"]["mlp.2.bias"] = torch.full((12,), 3.0)
        torch.save(state, second)
        self.manifest["specialists"]["slopes"] = {
            **self.manifest["specialists"]["stairs"],
            "checkpoint": {"sha256": sha256(second)},
            "task_id_as_trained": "Unitree-Go2-Slopes-G1Cmd",
        }
        self.source.write_text(json.dumps(self.manifest))
        source = {"path": str(self.source), "sha256": sha256(self.source)}
        experts = [
            {
                "family": family,
                "checkpoint": {"path": str(path), "sha256": sha256(path)},
                "source": source,
                "training_task_id": task,
                "training_seed": 4,
                "transitions": 12,
            }
            for family, path, task in (
                ("stairs", self.path, "Unitree-Go2-Stairs-G1Cmd"),
                ("slopes", second, "Unitree-Go2-Slopes-G1Cmd"),
            )
        ]
        path = self.root / "oracle.json"
        path.write_text(
            json.dumps(
                {
                    "schema": "eval-oracle/v1",
                    "experts": experts,
                    "action_mode": "unclipped",
                }
            )
        )
        return PolicyRef(
            "oracle",
            "oracle_ppo",
            "scan",
            FileRef(path, sha256(path)),
            "deterministic_mean",
            {
                **self.ref.provenance,
                "source": FileRef(self.source, sha256(self.source)),
            },
        )

    def test_family_name_remapping_subsets_and_optimizer_storage_nonconstruction(self):
        ref = self.oracle_ref()
        with guards():
            desc = describe_policy(ref)
            trial = trial_from_description(ref, desc)
            actor = load_actor(ref, trial, "cpu")
        self.assertEqual(desc.required_capabilities, ("oracle_labels",))
        obs = batch()
        for names, labels in (
            (("slopes", "stairs"), [0, 1]),
            (("stairs",), [0, 0]),
            (("slopes",), [0, 0]),
        ):
            context = ActorContext(
                "oracle",
                (0, 1),
                0,
                {"oracle_labels": {"families": names, "labels": torch.tensor(labels)}},
            )
            result = actor.act(obs, context)
            for i, index in enumerate(labels):
                expected = actor.model.teachers[names[index]](
                    obs.groups["actor"][i : i + 1]
                )[0]
                torch.testing.assert_close(result[i], expected, atol=1e-7, rtol=1e-7)
        actor.close()

    def test_oracle_missing_unknown_duplicate_out_of_range_context_refused(self):
        ref = self.oracle_ref()
        desc = describe_policy(ref)
        actor = load_actor(ref, trial_from_description(ref, desc), "cpu")
        obs = batch()
        values = (
            {},
            {"families": ["waves"], "labels": torch.tensor([0, 0])},
            {"families": ["stairs", "stairs"], "labels": torch.tensor([0, 1])},
            {"families": ["stairs"], "labels": torch.tensor([0, 1])},
            {"families": ["stairs"], "labels": torch.tensor([0.0, 0.0])},
        )
        for value in values:
            capabilities = {} if not value else {"oracle_labels": value}
            with self.subTest(value=value), self.assertRaises(ValueError):
                actor.act(obs, ActorContext("oracle", (0, 1), 0, capabilities))
        actor.close()

    def test_ordinary_actor_never_receives_privileged_context(self):
        desc = describe_policy(self.ref)
        actor = load_actor(self.ref, trial_from_description(self.ref, desc), "cpu")
        self.assertEqual(desc.required_capabilities, ())
        with self.assertRaises(ValueError):
            actor.act(
                batch(),
                ActorContext(
                    "scan",
                    (0, 1),
                    0,
                    {
                        "oracle_labels": {
                            "families": ["stairs"],
                            "labels": torch.tensor([0, 0]),
                        }
                    },
                ),
            )
        actor.close()

    def test_malformed_ppo_normalizer_statistics_refused(self):
        payload = read_payload(self.ref)
        for key, value in (
            ("_mean", torch.zeros(1, 233)),
            ("_var", torch.full((1, 234), -1.0)),
            ("_std", torch.full((1, 234), float("nan"))),
            ("count", torch.ones(1)),
        ):
            bad = {
                **payload,
                "actor_state_dict": {
                    **payload["actor_state_dict"],
                    "obs_normalizer." + key: value,
                },
            }
            with patch("scaldp.eval.adapters.read_payload", return_value=bad):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    describe_policy(self.ref)
