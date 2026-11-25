"""Privileged PPO CPU producer round trip and managed native admission."""

import copy
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.eval.interfaces import FileRef, PolicyRef, ObservationBatch, ActorContext
from tests.eval.test_adapters import PINS, make_cell, guards
from tests.trudi.test_privileged_train_task import train_module, FakeEnv

TASK = "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged"
ROOT = Path(__file__).resolve().parents[2]


class PrivilegedPpoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
        from scaldp.eval.preflight import prepare_ppo
        from mjlab.rl import MjlabOnPolicyRunner as OnPolicyRunner
        from tensordict import TensorDict
        from scaldp.training_eval.policy_adapters import sha256

        import src.tasks

        torch.manual_seed(73)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cfg, agent_cfg = load_env_cfg(TASK), load_rl_cfg(TASK)
        intent_cfg = SimpleNamespace(
            env=cfg,
            agent=agent_cfg,
            legacy_eval_resume=False,
            eval_preflight=str(
                ROOT / "configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml"
            ),
        )
        cls.intent = prepare_ppo(TASK, intent_cfg)
        agent = asdict(agent_cfg)
        agent.update(seed=0, num_steps_per_env=4, logger="tensorboard")
        agent["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
        env_record = asdict(cfg)
        env_record["scene"]["num_envs"] = 2
        cls.source_record = json.loads(
            json.dumps(
                {"baseline_config": {"agent": agent, "env": env_record}}, default=str
            )
        )

        class CpuEnv:
            num_envs = 2
            num_actions = 12
            max_episode_length = 1000
            device = "cpu"
            cfg = SimpleNamespace()
            episode_length_buf = torch.zeros(2, dtype=torch.long)
            common_step_counter = 0

            @property
            def unwrapped(self):
                return self

            def get_observations(self):
                rows = torch.randn(2, 1222)
                rows[:, :2] = 0  # Exercise constant and unseen dimensions at inference.
                return TensorDict({"critic": rows}, batch_size=[2])

            def step(self, actions):
                return (
                    self.get_observations(),
                    -actions.square().mean(1),
                    torch.zeros(2, dtype=torch.long),
                    {},
                )

        cls.producer = OnPolicyRunner(
            CpuEnv(), copy.deepcopy(agent), str(cls.root / "train"), "cpu"
        )
        cls.producer.learn(num_learning_iterations=2, init_at_random_ep_len=False)
        cls.path = cls.root / "model_1.pt"
        cls.producer.save(
            str(cls.path),
            infos={
                "privileged_teacher": train_module()._privileged_teacher_stamp(
                    TASK, FakeEnv(), agent
                ),
                "eval_preflight": cls.intent,
            },
        )
        cls.payload = torch.load(cls.path, weights_only=False)
        cls.source = cls.root / "producer.json"
        cls.source.write_text(json.dumps(cls.source_record))
        cls.ref = PolicyRef(
            "privileged",
            "go2_depth_privileged_ppo",
            "depth",
            FileRef(cls.path, sha256(cls.path)),
            "deterministic_mean",
            {
                "training_task_id": TASK,
                "training_seed": 0,
                "transitions": 16,
                "source": FileRef(cls.source, sha256(cls.source)),
            },
        )

    @classmethod
    def tearDownClass(cls):
        cls.producer.logger.writer.close()
        cls.temp.cleanup()

    def construct(self, payload=None, ref=None, source=None):
        from unittest.mock import patch
        from scaldp.eval.adapters.privileged import construct

        with (
            guards(),
            patch(
                "scaldp.inference.adapters.privileged.read_source",
                return_value=source or self.source_record,
            ),
        ):
            return construct(
                ref or self.ref,
                copy.deepcopy(self.payload) if payload is None else payload,
                "cpu",
            )

    def test_real_intent_two_cpu_iterations_and_producer_parity(self):
        from tensordict import TensorDict

        desc, model, _, predict = self.construct()
        rows = torch.randn(2, 1222)
        rows[:, 0] = 0.001
        rows[:, 1] = 2.0
        self.producer.alg.actor.eval()
        with torch.inference_mode():
            expected = self.producer.get_inference_policy()(
                TensorDict({"critic": rows}, batch_size=[2])
            )
            actual = predict({"critic": rows}, None, None)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(
            desc.normalizer["eps"], self.producer.alg.actor.obs_normalizer.eps
        )
        self.assertEqual(desc.normalizer["formula"], "(x-mean)/(std+eps)")
        self.assertEqual(desc.observation["groups"], {"critic": (1222,)})
        self.assertEqual(
            {s["fields"]["name"] for s in desc.observation["sensors"]},
            {"terrain_scan", "forward_terrain_scan"},
        )
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_public_load_admit_and_critic_only_act(self):
        from scaldp.eval.adapters import describe_policy, load_actor
        from scaldp.eval.resolve import resolve_cell

        with guards():
            desc = describe_policy(self.ref)
            trial = resolve_cell(make_cell(self.ref), desc, PINS)
            actor = load_actor(self.ref, trial, "cpu")
        self.assertEqual(trial.observation["groups"], {"critic": (1222,)})
        action = actor.act(
            ObservationBatch({"critic": torch.randn(2, 1222)}, (0, 1)),
            ActorContext("privileged", (0, 1), 0, {}),
        )
        self.assertTrue(torch.isfinite(action).all())
        actor.close()

    def test_cli_run_naming_with_real_loaded_description(self):
        # eval.cli.run calls this naming function with the admitted description
        # before load_actor; exercise the real loader rather than a synthetic family.
        from scaldp.eval.publish import naming
        from scaldp.eval.adapters import describe_policy
        from scaldp.eval.resolve import resolve_cell

        with guards():
            desc = describe_policy(self.ref)
            trial = resolve_cell(make_cell(self.ref), desc, PINS)
        for description in (trial.policy, None):
            with self.subTest(description=description is not None):
                result = naming(trial.cell, description, uid="smoke")
                self.assertEqual(result["algorithm"], "ppo")
                self.assertIn(".ppo-", result["name"])

    def test_refuse_camera_flat_and_wrong_width(self):
        for width in (47, 234, 1221):
            payload = copy.deepcopy(self.payload)
            payload["actor_state_dict"]["mlp.0.weight"] = torch.zeros(512, width)
            with (
                self.subTest(width=width),
                self.assertRaisesRegex(ValueError, "1222-input MLP"),
            ):
                self.construct(payload)
        payload = copy.deepcopy(self.payload)
        del payload["infos"]["privileged_teacher"]
        with self.assertRaisesRegex(ValueError, "stamp"):
            self.construct(payload)

    def test_refuse_producer_drift(self):
        for part, key, value in (
            ("actor", "activation", "relu"),
            ("actor", "class_name", "CNNModel"),
            ("agent", "obs_groups", {"actor": ["actor", "camera"]}),
        ):
            source = copy.deepcopy(self.source_record)
            owner = source["baseline_config"]["agent"]
            if part == "actor":
                owner = owner["actor"]
            owner[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.construct(source=source)
        with self.assertRaisesRegex(ValueError, "transition clock"):
            self.construct(
                ref=replace(
                    self.ref, provenance={**self.ref.provenance, "transitions": 17}
                )
            )
        with self.assertRaisesRegex(ValueError, "source task"):
            self.construct(
                ref=replace(
                    self.ref,
                    provenance={
                        **self.ref.provenance,
                        "training_task_id": "Unitree-Go2-Stairs-G1Cmd",
                    },
                )
            )
        with self.assertRaisesRegex(ValueError, "deterministic_mean"):
            self.construct(ref=replace(self.ref, sampling="ode"))

    def test_normalizer_eps_conflict_and_bad_buffers(self):
        source = copy.deepcopy(self.source_record)
        source["normalizer_eps"] = 0.01
        payload = copy.deepcopy(self.payload)
        payload["normalizer_eps"] = 1e-8
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.construct(payload, source=source)
        for key in ("_std", "_var", "count"):
            payload = copy.deepcopy(self.payload)
            payload["actor_state_dict"]["obs_normalizer." + key].fill_(-1)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "negative"):
                self.construct(payload)

    def test_target_refuses_non_depth_condition(self):
        from scaldp.eval.resolve import resolve_cell

        desc, *_ = self.construct()
        cell = make_cell(self.ref)
        condition = replace(
            cell.condition,
            observation_profiles={
                "scan": {"task_id": "Unitree-Go2-Stairs-G1Cmd", "mode": "bare_unoise"}
            },
        )
        with self.assertRaises((ValueError, KeyError)):
            resolve_cell(replace(cell, condition=condition), desc, PINS)

    def test_explicit_eps_preserved_and_unseen_constant_dims(self):
        payload = copy.deepcopy(self.payload)
        payload["normalizer_eps"] = 1e-8
        del payload["infos"]["eval_preflight"]
        desc, model, _, predict = self.construct(payload)
        self.assertEqual(desc.normalizer["eps"], 1e-8)
        rows = torch.randn(2, 1222)
        rows[:, :2] = 0.001
        with torch.inference_mode():
            expected = model.mlp(
                (rows - model.obs_normalizer._mean) / (model.obs_normalizer._std + 1e-8)
            )
            self.assertTrue(
                torch.equal(predict({"critic": rows}, None, None), expected)
            )

    def test_critic_only_runtime_ignores_camera_and_refuses_bad_width(self):
        from scaldp.eval.protocols.native import NativeRuntime

        runtime = object.__new__(NativeRuntime)
        runtime._scan_teacher = None
        runtime.privileged, runtime.num_envs = True, 2
        runtime.task_spec = SimpleNamespace(camera_shape=(1, 58, 87))
        rows = torch.randn(2, 1222)
        self.assertTrue(
            torch.equal(
                runtime._observations({"critic": rows}, {}).groups["critic"], rows
            )
        )
        with self.assertRaisesRegex(ValueError, "critic input"):
            runtime._observations({"critic": torch.zeros(2, 234)}, {})

    def test_source_critic_scan_and_action_drift_refused(self):
        for kind in ("critic", "scan", "action"):
            source = copy.deepcopy(self.source_record)
            env = source["baseline_config"]["env"]
            if kind == "critic":
                env["observations"]["critic"]["enable_corruption"] = True
            if kind == "scan":
                next(
                    s
                    for s in env["scene"]["sensors"]
                    if s["name"] == "forward_terrain_scan"
                )["max_distance"] = 9
            if kind == "action":
                env["actions"]["joint_pos"]["scale"] = 0.9
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.construct(source=source)

    def test_declaration_admission_preserves_existing_cells(self):
        from tests.eval.test_core_spec import pair_data, write_pair
        from scaldp.eval.spec import (
            load_spec,
            load_suite,
            expand_cells,
            DeclarationError,
        )

        with tempfile.TemporaryDirectory() as directory:
            data = pair_data()
            before = load_spec(write_pair(directory, pair=data))
            old = expand_cells(before, load_suite(before.suite.path))
            data["policies"]["privileged"] = copy.deepcopy(data["policies"]["depth"])
            data["policies"]["privileged"].update(
                loader="go2_depth_privileged_ppo", sampling="deterministic_mean"
            )
            data["policies"]["privileged"]["provenance"]["training_task_id"] = TASK
            data["cells"].append({"policies": ["privileged"], "conditions": ["stairs"]})
            after = load_spec(write_pair(directory, pair=data))
            cells = expand_cells(after, load_suite(after.suite.path))
            self.assertEqual(
                tuple(c for c in cells if c.policy.id != "privileged"), old
            )
            self.assertEqual(len(cells), len(old) + 4)
            for key, value in (("sampling", "ode"), ("observation_profile", "scan")):
                bad = copy.deepcopy(data)
                bad["policies"]["privileged"][key] = value
                with self.subTest(key=key), self.assertRaises(DeclarationError):
                    load_spec(write_pair(directory, pair=bad))
