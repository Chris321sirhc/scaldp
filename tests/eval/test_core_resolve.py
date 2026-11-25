"""Native CPU config checks only; no simulator or checkpoint execution."""

import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from scaldp.eval.interfaces import PolicyDescription, RuntimeOptions
from scaldp.eval.protocols.native import (
    build_native_config,
    config_facts,
    describe_config,
    facts,
    NativeRuntime,
    actor_observation_signature,
)
from scaldp.eval.resolve import resolve_cell, verify_facts
from scaldp.eval.spec import expand_cells, load_spec, load_suite
from .test_core_spec import write_pair


class CoreResolveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.spec = load_spec(write_pair(cls.temp.name))
        cls.cells = expand_cells(cls.spec, load_suite(cls.spec.suite.path))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def descriptor(self, cell):
        cfg = build_native_config(cell)
        world, obs, action = describe_config(cfg, cell)
        return PolicyDescription(
            cell.policy.id,
            cell.condition.robot,
            cell.policy.provenance["training_task_id"],
            cell.policy.observation_profile,
            actor_observation_signature(obs),
            action,
            cell.condition.control_hz,
            (),
            {"training_defaults": "opaque to EF1"},
            {},
            cell.policy.sampling,
            {},
        )

    def test_all_native_rows_profiles_resolve_without_env_allocation(self):
        with patch(
            "mjlab.envs.ManagerBasedRlEnv",
            side_effect=AssertionError("simulator forbidden"),
        ):
            for cell in self.cells:
                with self.subTest(cell=cell.id):
                    p = self.descriptor(cell)
                    trial = resolve_cell(cell, p, self.spec.runtime)
                    self.assertEqual(
                        trial.observation["groups"], p.observation["groups"]
                    )
                    self.assertEqual(
                        trial.provenance["training_task_id"],
                        cell.policy.provenance["training_task_id"],
                    )
                    band = trial.world["scene"]["terrain"]["fields"][
                        "terrain_generator"
                    ]["fields"]["difficulty_range"]
                    self.assertAlmostEqual(band[0], cell.row / 10)
                    self.assertEqual(len(trial.action["joint_order"]), 12)
                    self.assertFalse(trial.world["curriculum"])

    def test_training_defaults_cannot_change_world(self):
        cell = self.cells[0]
        p = self.descriptor(cell)
        a = resolve_cell(cell, p, self.spec.runtime)
        b = resolve_cell(
            cell,
            replace(
                p,
                architecture={
                    "terrain": "anything",
                    "reward": 99,
                    "commands": "anything",
                },
            ),
            self.spec.runtime,
        )
        self.assertEqual(a.world, b.world)
        self.assertEqual(a.observation, b.observation)
        self.assertEqual(a.action, b.action)

    def test_device_is_explicit_and_cpu_resolution_remains_simulation_free(self):
        cell = self.cells[0]
        p = self.descriptor(cell)
        with patch(
            "mjlab.envs.ManagerBasedRlEnv",
            side_effect=AssertionError("simulation forbidden"),
        ):
            cpu = resolve_cell(cell, p, self.spec.runtime)
            gpu = resolve_cell(
                cell, p, self.spec.runtime, runtime_options=RuntimeOptions("cuda:2")
            )
        self.assertEqual(cpu.world, gpu.world)
        self.assertEqual(gpu.runtime_options.device, "cuda:2")
        self.assertEqual(gpu.provenance["physics_device"], "cuda:2")
        with (
            patch("mjlab.envs.ManagerBasedRlEnv") as constructor,
            patch(
                "scaldp.envs.instrumentation.make_e3_snapshot_env_class",
                side_effect=lambda base: base,
            ),
        ):
            constructor.side_effect = lambda cfg, **kwargs: SimpleNamespace(
                cfg=cfg, num_envs=2, step_dt=0.02
            )
            gpu.runtime_factory(2, 3)
            self.assertEqual(constructor.call_args.kwargs["device"], "cuda:2")
            self.assertEqual(constructor.call_args.args[0].seed, 3)

    def test_world_drift_in_reward_command_actions_terrain_event_termination_sensor_refused(
        self,
    ):
        cell = self.cells[0]
        p = self.descriptor(cell)
        changes = [
            lambda c: setattr(next(iter(c.rewards.values())), "weight", 123),
            lambda c: setattr(c.commands["twist"].ranges, "lin_vel_x", (5.0, 6.0)),
            lambda c: setattr(c.actions["joint_pos"], "scale", 99.0),
            lambda c: setattr(c.scene.terrain.terrain_generator, "num_cols", 7),
            lambda c: c.events.clear(),
            lambda c: c.terminations.clear(),
            lambda c: c.observations["actor"].terms.clear(),
        ]
        for change in changes:
            cfg = build_native_config(cell)
            change(cfg)
            with (
                self.subTest(change=change),
                patch("scaldp.eval.resolve.build_native_config", return_value=cfg),
            ):
                with self.assertRaises(ValueError):
                    resolve_cell(cell, p, self.spec.runtime)

    def test_policy_mismatch_robot_rate_schema_actions_sampler_capability(self):
        cell = self.cells[0]
        p = self.descriptor(cell)
        for kwargs in (
            {"robot": "g1"},
            {"control_hz": 60},
            {"observation": {}},
            {"action": {}},
            {"sampler": "sde"},
            {"required_capabilities": ("oracle_labels",)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                resolve_cell(cell, replace(p, **kwargs), self.spec.runtime)
        with self.assertRaises(ValueError):
            resolve_cell(cell, p, replace(self.spec.runtime, env_commit="0" * 40))

    def test_actual_config_mismatch_fails_closed(self):
        from types import SimpleNamespace

        cell = self.cells[0]
        cfg = build_native_config(cell)
        frozen = config_facts(cfg)
        cfg.events.clear()
        with patch("mjlab.envs.ManagerBasedRlEnv") as constructor:
            with self.assertRaisesRegex(ValueError, "actual environment config drift"):
                NativeRuntime(
                    cfg,
                    cell.condition.observation_profiles[
                        cell.policy.observation_profile
                    ]["task_id"],
                    frozen,
                    env_type=constructor,
                    device="cpu",
                )
            constructor.assert_not_called()

    def test_plain_ant_config_no_strata_or_twist(self):
        import yaml
        from scaldp.eval.interfaces import EvalCell, FileRef, PolicyRef

        suite = load_suite(
            Path(__file__).resolve().parents[2] / "eval/configs/suites/ant-flat-v1.yaml"
        )
        c = suite.conditions["flat"]
        p = PolicyRef(
            "ant",
            "ppo_rsl_rl",
            "state",
            FileRef(Path("/unopened"), "0" * 64),
            "deterministic_mean",
            {"training_task_id": "Ant-Flat"},
        )
        cell = EvalCell("ant", "ant", suite.id, p, c, None, c.episodes, 1.0)
        cfg = build_native_config(cell)
        world, obs, action = describe_config(cfg, cell)
        self.assertEqual(obs["groups"], {"actor": [48]})
        self.assertEqual(action["dimension"], 8)
        self.assertIsNone(cfg.scene.terrain.terrain_generator)
        self.assertNotIn("twist", cfg.commands)
        desc = PolicyDescription(
            "ant",
            "ant",
            "Ant-Flat",
            "state",
            actor_observation_signature(obs),
            action,
            60,
            (),
            {},
            {},
            "deterministic_mean",
            {},
        )
        trial = resolve_cell(cell, desc, self.spec.runtime)
        self.assertNotIn("fall", trial.capabilities)

    def test_go2_joint_descriptor_matches_live_mjlab_resolver_under_both_order_flags(
        self,
    ):
        import mjlab.tasks, src.tasks
        from mjlab.entity import Entity
        from mjlab.envs.mdp.actions.actions import BaseAction
        from mjlab.tasks.registry import load_env_cfg
        from scaldp.tasks import get_task_spec

        task = "Unitree-Go2-Rough-G1Cmd"
        cfg = load_env_cfg(task, play=True)
        spec = get_task_spec(task)
        term = cfg.actions[spec.action_term]
        # These selectors would group hip/thigh/calf if the JOINT branch ever
        # starts forwarding preserve_order to find_joints. Pinned source:
        # mjlab/envs/mdp/actions/actions.py:100-101 calls the Entity resolver
        # without that flag; see action-descriptor/mjlab-source-lines.log.
        term.actuator_names = (".*hip.*", ".*thigh.*", ".*calf.*")
        entity = Entity(cfg.scene.entities["robot"])
        expected = [
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
        ]
        for preserve_order in (False, True):
            term.preserve_order = preserve_order
            live_ids, live_names = BaseAction._find_targets(
                SimpleNamespace(_entity=entity), term
            )
            helper_ids, helper_names = entity.find_joints_by_actuator_names(
                term.actuator_names
            )
            self.assertEqual((live_ids, live_names), (helper_ids, helper_names))
            self.assertEqual(live_names, expected)
            cell = next(c for c in self.cells if c.policy.id == "scan" and c.row == 0)
            cfg.actions[spec.action_term] = term
            _, _, action = describe_config(cfg, cell)
            self.assertEqual(action["joint_order"], expected)
            self.assertEqual(action["preserve_order"], preserve_order)

    def test_go2_pinned_joint_actuator_offset_and_scale_order(self):
        cell = next(c for c in self.cells if c.policy.id == "scan" and c.row == 0)
        action = describe_config(build_native_config(cell), cell)[2]
        self.assertEqual(
            action["joint_order"],
            [
                "FL_hip_joint",
                "FL_thigh_joint",
                "FL_calf_joint",
                "FR_hip_joint",
                "FR_thigh_joint",
                "FR_calf_joint",
                "RL_hip_joint",
                "RL_thigh_joint",
                "RL_calf_joint",
                "RR_hip_joint",
                "RR_thigh_joint",
                "RR_calf_joint",
            ],
        )
        self.assertEqual(action["actuator_order"], action["joint_order"])
        self.assertEqual(action["resolved_scale"], [0.25] * 12)
        self.assertEqual(
            action["resolved_offset"],
            [-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8],
        )
        self.assertEqual(
            action["preserve_order"],
            bool(build_native_config(cell).actions["joint_pos"].preserve_order),
        )

    def test_ant_joint_action_uses_natural_entity_order(self):
        from mjlab.entity import Entity
        from mjlab.envs.mdp.actions.actions import BaseAction
        from mjlab.tasks.registry import load_env_cfg
        from scaldp.tasks import get_task_spec
        from scaldp.eval.interfaces import EvalCell, FileRef, PolicyRef

        task = "Ant-Flat"
        cfg = load_env_cfg(task, play=True)
        spec = get_task_spec(task)
        term = cfg.actions[spec.action_term]
        entity = Entity(cfg.scene.entities["robot"])
        ids, names = BaseAction._find_targets(SimpleNamespace(_entity=entity), term)
        self.assertEqual(
            names,
            [
                "hip_1",
                "ankle_1",
                "hip_2",
                "ankle_2",
                "hip_3",
                "ankle_3",
                "hip_4",
                "ankle_4",
            ],
        )
        suite = load_suite(
            Path(__file__).resolve().parents[2] / "eval/configs/suites/ant-flat-v1.yaml"
        )
        condition = suite.conditions["flat"]
        policy = PolicyRef(
            "ant",
            "ppo_rsl_rl",
            "state",
            FileRef(Path("/unopened"), "0" * 64),
            "deterministic_mean",
            {"training_task_id": task},
        )
        cell = EvalCell(
            "ant", "ant", suite.id, policy, condition, None, condition.episodes, 1.0
        )
        _, _, action = describe_config(cfg, cell)
        self.assertEqual(action["joint_order"], names)
        self.assertEqual(action["actuator_order"], names)
        self.assertEqual(len(ids), 8)

    def test_joint_action_dict_scale_and_offset_use_joint_selectors(self):
        cell = next(c for c in self.cells if c.policy.id == "scan" and c.row == 0)
        cfg = build_native_config(cell)
        term = cfg.actions["joint_pos"]
        term.scale = {"FL_hip_joint": 0.5, ".*thigh_joint": 0.75}
        term.offset = {"FL_thigh_joint": 0.2, "RR_calf_joint": -0.4}
        term.use_default_offset = False
        action = describe_config(cfg, cell)[2]
        self.assertEqual(
            action["resolved_scale"],
            [0.5, 0.75, 1.0, 1.0, 0.75, 1.0, 1.0, 0.75, 1.0, 1.0, 0.75, 1.0],
        )
        self.assertEqual(
            action["resolved_offset"],
            [0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.4],
        )

    def test_joint_action_rejects_duplicate_mismatched_and_unsupported_selectors(self):
        cell = next(c for c in self.cells if c.policy.id == "scan" and c.row == 0)
        for selectors, message in (
            ((".*", ".*"), "duplicate"),
            ((".*hip.*",), "registered coordinates"),
        ):
            cfg = build_native_config(cell)
            cfg.actions["joint_pos"].actuator_names = selectors
            with (
                self.subTest(selectors=selectors),
                self.assertRaisesRegex(ValueError, message),
            ):
                describe_config(cfg, cell)
        cfg = build_native_config(cell)
        cfg.actions["joint_pos"].transmission_type = "tendon"
        with self.assertRaisesRegex(ValueError, "unsupported action transmission"):
            describe_config(cfg, cell)
        cfg = build_native_config(cell)
        cfg.actions["joint_pos"].scale = {"no_such_joint": 0.5}
        with self.assertRaises(ValueError):
            describe_config(cfg, cell)

    def test_serializer_no_repr_fallback(self):
        with self.assertRaises(TypeError):
            facts(object())
        with self.assertRaises(ValueError):
            facts(float("inf"))

    def test_resolved_fact_maps_are_immutable_and_json_serializable(self):
        import json

        trial = resolve_cell(
            self.cells[0], self.descriptor(self.cells[0]), self.spec.runtime
        )
        with self.assertRaises(TypeError):
            trial.world["curriculum"]["new"] = "bad"
        self.assertTrue(json.dumps(trial.world))

    def test_source_identity_distinct_from_compatible_target(self):
        cell = self.cells[0]
        cell = replace(
            cell,
            policy=replace(
                cell.policy,
                provenance={
                    **cell.policy.provenance,
                    "training_task_id": "explicit-different-source",
                },
            ),
        )
        p = self.descriptor(cell)
        trial = resolve_cell(cell, p, self.spec.runtime)
        self.assertEqual(
            trial.provenance["training_task_id"], "explicit-different-source"
        )
        self.assertNotEqual(
            trial.provenance["target_task_id"], trial.provenance["training_task_id"]
        )
        with self.assertRaises(ValueError):
            resolve_cell(
                cell,
                replace(p, training_task_id="contradictory-source"),
                self.spec.runtime,
            )

    def test_scan_depth_external_world_matches_and_actor_signature_excludes_critic(
        self,
    ):
        scan = next(c for c in self.cells if c.policy.id == "scan" and c.row == 0)
        depth = next(c for c in self.cells if c.policy.id == "depth" and c.row == 0)
        a = resolve_cell(scan, self.descriptor(scan), self.spec.runtime)
        b = resolve_cell(depth, self.descriptor(depth), self.spec.runtime)
        self.assertEqual(a.world, b.world)
        self.assertEqual(a.action, b.action)
        self.assertNotEqual(a.observation, b.observation)
        self.assertNotIn("critic", b.policy.observation["manager"])
        self.assertNotIn(
            "forward_terrain_scan",
            [s["fields"]["name"] for s in b.policy.observation["sensors"]],
        )

    def test_drifted_builder_cannot_change_declared_batch_shape(self):
        cell = self.cells[0]
        p = self.descriptor(cell)
        cfg = build_native_config(cell)
        cfg.scene.num_envs = 7
        with patch("scaldp.eval.resolve.build_native_config", return_value=cfg):
            with self.assertRaisesRegex(ValueError, "native factory recipe"):
                resolve_cell(cell, p, self.spec.runtime)
