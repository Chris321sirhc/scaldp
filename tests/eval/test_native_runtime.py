"""CPU construction doubles; these tests never allocate a simulator."""

import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scaldp.eval.protocols.native import (
    NativeRuntime,
    build_native_config,
    config_facts,
)
from scaldp.eval.resolve import resolve_cell
from scaldp.eval.spec import expand_cells, load_spec, load_suite
from . import test_core_resolve
from .test_core_spec import write_pair


class NativeConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.spec = load_spec(write_pair(cls.temp.name))
        cls.cells = expand_cells(cls.spec, load_suite(cls.spec.suite.path))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_constructor_fills_terrain_fields_on_exact_batch_config(self):
        for profile in ("scan", "depth"):
            cell = next(c for c in self.cells if c.policy.id == profile and c.row == 0)
            trial = resolve_cell(
                cell,
                test_core_resolve.CoreResolveTests.descriptor(self, cell),
                self.spec.runtime,
            )
            before = []
            envs = []

            def construct(cfg, *, device):
                before.append(config_facts(cfg))
                # mjlab.scene.scene.Scene._add_terrain, lines 252-253.
                cfg.scene.terrain.num_envs = cfg.scene.num_envs
                cfg.scene.terrain.env_spacing = cfg.scene.env_spacing
                for (
                    sub_cfg
                ) in cfg.scene.terrain.terrain_generator.sub_terrains.values():
                    sub_cfg.size = cfg.scene.terrain.terrain_generator.size
                env = SimpleNamespace(
                    cfg=cfg, num_envs=cfg.scene.num_envs, step_dt=0.02, close=Mock()
                )
                envs.append(env)
                return env

            with (
                self.subTest(profile=profile),
                patch("mjlab.envs.ManagerBasedRlEnv", side_effect=construct),
                patch(
                    "scaldp.envs.instrumentation.make_e3_snapshot_env_class",
                    side_effect=lambda base: base,
                ),
            ):
                for n, seed in ((2, 3), (1, 4)):
                    runtime = trial.runtime_factory(n, seed)
                    self.assertIs(runtime.env, envs[-1])
                    self.assertEqual(runtime.num_envs, n)
                    self.assertEqual(before[-1]["fields"]["seed"], seed)
                    self.assertEqual(
                        before[-1]["fields"]["scene"]["fields"]["num_envs"], n
                    )
                    self.assertNotEqual(before[-1], config_facts(runtime.env.cfg))
                    runtime.close()
                    envs[-1].close.assert_called_once_with()
                self.assertIsNot(envs[0].cfg, envs[1].cfg)

    def test_preconstruction_recipe_drift_never_calls_constructor(self):
        cell = self.cells[0]
        task = cell.condition.observation_profiles[cell.policy.observation_profile][
            "task_id"
        ]
        changes = {
            "reward": lambda c: setattr(
                next(iter(c.rewards.values())), "weight", 123.0
            ),
            "command": lambda c: setattr(
                c.commands["twist"].ranges, "lin_vel_x", (5.0, 6.0)
            ),
            "action": lambda c: setattr(c.actions["joint_pos"], "scale", 99.0),
            "terrain_filled_field": lambda c: setattr(c.scene.terrain, "num_envs", 99),
            "terrain_size": lambda c: setattr(
                next(iter(c.scene.terrain.terrain_generator.sub_terrains.values())),
                "size",
                (1.0, 1.0),
            ),
            "events": lambda c: c.events.clear(),
            "terminations": lambda c: c.terminations.clear(),
            "observations": lambda c: c.observations["actor"].terms.clear(),
            "sensors": lambda c: setattr(c.scene, "sensors", ()),
            "seed": lambda c: setattr(c, "seed", 99),
            "batch": lambda c: setattr(c.scene, "num_envs", 99),
        }
        for name, change in changes.items():
            cfg = build_native_config(cell)
            expected = config_facts(cfg)
            change(cfg)
            constructor = Mock()
            with (
                self.subTest(field=name),
                self.assertRaisesRegex(ValueError, "actual environment config drift"),
            ):
                NativeRuntime(cfg, task, expected, env_type=constructor, device="cpu")
            constructor.assert_not_called()

    def test_replaced_config_and_rate_drift_close_constructed_environment(self):
        cell = self.cells[0]
        task = cell.condition.observation_profiles[cell.policy.observation_profile][
            "task_id"
        ]
        for replaced, dt, message in (
            (True, 0.02, "config object drift"),
            (False, 0.03, "rate drift"),
        ):
            cfg = build_native_config(cell)
            env = SimpleNamespace(
                cfg=copy.deepcopy(cfg) if replaced else cfg,
                num_envs=2,
                step_dt=dt,
                close=Mock(),
            )
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                NativeRuntime(
                    cfg,
                    task,
                    config_facts(cfg),
                    env_type=Mock(return_value=env),
                    device="cpu",
                )
            env.close.assert_called_once_with()
