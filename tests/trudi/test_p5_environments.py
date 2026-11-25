"""P5 recipe snapshots, simulator bridge restoration and observer contracts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from scaldp.envs.instrumentation import simulator_override
from scaldp.envs.recipe import freeze_config, resolve_mjlab_recipe
from scaldp.observations.observers import Observers
from scaldp.checkpoints.contracts import refuse_forward_active_kd


class P5EnvironmentTests(unittest.TestCase):
    def setUp(self):
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, state)

    def test_bridge_restores_missing_and_present_on_success_and_failure(self):
        class Manager:
            def compute(self):
                return 1

        for present in (False, True):
            for failure in (False, True):
                manager = Manager()
                if present:
                    manager.compute = lambda: 2
                before = dict(vars(manager))
                try:
                    with simulator_override(manager, "compute", lambda: 3):
                        self.assertEqual(manager.compute(), 3)
                        if failure:
                            raise RuntimeError("injected")
                except RuntimeError:
                    self.assertTrue(failure)
                self.assertEqual(vars(manager), before)
                self.assertEqual(manager.compute(), 2 if present else 1)

    def test_bridge_restores_first_hook_if_second_installation_fails(self):
        class Reject:
            def __setattr__(self, name, value):
                raise RuntimeError("install failure")

        first = SimpleNamespace(compute=lambda: 1)
        old = first.compute
        with self.assertRaisesRegex(RuntimeError, "install failure"):
            with simulator_override(first, "compute", lambda: 2):
                with simulator_override(Reject(), "compute", lambda: 3):
                    pass
        self.assertIs(first.compute, old)

    def test_bridge_refuses_policy_and_arbitrary_methods(self):
        with self.assertRaises(TypeError):
            with simulator_override(torch.nn.Linear(1, 1), "compute", lambda: None):
                pass
        with self.assertRaises(TypeError):
            with simulator_override(SimpleNamespace(), "sample", lambda: None):
                pass

    def test_config_snapshot_is_recursive_and_independent(self):
        config = {"nested": {"values": [1, 2]}}
        frozen = freeze_config(config)
        config["nested"]["values"][0] = 99
        self.assertEqual(frozen["nested"]["values"], [1, 2])
        self.assertIsInstance(frozen["nested"]["values"], list)
        with self.assertRaises(TypeError):
            frozen["nested"]["values"].append(3)
        with self.assertRaises(TypeError):
            frozen["nested"]["new"] = 1

    def test_recipe_finishes_callback_without_constructing(self):
        seen = []
        with patch(
            "mjlab.envs.ManagerBasedRlEnv",
            side_effect=AssertionError("constructor forbidden"),
        ):
            recipe = resolve_mjlab_recipe(
                "Unitree-G1-Stairs",
                2,
                "cpu",
                3,
                configure_env_cfg=lambda cfg: seen.append(cfg),
            )
        self.assertIs(recipe.config, seen[0])
        self.assertEqual(recipe.config.scene.num_envs, 2)
        self.assertEqual(recipe.config.seed, 3)
        with self.assertRaises(Exception):
            recipe.config = None

    def test_observer_count_order_and_cleanup_on_exception(self):
        observers = Observers()
        seen = []
        with observers.observe(lambda *args: seen.append(args)):
            observers.emit("before", 1)
            observers.emit("after", 2)
        observers.emit("ignored")
        self.assertEqual(seen, [("before", 1), ("after", 2)])

        def fail(*_):
            raise RuntimeError("observer failure")

        with self.assertRaisesRegex(RuntimeError, "observer failure"):
            with observers.observe(fail):
                observers.emit(0)
        self.assertEqual(observers.callbacks, [])

    def test_snapshot_travel_uses_its_owned_speed_threshold(self):
        from scaldp.envs.instrumentation import _raw_travel

        env = SimpleNamespace(
            scene={
                "robot": SimpleNamespace(
                    data=SimpleNamespace(
                        root_link_pos_w=torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
                    )
                )
            }
        )
        result = _raw_travel(
            env,
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            torch.tensor([[0.5, 0.0, 0.0], [2.0, 3.0, 0.0]]),
        )
        self.assertTrue(
            torch.equal(result["command_progress_rate"], torch.tensor([0.5, 0.0]))
        )
        self.assertTrue(
            torch.equal(result["planar_position_x"], torch.tensor([1.0, 4.0]))
        )

    def test_forward_malformed_lambda_has_explicit_refusal(self):
        for weight in (None, "abc", "0.1", True, [], {}):
            with (
                self.subTest(weight=weight),
                self.assertRaisesRegex(
                    ValueError,
                    "forward_trajectory_kl_base.*numeric guided_distillation.lambda",
                ),
            ):
                refuse_forward_active_kd(
                    {
                        "algorithm_profile": "forward_trajectory_kl_base",
                        "guided_distillation": {"lambda": weight},
                    }
                )
