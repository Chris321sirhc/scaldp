from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
import sys
import types

try:
    import torch
except ModuleNotFoundError:

    class _FakeTensor:
        def __init__(self, values):
            self.values = list(values)
            self.shape = (len(self.values),)
            self.dtype = "torch.int64"

        def detach(self):
            return self

        def clone(self):
            return _FakeTensor(self.values)

        def cpu(self):
            return self

        def reshape(self, *_shape):
            return self

        def tolist(self):
            return list(self.values)

    torch = types.ModuleType("torch")
    torch.Tensor = _FakeTensor
    torch.no_grad = lambda: (lambda function: function)
    sys.modules["torch"] = torch

try:
    import yaml  # noqa: F401
except ModuleNotFoundError:
    yaml = types.ModuleType("yaml")
    yaml.safe_load = lambda stream: {}
    sys.modules["yaml"] = yaml

try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    sys.modules["numpy"] = types.ModuleType("numpy")

from scaldp.config import validate_monitor_current
from scaldp.envs.recipe import _apply_monitor_current_config
from scaldp.envs.mjlab import validate_terrain_tile_assignments
from scaldp.training_eval.monitor import (
    allocate_monitor_current_pairs,
    monitor_current_row_fractions,
    snapshot_monitor_current_occupancy,
)
from scaldp.runs.telemetry import RunLogger


ROOT = Path(__file__).resolve().parents[2]


class MonitorCurrentTests(unittest.TestCase):
    def test_live_snapshot_is_immutable_and_does_not_step(self) -> None:
        levels = torch.Tensor([0, 0, 9, 9])
        terrain_types = torch.Tensor([0, 1, 19, 19])
        terrain = SimpleNamespace(terrain_levels=levels, terrain_types=terrain_types)
        env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain), steps=0)
        before_levels = levels.clone().tolist()
        before_types = terrain_types.clone().tolist()

        snapshot = snapshot_monitor_current_occupancy(env)

        self.assertEqual(sum(map(sum, snapshot["occupancy"])), 4)
        self.assertEqual(snapshot["occupancy"][0][0], 1)
        self.assertEqual(snapshot["occupancy"][9][19], 2)
        self.assertEqual(levels.tolist(), before_levels)
        self.assertEqual(terrain_types.tolist(), before_types)
        self.assertEqual(env.steps, 0)
        if hasattr(levels, "values") and not callable(levels.values):
            levels.values[0] = 9
        else:
            levels[0] = 9
        self.assertEqual(snapshot["occupancy"][0][0], 1)

    def test_allocation_is_seeded_proportional_legal_and_totals_100(self) -> None:
        occupancy = [[0] * 20 for _ in range(10)]
        occupancy[0][0] = 2
        occupancy[0][1] = 1
        occupancy[9][19] = 1
        first = allocate_monitor_current_pairs(occupancy, population=100, seed=17)
        second = allocate_monitor_current_pairs(occupancy, population=100, seed=17)

        self.assertEqual(first, second)
        self.assertEqual(len(first["pairs"]), 100)
        self.assertEqual(sum(map(sum, first["occupancy"])), 100)
        self.assertEqual(first["occupancy"][0][0], 50)
        self.assertEqual(first["occupancy"][0][1], 25)
        self.assertEqual(first["occupancy"][9][19], 25)
        self.assertTrue(
            all(0 <= row < 10 and 0 <= column < 20 for row, column in first["pairs"])
        )

    def test_per_environment_assignment_is_legal_and_matches_population(self) -> None:
        validate_terrain_tile_assignments([0, 5, 9], [1, 7, 19], num_envs=3)
        with self.assertRaises(ValueError):
            validate_terrain_tile_assignments([0, 10, 9], [1, 7, 19], num_envs=3)

    def test_monitor_scalars_never_collide_with_evaluation_namespace(self) -> None:
        class Run:
            def __init__(self):
                self.calls = []

            def log(self, payload, step=None):
                self.calls.append((payload, step))

        logger = RunLogger.__new__(RunLogger)
        logger.run = Run()
        logger.log_monitor_current(
            {
                "source_row_fraction_0": 0.25,
                "sampled_row_fraction_0": 0.5,
            },
            step=100,
        )
        payload, step = logger.run.calls[0]
        self.assertIsNone(step)
        self.assertEqual(
            set(payload),
            {
                "iteration",
                "transitions",
                "trudi/diag/monitor_current/source_row_fraction_0",
                "trudi/diag/monitor_current/sampled_row_fraction_0",
            },
        )
        self.assertEqual(
            payload["trudi/diag/monitor_current/source_row_fraction_0"], 0.25
        )
        self.assertFalse(any(key.startswith("evaluation/") for key in payload))

    def test_source_and_sampled_row_distributions_are_distinct_and_exact(self) -> None:
        source = [[0] * 20 for _ in range(10)]
        source[0][0] = 3
        source[9][19] = 1
        sampled = allocate_monitor_current_pairs(source, population=100, seed=3)[
            "occupancy"
        ]
        source_fractions = monitor_current_row_fractions(source)
        sampled_fractions = monitor_current_row_fractions(sampled)
        fields = {
            **{
                f"source_row_fraction_{row}": value
                for row, value in source_fractions.items()
            },
            **{
                f"sampled_row_fraction_{row}": value
                for row, value in sampled_fractions.items()
            },
        }
        self.assertEqual(fields["source_row_fraction_0"], 0.75)
        self.assertEqual(fields["source_row_fraction_9"], 0.25)
        self.assertEqual(fields["sampled_row_fraction_0"], 0.75)
        self.assertEqual(fields["sampled_row_fraction_9"], 0.25)
        self.assertNotIn("row_fraction_0", fields)

    def test_monitor_mode_keeps_generator_curriculum_and_removes_only_level_updates(
        self,
    ) -> None:
        events = {"push_robot": object(), "reset_base": object()}
        config = SimpleNamespace(
            scene=SimpleNamespace(
                terrain=SimpleNamespace(
                    terrain_generator=SimpleNamespace(curriculum=False),
                )
            ),
            curriculum={"terrain_levels": object(), "other_term": object()},
            events=events,
            metrics={"command_progress_rate": object(), "other_metric": object()},
        )
        _apply_monitor_current_config(config)
        self.assertTrue(config.scene.terrain.terrain_generator.curriculum)
        self.assertNotIn("terrain_levels", config.curriculum)
        self.assertIn("other_term", config.curriculum)
        self.assertNotIn("command_progress_rate", config.metrics)
        self.assertIn("other_metric", config.metrics)
        self.assertIs(config.events, events)
        self.assertIn("push_robot", config.events)

    def test_interval_is_locked_to_10_million(self) -> None:
        defaults = {
            "enabled": False,
            "interval_transitions": 10000000,
            "population": 100,
            "grid_rows": 10,
            "grid_columns": 20,
            "seed": 0,
        }
        with self.assertRaises(ValueError):
            validate_monitor_current({**defaults, "interval_transitions": 5000000})

    def test_disabled_default_and_explicit_opt_in_are_compatible(self) -> None:
        shared = (ROOT / "configs/trudi/shared.yaml").read_text(encoding="utf-8")
        self.assertIn("monitor_current:", shared)
        import yaml

        policy = yaml.safe_load(shared)
        self.assertFalse(policy["logging"]["diagnostics"]["monitor_current"]["enabled"])
        self.assertFalse(policy["monitor_current"]["enabled"])
        training_source = (ROOT / "src/scaldp/runs/launch_base.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            'validate_monitor_current(config.get("monitor_current"))', training_source
        )
        defaults = {
            "enabled": False,
            "interval_transitions": 10000000,
            "population": 100,
            "grid_rows": 10,
            "grid_columns": 20,
            "seed": 0,
        }
        validate_monitor_current(defaults)
        opt_in = {**defaults, "enabled": True}
        validate_monitor_current(opt_in)
        runner_source = (ROOT / "src/scaldp/runs/runner.py").read_text(encoding="utf-8")
        self.assertIn(
            'monitor_enabled = bool(monitor_settings.get("enabled", False))',
            runner_source,
        )
        self.assertIn("if monitor_enabled and monitor_interval > 0", runner_source)
        with self.assertRaises(ValueError):
            validate_monitor_current({**defaults, "population": 99})


if __name__ == "__main__":
    unittest.main()
