"""Run composition must not repeat simulator lifecycle work while adding labels."""

from types import SimpleNamespace
import unittest

import torch

from scaldp.envs.terrain import TerrainColumn
from scaldp.envs.oracle import with_oracle
from scaldp.runs.environments import build_flat_task_env


class FakeAdapter:
    def __init__(self, recipe=None):
        self.recipe = recipe
        self.device = torch.device("cpu")
        self.num_envs = 2
        self.reset_count = 1
        self.close_count = 0
        self.step_observers = object()
        self.positions = torch.tensor([[0.0, 0.0], [0.0, 0.0]])

    def root_xy(self):
        return self.positions

    def reset(self):
        self.reset_count += 1
        return "reset"

    def close(self):
        self.close_count += 1


class EnvironmentCompositionTests(unittest.TestCase):
    def test_oracle_wrapper_delegates_lifecycle_and_adapter_state(self):
        recipe = SimpleNamespace(
            column_map=(TerrainColumn(0, "flat", "rough"),),
            families=("rough",),
            num_rows=1,
            num_cols=1,
            size_x=8.0,
            size_y=8.0,
        )
        adapter = FakeAdapter(recipe)
        wrapped = with_oracle(adapter)
        self.assertEqual(adapter.reset_count, 1)
        self.assertIs(wrapped.step_observers, adapter.step_observers)
        self.assertEqual(wrapped.terrain_labels().labels.tolist(), [0, 0])
        wrapped.reset()
        wrapped.close()
        self.assertEqual(adapter.reset_count, 2)
        self.assertEqual(adapter.close_count, 1)

    def test_flat_run_preserves_historical_second_reset(self):
        from unittest.mock import patch

        adapter = FakeAdapter()
        with patch("scaldp.envs.mjlab.build_mjlab_env", return_value=adapter) as build:
            wrapped = build_flat_task_env(
                2,
                "cpu",
                3,
                task_id="Ant-Flat",
                family="flat",
                expected_contract=(48, 48, 8),
                expected_step_dt=1.0 / 60.0,
            )
        build.assert_called_once_with(
            "Ant-Flat",
            2,
            "cpu",
            3,
            expected_contract=(48, 48, 8),
            expected_step_dt=1.0 / 60.0,
            render_mode=None,
            trudi_config=None,
        )
        self.assertEqual(adapter.reset_count, 2)
        self.assertEqual(wrapped.family, "flat")
        self.assertEqual(wrapped.terrain_labels().valid.tolist(), [True, True])
        wrapped.close()
        self.assertEqual(adapter.close_count, 1)


if __name__ == "__main__":
    unittest.main()
