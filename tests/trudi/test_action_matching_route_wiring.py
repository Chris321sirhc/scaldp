"""W3d: the tanh action-rate route reaches every student env build.

The Base lane applies `rewards.action_rate_space: tanh` inside `build_mjlab_env`; the
student lane's four build sites -- training, in-training evaluation, monitor, stairs
slice -- must read the same route from the same resolved support, or a boxed student
trains unrouteated beside routed Base comparators. These tests pin the wiring at the
cfg/fake level: no simulator.

Every test here needs torch, because `trudi.runs.action_matching_runner` imports it.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

try:
    import torch
except ImportError as error:  # pragma: no cover - exercised by the host-side run
    raise unittest.SkipTest("PyTorch tests run in the sim image") from error

from scaldp.actions.bounds import g1_joint_order
from scaldp.actions.projection import (
    config_action_support,
)
from scaldp.supervision.action_matching_config import (
    load_action_matching_config,
)
from scaldp.runs.action_matching_runner import (
    ActionMatchingMjlabRunner,
    stairs_slice_settings,
)
from scaldp.runs.launch_action_matching import action_rate_route_half_widths

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "trudi"
BOXED = (
    "action_matching_stairs_kneeankle_box250m.yaml",
    "action_matching_stairs_hiproll_box250m.yaml",
)


def _stairs_cfg() -> Any:
    """A resolved env config shaped like the one `build_mjlab_env(curriculum=False)` leaves."""
    generator = SimpleNamespace(
        sub_terrains={
            "pyramid_stairs": SimpleNamespace(proportion=0.5),
            "pyramid_stairs_inv": SimpleNamespace(proportion=0.5),
        },
        num_rows=10,
        num_cols=20,
        seed=0,
        size=(8.0, 8.0),
        border_width=20.0,
        difficulty_range=(0.0, 1.0),
        curriculum=False,
    )
    return SimpleNamespace(
        scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=generator)),
        curriculum={},
    )


def _boxed_config(path: str = BOXED[0]) -> dict[str, Any]:
    config = load_action_matching_config(CONFIGS / path)
    return {
        "task_id": config["task_id"],
        "diffusion": config["diffusion"],
        "rewards": config["rewards"],
        "terrain": config["terrain"],
        "evaluation": {
            "episodes": 100,
            "command_seed": 0,
            "terrain_seed": 0,
            "sampler": "ode",
        },
        "monitor_current": {
            "enabled": True,
            "population": 4,
            "grid_rows": 10,
            "grid_columns": 20,
            "seed": 3,
        },
        "training": {"evaluation_interval_transitions": 5_000_000},
        "student": config["student"],
    }


class RouteHalfWidthTests(unittest.TestCase):
    """The half-widths come from the config's own support, in canonical joint order."""

    def test_boxed_configs_resolve_their_c_vector_as_the_route(self) -> None:
        for name in BOXED:
            with self.subTest(config=name):
                config = load_action_matching_config(CONFIGS / name)
                support = config_action_support(config)
                expected = tuple(
                    float(value) for value in config["diffusion"]["action_bounds"]["c"]
                )
                self.assertEqual(support.c, expected)
                self.assertEqual(support.joint_names, g1_joint_order())
                self.assertEqual(action_rate_route_half_widths(config), support.c)

    def test_a_unit_no_route_config_produces_no_route(self) -> None:
        config = load_action_matching_config(CONFIGS / "action_matching_stairs.yaml")
        self.assertNotIn("rewards", config)
        self.assertIsNone(action_rate_route_half_widths(config))

    def test_a_route_value_other_than_tanh_produces_no_route(self) -> None:
        config = load_action_matching_config(CONFIGS / BOXED[0])
        raw = dict(config, rewards={"action_rate_space": "raw"})
        self.assertIsNone(action_rate_route_half_widths(raw))


class RunnerRouteTests(unittest.TestCase):
    """The runner derives the route from `self.support`, once verified against the env."""

    def _runner(self, config: dict[str, Any]) -> Any:
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = config
        runner.support = config_action_support(config)
        return runner

    def test_the_runner_reads_the_route_from_the_resolved_support(self) -> None:
        config = _boxed_config()
        runner = self._runner(config)
        self.assertEqual(runner._action_rate_half_widths(), runner.support.c)

    def test_the_runner_without_a_route_has_no_half_widths(self) -> None:
        config = _boxed_config()
        del config["rewards"]
        runner = self._runner(config)
        self.assertIsNone(runner._action_rate_half_widths())


class MonitorRouteWiringTests(unittest.TestCase):
    """The monitor build carries the route when the run has one, and only then."""

    def _run_monitor(self, config: dict[str, Any]) -> Mock:
        monitor_env = SimpleNamespace(
            env=object(),
            reset=Mock(return_value=(object(), object())),
            close=Mock(),
        )
        evaluate = Mock(
            side_effect=lambda episodes, *, eval_env, report_filename: {
                "episodes": episodes,
                "report_filename": report_filename,
            }
        )
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = config
        runner.families = ("stairs",)
        runner.support = config_action_support(config)
        runner.trainer = SimpleNamespace(global_transitions=12)
        runner.log_dir = Path(self.directory)
        runner.logger = SimpleNamespace(log=Mock())
        runner.evaluate = evaluate
        occupancy = [[0] * 20 for _ in range(10)]
        for row, column in ((1, 2), (3, 4)):
            occupancy[row][column] = 1
        allocation = {"pairs": [(1, 2)] * 4, "occupancy": occupancy}
        with (
            patch(
                "scaldp.training_eval.monitor.snapshot_monitor_current_occupancy",
                return_value={"occupancy": occupancy},
            ),
            patch(
                "scaldp.training_eval.monitor.allocate_monitor_current_pairs",
                return_value=allocation,
            ),
            patch(
                "scaldp.training_eval.monitor.build_mixed_family_env",
                return_value=monitor_env,
            ) as build,
            patch("scaldp.training_eval.monitor._pin_terrain_tiles"),
        ):
            runner._monitor_current()
        return build

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = self._temporary.name
        self.addClassCleanup(self._temporary.cleanup)

    def test_a_boxed_run_routes_the_monitor_build(self) -> None:
        config = _boxed_config()
        support = config_action_support(config)
        build = self._run_monitor(config)
        self.assertEqual(build.call_args.kwargs["action_rate_half_widths"], support.c)

    def test_a_no_route_run_leaves_the_monitor_build_unchanged(self) -> None:
        config = _boxed_config()
        del config["rewards"]
        build = self._run_monitor(config)
        self.assertNotIn("action_rate_half_widths", build.call_args.kwargs)


class OwnedEvaluationRouteWiringTests(unittest.TestCase):
    """The evaluation build the runner owns carries the route when the run has one."""

    def _run_evaluate(self, config: dict[str, Any]) -> Mock:
        fake_env = SimpleNamespace(
            reset=Mock(return_value=(torch.zeros(1, 285), {})),
            step=Mock(
                return_value=(
                    torch.zeros(1, 285),
                    torch.zeros(1),
                    torch.ones(1),
                    torch.ones(1, dtype=torch.bool),
                    torch.ones(1, dtype=torch.bool),
                    {},
                )
            ),
            close=Mock(),
        )
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = config
        runner.families = ("stairs",)
        runner.support = config_action_support(config)
        runner.trainer = SimpleNamespace(
            global_transitions=0,
            base=SimpleNamespace(
                actor=SimpleNamespace(sample=Mock(return_value=torch.zeros(1, 29))),
                actor_normalizer=lambda raw: raw,
            ),
        )
        runner.log_dir = Path(self.directory)
        runner.logger = SimpleNamespace(run_id=None)
        zeros = torch.zeros(1)
        snapshot = (zeros, zeros, zeros, {}, {})
        with (
            patch("scaldp.training_eval.training.release_cached_memory"),
            patch(
                "scaldp.training_eval.training.build_mixed_family_env",
                return_value=fake_env,
            ) as build,
            patch(
                "scaldp.training_eval.training._consume_e3_snapshot",
                return_value=snapshot,
            ),
        ):
            runner.evaluate(1)
        return build

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = self._temporary.name
        self.addClassCleanup(self._temporary.cleanup)

    def test_a_boxed_run_routes_the_owned_evaluation_build(self) -> None:
        config = _boxed_config()
        support = config_action_support(config)
        build = self._run_evaluate(config)
        self.assertEqual(build.call_args.kwargs["action_rate_half_widths"], support.c)

    def test_a_no_route_run_leaves_the_owned_evaluation_build_unchanged(self) -> None:
        config = _boxed_config()
        del config["rewards"]
        build = self._run_evaluate(config)
        self.assertNotIn("action_rate_half_widths", build.call_args.kwargs)


class StairsSliceRouteWiringTests(unittest.TestCase):
    """A boxed run hands its resolved config to the Base-lane slice build; a run without
    a route makes exactly the call it always made."""

    def _run_slice(self, config: dict[str, Any]) -> Mock:
        slice_env = SimpleNamespace(
            env=SimpleNamespace(cfg=_stairs_cfg()), close=Mock()
        )
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = config
        runner.families = ("stairs",)
        runner.support = config_action_support(config)
        runner.trainer = SimpleNamespace(global_transitions=12)
        runner.log_dir = Path(self.directory)
        runner.logger = SimpleNamespace(log=Mock(), run_id=None)
        runner.evaluate = Mock(
            side_effect=lambda episodes, *, eval_env, report_filename: {
                "episodes": episodes,
                "report_filename": report_filename,
            }
        )
        runner.stairs_slice = stairs_slice_settings(config)
        with (
            patch("scaldp.envs.mjlab.build_mjlab_env", return_value=slice_env) as build,
            patch("scaldp.training_eval.training.release_cached_memory"),
        ):
            runner.evaluate_stairs_slice(None)
        return build

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = self._temporary.name
        self.addClassCleanup(self._temporary.cleanup)

    def test_a_boxed_run_passes_its_config_to_the_slice_build(self) -> None:
        config = _boxed_config()
        build = self._run_slice(config)
        self.assertEqual(build.call_args.kwargs["trudi_config"], config)
        self.assertEqual(build.call_args.args, ("Unitree-G1-Stairs", 100, "cpu", 0))
        self.assertEqual(build.call_args.kwargs["curriculum"], False)
        self.assertEqual(build.call_args.kwargs["capture_twist_snapshot"], True)

    def test_a_no_route_slice_build_is_exactly_the_historical_call(self) -> None:
        config = _boxed_config()
        del config["rewards"]
        build = self._run_slice(config)
        self.assertEqual(
            build.call_args,
            call(
                "Unitree-G1-Stairs",
                100,
                "cpu",
                0,
                curriculum=False,
                capture_twist_snapshot=True,
            ),
        )


class TrainingScriptRouteWiringTests(unittest.TestCase):
    """The training env build passes the helper's half-widths, not a second resolution."""

    def test_the_script_wires_the_helper_into_its_env_build(self) -> None:
        source = (ROOT / "src/scaldp/runs/launch_action_matching.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "action_rate_half_widths=action_rate_route_half_widths(config)", source
        )
        self.assertIn("from scaldp.actions.projection import (", source)
        self.assertIn("config_action_support,", source)


if __name__ == "__main__":
    unittest.main()
