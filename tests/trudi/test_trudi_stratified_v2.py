"""The `stratified_v2` evaluation condition.

Added 2026-09-08. What it has to get right, and why each of these is a test rather
than a comment:

* the row-to-band map has to be `_set_play_levels`, not something that looks like it --
  a band that is off by one row measures the wrong terrain and nothing downstream can
  tell;
* travel efficiency has to divide by the commanded PATH, because commands resample
  every 3-8 s and a single command magnitude is the wrong denominator for all but the
  shortest episode;
* a zero command has to produce NaN and be counted out, not a zero efficiency that
  would read as "the robot refused to move";
* the resolved terrain has to be reported from the config in force, and a sub-terrain
  whose difficulty rule was never read has to say so rather than emit a plausible
  number. `random_rough` is the case that matters: its terrain function deletes the
  difficulty argument, so stratifying it by row is a control, not a sweep.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

from scaldp.training_eval.stratified import (
    DEFAULT_STRATIFIED_ROWS,
    MIN_COMMANDED_PATH_M,
    STRATIFIED_EVALUATION_PROFILE,
    TRAIN_TERRAIN_ROWS,
    TRAVEL_METRIC_DEFINITIONS,
    efficiency,
    resolve_sub_terrain,
    resolve_sub_terrains,
    straightness,
    stratified_difficulty_band,
    validate_stratified_rows,
)


def _set_play_levels_band(first: int, last: int, difficulty_range=(0.0, 1.0)):
    """`_set_play_levels` transcribed from upstream, as the independent reference."""
    lo, hi = difficulty_range
    span = (hi - lo) / TRAIN_TERRAIN_ROWS
    return (lo + span * first, lo + span * (last + 1))


class DifficultyBandTests(unittest.TestCase):
    def test_every_row_reproduces_set_play_levels(self) -> None:
        for row in range(TRAIN_TERRAIN_ROWS):
            with self.subTest(row=row):
                self.assertEqual(
                    stratified_difficulty_band(row, (0.0, 1.0)),
                    _set_play_levels_band(row, row),
                )

    def test_the_bands_tile_the_axis_without_gap_or_overlap(self) -> None:
        bands = [
            stratified_difficulty_band(row, (0.0, 1.0))
            for row in range(TRAIN_TERRAIN_ROWS)
        ]
        self.assertAlmostEqual(bands[0][0], 0.0)
        self.assertAlmostEqual(bands[-1][1], 1.0)
        for lower, upper in zip(bands, bands[1:]):
            self.assertAlmostEqual(lower[1], upper[0])

    def test_a_capped_axis_narrows_every_band(self) -> None:
        # The unfiltered rough recipe caps difficulty at 0.6; the four specialist tasks
        # lift it to 1.0. The row map has to follow the axis it is given rather than
        # assuming the lifted one.
        self.assertEqual(
            stratified_difficulty_band(9, (0.0, 0.6)),
            _set_play_levels_band(9, 9, (0.0, 0.6)),
        )

    def test_an_off_grid_row_refuses(self) -> None:
        for row in (-1, TRAIN_TERRAIN_ROWS, TRAIN_TERRAIN_ROWS + 5):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "outside"):
                stratified_difficulty_band(row, (0.0, 1.0))

    def test_a_bool_is_not_a_row(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be an int"):
            stratified_difficulty_band(True, (0.0, 1.0))


class RowListTests(unittest.TestCase):
    def test_the_default_spans_the_axis_and_includes_the_trained_row(self) -> None:
        rows = validate_stratified_rows(list(DEFAULT_STRATIFIED_ROWS))
        self.assertEqual(rows, DEFAULT_STRATIFIED_ROWS)
        # Row 0 is where 91-100% of training actually happened; row 9 is the terrain the
        # task is named for. A default that omitted either would not answer the question.
        self.assertIn(0, rows)
        self.assertIn(TRAIN_TERRAIN_ROWS - 1, rows)

    def test_duplicates_and_off_grid_rows_and_empty_lists_refuse(self) -> None:
        for rows, pattern in (
            ([0, 0], "duplicates"),
            ([0, 10], "outside"),
            ([], "non-empty"),
            ("0 3", "non-empty"),
            ([0, 3.0], "ints"),
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_stratified_rows(rows)


class TravelEfficiencyTests(unittest.TestCase):
    def test_a_robot_that_covers_the_commanded_path_scores_one(self) -> None:
        self.assertAlmostEqual(efficiency(9.5, 9.5), 1.0)

    def test_a_motionless_robot_scores_zero(self) -> None:
        self.assertEqual(efficiency(0.0, 9.5), 0.0)

    def test_a_zero_command_is_undefined_rather_than_zero(self) -> None:
        # 5% of environments stand by construction (`rel_standing_envs = 0.05`). Scoring
        # them 0.0 would report a stationary command as a failure to move.
        self.assertTrue(math.isnan(efficiency(0.0, 0.0)))
        self.assertTrue(math.isnan(efficiency(0.1, MIN_COMMANDED_PATH_M / 2)))

    def test_the_denominator_is_the_path_not_a_single_command(self) -> None:
        # 20 s at 0.475 m/s -- the mean command magnitude, and the exact value a
        # motionless robot scores on velocity_tracking_error_mean.
        commanded_path = 0.475 * 20.0
        self.assertAlmostEqual(efficiency(4.75, commanded_path), 0.5)


class StraightnessTests(unittest.TestCase):
    """The repair for the circling-blind reading (torque-probe lane, 2026-09-08)."""

    def test_a_straight_run_scores_one(self) -> None:
        self.assertAlmostEqual(straightness(9.5, 9.5), 1.0)

    def test_a_closed_loop_scores_zero_while_the_path_says_it_walked(self) -> None:
        # The failure mode that made displacement useless: the Waves 500M policy read
        # 0.39 m of displacement at every terrain row, including rows where it ran the
        # full 19.9 s. A path length of 9.5 m beside 0.39 m of displacement says
        # "it walked, in circles"; displacement alone says nothing at all.
        self.assertAlmostEqual(straightness(0.39, 9.5), 0.39 / 9.5)
        self.assertAlmostEqual(straightness(0.0, 9.5), 0.0)

    def test_a_robot_that_never_moved_is_undefined_rather_than_zero(self) -> None:
        self.assertTrue(math.isnan(straightness(0.0, 0.0)))

    def test_the_definitions_ship_with_the_numbers(self) -> None:
        # A travel number without its definition is exactly how displacement passed for
        # distance walked. Every report carries these.
        for name in (
            "path_length",
            "displacement",
            "straightness",
            "commanded_path",
            "path_efficiency",
            "displacement_efficiency",
            "command_progress",
            "command_progress_efficiency",
        ):
            self.assertIn(name, TRAVEL_METRIC_DEFINITIONS)
        self.assertIn("CIRCLING-BLIND", TRAVEL_METRIC_DEFINITIONS["displacement"])


@dataclass
class _StairsCfg:
    proportion: float = 0.2
    step_height_range: tuple = (0.0, 0.1)
    step_width: float = 0.3
    platform_width: float = 3.0
    border_width: float = 1.0
    size: tuple = (8.0, 8.0)


@dataclass
class _SlopeCfg:
    proportion: float = 0.1
    slope_range: tuple = (0.0, 1.0)
    platform_width: float = 2.0
    border_width: float = 0.25
    inverted: bool = False
    size: tuple = (8.0, 8.0)


@dataclass
class _RoughCfg:
    proportion: float = 0.1
    noise_range: tuple = (0.02, 0.10)
    noise_step: float = 0.02
    border_width: float = 0.0
    size: tuple = (8.0, 8.0)


@dataclass
class _UnknownCfg:
    proportion: float = 0.1
    mystery_range: tuple = (0.0, 1.0)


# The dataclass names above are what the resolver keys on, so they have to be the
# upstream ones.
_StairsCfg.__name__ = "BoxPyramidStairsTerrainCfg"
_SlopeCfg.__name__ = "HfPyramidSlopedTerrainCfg"
_RoughCfg.__name__ = "HfRandomUniformTerrainCfg"
_UnknownCfg.__name__ = "BoxSteppingStonesTerrainCfg"


class TerrainResolutionTests(unittest.TestCase):
    def test_stair_risers_resolve_to_the_band(self) -> None:
        record = resolve_sub_terrain(_StairsCfg(), (0.9, 1.0))
        self.assertTrue(record["difficulty_dependent"])
        self.assertEqual(record["difficulty_parameter"], "step_height")
        self.assertEqual(record["unit"], "m")
        low, high = record["band_values"]
        self.assertAlmostEqual(low, 0.09)
        self.assertAlmostEqual(high, 0.10)

    def test_row_zero_and_row_nine_are_different_terrain(self) -> None:
        # The whole reason the condition exists. Row 0 stairs are a 1 cm lip; row 9
        # stairs are a 10 cm riser on a robot whose feet are the same size in both.
        bottom = resolve_sub_terrain(
            _StairsCfg(), stratified_difficulty_band(0, (0.0, 1.0))
        )
        top = resolve_sub_terrain(
            _StairsCfg(), stratified_difficulty_band(9, (0.0, 1.0))
        )
        self.assertAlmostEqual(bottom["band_values"][1], 0.01)
        self.assertAlmostEqual(top["band_values"][0], 0.09)

    def test_slope_reports_degrees_beside_the_gradient(self) -> None:
        record = resolve_sub_terrain(_SlopeCfg(), (1.0, 1.0))
        self.assertEqual(record["unit"], "rise/run")
        self.assertAlmostEqual(record["band_values"][0], 1.0)
        self.assertAlmostEqual(record["band_values_deg"][0], 45.0)

    def test_an_inverted_pyramid_keeps_its_sign(self) -> None:
        # A pit and a hill are not the same terrain, and |slope| would say they were.
        record = resolve_sub_terrain(_SlopeCfg(inverted=True), (1.0, 1.0))
        self.assertAlmostEqual(record["band_values"][0], -1.0)
        self.assertLess(record["band_values_deg"][0], 0.0)

    def test_random_rough_declares_that_the_row_does_not_reach_it(self) -> None:
        record = resolve_sub_terrain(_RoughCfg(), (0.9, 1.0))
        self.assertFalse(record["difficulty_dependent"])
        self.assertIsNone(record["difficulty_parameter"])
        self.assertIn("deletes its difficulty argument", record["reason"])
        # The configured fields still travel with it, so a reader can see the relief.
        self.assertEqual(record["configured"]["noise_range"], [0.02, 0.10])

    def test_an_unmapped_terrain_reports_no_number_at_all(self) -> None:
        record = resolve_sub_terrain(_UnknownCfg(), (0.0, 1.0))
        self.assertIsNone(record["difficulty_dependent"])
        self.assertNotIn("band_values", record)
        self.assertIn("DIFFICULTY_PARAMETERS", record["reason"])

    def test_the_spawn_platform_travels_with_every_record(self) -> None:
        # Spawn geometry differs per family -- stairs have a 3.0 m flat platform at the
        # tile centre, slopes 2.0 m, and the heightfield families none -- so a distance
        # measured from the tile origin does not start from the same place in each.
        resolved = resolve_sub_terrains(
            {"stairs": _StairsCfg(), "rough": _RoughCfg()}, (0.0, 0.1)
        )
        self.assertEqual(resolved["stairs"]["configured"]["platform_width"], 3.0)
        self.assertNotIn("platform_width", resolved["rough"]["configured"])

    def test_an_empty_sub_terrain_mapping_refuses(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            resolve_sub_terrains({}, (0.0, 0.1))


class ProfileRegistrationTests(unittest.TestCase):
    def test_it_is_a_play_grid_condition_scored_under_the_ode(self) -> None:
        from scaldp.envs.mjlab import (
            EVALUATION_CONDITION_NAMESPACES,
            EVALUATION_PROFILE_SAMPLERS,
            EVALUATION_PROFILES,
            PLAY_EVALUATION_PROFILES,
        )

        self.assertIn(STRATIFIED_EVALUATION_PROFILE, EVALUATION_PROFILES)
        self.assertIn(STRATIFIED_EVALUATION_PROFILE, PLAY_EVALUATION_PROFILES)
        self.assertEqual(
            EVALUATION_PROFILE_SAMPLERS[STRATIFIED_EVALUATION_PROFILE], "ode"
        )
        self.assertEqual(
            EVALUATION_CONDITION_NAMESPACES[STRATIFIED_EVALUATION_PROFILE], "stratified"
        )

    def test_the_shipped_campaign_config_does_not_enable_it(self) -> None:
        import yaml

        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        shared = yaml.safe_load(
            (root / "configs/trudi/shared.yaml").read_text(encoding="utf-8")
        )
        # Enabling it multiplies the evaluation bill by the row count. That is Chris's
        # cost decision, not a default this change gets to make.
        self.assertNotIn(
            STRATIFIED_EVALUATION_PROFILE, shared["evaluation"]["conditions"]
        )

    def test_the_snapshot_carries_travel_as_an_optional_family(self) -> None:
        from scaldp.envs.mjlab import (
            E3_POSTURE_SNAPSHOT_FIELDS,
            E3_TRAVEL_SNAPSHOT_FIELDS,
            E3_TWIST_SNAPSHOT_FIELDS,
        )

        self.assertEqual(
            E3_TRAVEL_SNAPSHOT_FIELDS,
            (
                "planar_position_x",
                "planar_position_y",
                "commanded_speed",
                "command_progress_rate",
            ),
        )
        # No `planar_displacement`: `env_origins` names the next tile on the play grid,
        # so a distance computed against it is a tile-to-tile offset, not travel.
        self.assertNotIn("planar_displacement", E3_TRAVEL_SNAPSHOT_FIELDS)
        overlap = set(E3_TRAVEL_SNAPSHOT_FIELDS) & (
            set(E3_TWIST_SNAPSHOT_FIELDS) | set(E3_POSTURE_SNAPSHOT_FIELDS)
        )
        self.assertEqual(overlap, set())


class SnapshotConsumptionTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_KEY

        self.torch = torch
        self.key = E3_TWIST_SNAPSHOT_KEY

    def _info(self, num_envs: int, **extra):
        torch = self.torch
        return {
            self.key: {
                "velocity_error_xy": torch.ones(num_envs),
                "velocity_error_yaw": torch.ones(num_envs),
                "fell_over": torch.zeros(num_envs, dtype=torch.bool),
                **extra,
            }
        }

    def test_travel_comes_back_separately_from_posture(self) -> None:
        from scaldp.training_eval.common import _consume_e3_snapshot

        torch = self.torch
        info = self._info(
            3,
            pelvis_height=torch.tensor([0.74, 0.75, 0.76]),
            planar_position_x=torch.tensor([1.0, 2.0, 3.0]),
            planar_position_y=torch.tensor([0.0, 0.0, 0.0]),
            commanded_speed=torch.tensor([0.5, 0.5, 0.5]),
            command_progress_rate=torch.tensor([0.5, -0.1, 0.0]),
        )
        _, _, _, posture, travel = _consume_e3_snapshot(info, 3, "cpu")
        # Posture is averaged per step over an episode; displacement is terminal and the
        # path is an integral. Mixing them into one dict would invite one aggregation
        # rule for three quantities that need three.
        self.assertEqual(set(posture), {"pelvis_height"})
        self.assertEqual(
            set(travel),
            {
                "planar_position_x",
                "planar_position_y",
                "commanded_speed",
                "command_progress_rate",
            },
        )
        self.assertAlmostEqual(float(travel["planar_position_x"][2]), 3.0)
        # Signed: moving against the command is a real reading, not an absolute value.
        self.assertAlmostEqual(float(travel["command_progress_rate"][1]), -0.1)

    def test_a_scene_without_a_terrain_grid_reports_no_travel(self) -> None:
        from scaldp.training_eval.common import _consume_e3_snapshot

        _, _, _, _, travel = _consume_e3_snapshot(self._info(2), 2, "cpu")
        self.assertEqual(travel, {})

    def test_a_nonfinite_position_fails_loudly(self) -> None:
        from scaldp.training_eval.common import _consume_e3_snapshot

        torch = self.torch
        info = self._info(2, planar_position_x=torch.tensor([float("inf"), 1.0]))
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            _consume_e3_snapshot(info, 2, "cpu")


class ReportShapeTests(unittest.TestCase):
    """The zero-episode path, which is the only report reachable without a simulator."""

    @staticmethod
    def _runner(rows=None):
        from pathlib import Path

        from scaldp.runs.runner import CTrudiMjlabRunner

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        evaluation = {
            "terrain_seed": 0,
            "command_seed": 0,
            "sampler": "ode",
            "conditions": [STRATIFIED_EVALUATION_PROFILE],
        }
        if rows is not None:
            evaluation["stratified_rows"] = rows
        runner.config = {"task_id": "Unitree-G1-Stairs", "evaluation": evaluation}
        runner.log_dir = Path("/tmp")
        runner.logger = SimpleNamespace(run_id=None)
        runner.trainer = SimpleNamespace(global_transitions=0)
        return runner

    def test_every_requested_row_gets_its_own_namespaced_block(self) -> None:
        report = self._runner(rows=[0, 9]).evaluate(0)
        self.assertEqual(report[f"{STRATIFIED_EVALUATION_PROFILE}/rows"], [0, 9])
        for row in (0, 9):
            prefix = f"{STRATIFIED_EVALUATION_PROFILE}/row_{row}/"
            self.assertEqual(
                report[f"{prefix}difficulty_range"],
                list(stratified_difficulty_band(row, (0.0, 1.0))),
            )
            self.assertEqual(report[f"{prefix}terrain_row"], row)

    def test_rows_are_never_pooled_into_one_number(self) -> None:
        # Pooling would rebuild exactly the headline mean this condition replaces.
        report = self._runner(rows=[0, 9]).evaluate(0)
        pooled = [
            key
            for key in report
            if key.startswith(f"{STRATIFIED_EVALUATION_PROFILE}/")
            and "/row_" not in key
            and key.split("/")[-1]
            not in {"rows", "evaluation_config", "terrain_grid_rows"}
        ]
        self.assertEqual(pooled, [])

    def test_a_bad_row_list_refuses_before_any_rollout(self) -> None:
        with self.assertRaises(ValueError):
            self._runner(rows=[0, 42]).evaluate(0)

    def test_metadata_without_a_built_environment_admits_it_has_no_terrain(
        self,
    ) -> None:
        from scaldp.training_eval.common import _fallback_condition_metadata

        metadata = _fallback_condition_metadata(STRATIFIED_EVALUATION_PROFILE, 3)
        self.assertIsNone(metadata["sub_terrains"])
        self.assertEqual(metadata["terrain_row"], 3)
        self.assertEqual(metadata["sampler"], "ode")
        self.assertEqual(metadata["observation_mode"], "bare_unoise")
        self.assertEqual(metadata["grid_shape"], [5, 5])

    def test_metadata_refuses_to_describe_a_row_it_was_not_given(self) -> None:
        from scaldp.training_eval.common import _fallback_condition_metadata

        with self.assertRaisesRegex(ValueError, "terrain row"):
            _fallback_condition_metadata(STRATIFIED_EVALUATION_PROFILE)


class LoggingTests(unittest.TestCase):
    def test_each_row_charts_under_its_own_ratified_series(self) -> None:
        from scaldp.runs.telemetry import GATE_METRIC_FIELDS

        payload: dict = {}
        config: dict = {}

        class Logger:
            run_id = None

            def log(self, metrics, *, prefix="", step):
                for key, value in metrics.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        payload[f"{prefix}/{key}" if prefix else key] = value

            def note(self, name, body):
                config[name] = body

        runner = ReportShapeTests._runner(rows=[0, 9])
        runner.logger = Logger()
        scored = {
            "episodes": 4,
            "return_mean": 1.0,
            "return_std": 0.5,
            "episode_length_mean": 900.0,
            "episode_length_max": 1000.0,
            "terminated_fraction": 0.25,
            "velocity_tracking_error_mean": 0.4,
            "velocity_tracking_error_yaw_mean": 0.3,
            "fall_rate": 0.25,
            "path_length_mean": 7.4,
            "displacement_mean": 0.39,
            "straightness_mean": 0.05,
            "commanded_path_mean": 7.8,
            "path_efficiency_mean": 0.95,
            "displacement_efficiency_mean": 0.05,
            "command_progress_mean": 0.2,
            "command_progress_efficiency_mean": 0.03,
            "travel_episodes": 4,
            "transitions": 128,
        }
        report = {"episodes": 4, "evaluation_config": "bridged"}
        for row in (0, 9):
            metadata = {
                "terrain_row": row,
                "sub_terrains": {"stairs": {"cfg_class": "x"}},
            }
            report.update(
                {
                    f"{STRATIFIED_EVALUATION_PROFILE}/row_{row}/{key}": value
                    for key, value in {**scored, "condition_metadata": metadata}.items()
                }
            )
        report[f"{STRATIFIED_EVALUATION_PROFILE}/rows"] = [0, 9]
        runner._log_evaluation_report(report)

        for row in (0, 9):
            for field in (
                *GATE_METRIC_FIELDS,
                "path_length_mean",
                "displacement_mean",
                "straightness_mean",
                "path_efficiency_mean",
                "command_progress_efficiency_mean",
            ):
                self.assertIn(f"eval/stratified/row_{row}/{field}", payload)
            # The resolved terrain is config, never a metric key.
            self.assertEqual(
                config[f"evaluation_conditions/stratified/row_{row}"]["terrain_row"],
                row,
            )

        # No flat historical key: the condition is new, so it inherits none of the key
        # shape the logging policy is renaming away from.
        self.assertEqual(
            [
                key
                for key in payload
                if key.startswith(f"{STRATIFIED_EVALUATION_PROFILE}/")
            ],
            [],
        )


if __name__ == "__main__":
    unittest.main()


class _CirclingEnv:
    """Two robots walking one full circle, then truncating where they started.

    Scripted rather than simulated, because the thing under test is arithmetic: with
    displacement alone this rollout is indistinguishable from a robot that never moved.
    """

    RADIUS = 1.5
    STEPS = 36

    def __init__(self, num_envs: int) -> None:
        import torch

        self.torch = torch
        self.device = "cpu"
        self.num_envs = num_envs
        self.step_index = 0
        self.closed = False
        self.evaluation_metadata: dict = {}

    def _position(self, index: int):
        angle = 2.0 * math.pi * index / self.STEPS
        return self.RADIUS * math.cos(angle), self.RADIUS * math.sin(angle)

    def reset(self):
        torch = self.torch
        return torch.zeros(self.num_envs, 285), torch.zeros(self.num_envs, 300)

    def step(self, action):
        from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_KEY

        torch = self.torch
        self.step_index += 1
        x, y = self._position(self.step_index)
        # STEPS + 1, so the loop closes on the FIRST OBSERVED position rather than on the
        # reset position. Step 1 is where the evaluator starts measuring -- it has no
        # predecessor to difference against -- and step STEPS+1 lands back on it.
        done = self.step_index >= self.STEPS + 1
        ones = torch.ones(self.num_envs)
        info = {
            E3_TWIST_SNAPSHOT_KEY: {
                "velocity_error_xy": ones * 0.5,
                "velocity_error_yaw": ones * 0.1,
                "fell_over": torch.zeros(self.num_envs, dtype=torch.bool),
                "planar_position_x": ones * x,
                "planar_position_y": ones * y,
                "commanded_speed": ones,
                "command_progress_rate": ones * 0.4,
            }
        }
        return (
            torch.zeros(self.num_envs, 285),
            torch.zeros(self.num_envs, 300),
            torch.zeros(self.num_envs),
            torch.zeros(self.num_envs, dtype=torch.bool),
            torch.full((self.num_envs,), done, dtype=torch.bool),
            info,
        )

    def close(self) -> None:
        self.closed = True


class CirclingRolloutTests(unittest.TestCase):
    """The rollout arithmetic, on the exact trajectory that broke the old metric."""

    STEP_DT = 0.02

    def _report(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import torch

        from scaldp.runs.runner import CTrudiMjlabRunner

        num_envs = 2
        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = {
            "task_id": "Unitree-G1-Waves",
            "evaluation": {"terrain_seed": 0, "command_seed": 0, "sampler": "ode"},
        }
        runner.logger = SimpleNamespace(run_id=None)
        runner.trainer = SimpleNamespace(
            actor=SimpleNamespace(
                sample=lambda observation, sampler, generator: torch.zeros(num_envs, 29)
            ),
            actor_normalizer=lambda observation: observation,
            global_transitions=7,
        )
        env = _CirclingEnv(num_envs)
        with tempfile.TemporaryDirectory() as directory:
            runner.log_dir = Path(directory)
            with patch("scaldp.envs.mjlab.build_mjlab_env", return_value=env):
                return runner._evaluate_single(
                    num_envs,
                    play_env=True,
                    condition=STRATIFIED_EVALUATION_PROFILE,
                    terrain_row=9,
                )

    def test_a_closed_loop_reads_as_walking_not_as_standing_still(self) -> None:
        report = self._report()
        chord = 2.0 * _CirclingEnv.RADIUS * math.sin(math.pi / _CirclingEnv.STEPS)
        # 36 chords over 37 steps: the first step has no predecessor to difference
        # against, so it contributes position but no path.
        self.assertAlmostEqual(report["path_length_mean"], 36 * chord, places=5)
        # And displacement says the robot went nowhere -- which, on its own, is exactly
        # what a motionless robot would have reported. The circle starts at step 1 and
        # closes at step 36, so the start and the end are the same point.
        self.assertAlmostEqual(report["displacement_mean"], 0.0, places=5)
        self.assertAlmostEqual(report["straightness_mean"], 0.0, places=5)

    def test_displacement_is_measured_from_the_episode_not_from_env_origins(
        self,
    ) -> None:
        # The scripted env publishes no `env_origins` at all. If the runner were still
        # reading the curriculum's quantity, this rollout could not produce a number --
        # and on the real play grid it produced an 8-to-36 m tile-to-tile offset.
        report = self._report()
        self.assertIn("displacement_mean", report)
        self.assertIn(
            "spawn_reference", report["condition_metadata"]["travel_metric_definitions"]
        )

    def test_the_efficiencies_divide_by_the_integrated_commanded_path(self) -> None:
        report = self._report()
        commanded_path = (_CirclingEnv.STEPS + 1) * 1.0 * self.STEP_DT
        self.assertAlmostEqual(report["commanded_path_mean"], commanded_path, places=6)
        self.assertAlmostEqual(
            report["path_efficiency_mean"],
            report["path_length_mean"] / commanded_path,
            places=5,
        )
        self.assertAlmostEqual(report["displacement_efficiency_mean"], 0.0, places=6)
        self.assertEqual(report["travel_episodes"], 2)

    def test_progress_along_the_commanded_heading_is_integrated_and_signed(
        self,
    ) -> None:
        report = self._report()
        self.assertAlmostEqual(
            report["command_progress_mean"],
            (_CirclingEnv.STEPS + 1) * 0.4 * self.STEP_DT,
            places=6,
        )
        self.assertAlmostEqual(
            report["command_progress_efficiency_mean"], 0.4, places=5
        )

    def test_the_per_episode_record_keeps_all_four_travelled_lengths(self) -> None:
        detail = self._report()["episodes_detail"]
        for field in (
            "path_length",
            "displacement",
            "commanded_path",
            "command_progress",
        ):
            self.assertEqual(len(detail[field]), 2, field)

    def test_the_row_metadata_carries_the_circling_warning(self) -> None:
        metadata = self._report()["condition_metadata"]
        self.assertEqual(metadata["terrain_row"], 9)
        self.assertIn(
            "CIRCLING-BLIND", metadata["travel_metric_definitions"]["displacement"]
        )
