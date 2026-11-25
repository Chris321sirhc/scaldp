"""Rejection cases for the seeded-resume verifier (scripts/check_trudi_seeded_resume.py).

The verifier's gating checks must refuse malformed evidence rather than pass an
empty loop: empty arrays, NaNs, a wrong live assignment, a missing environment,
an origin that disagrees with the terrain grid, declared flags in place of
measured ones. The first-episode distance ceiling is a smoke threshold: a
correctly placed episode beyond it still passes.
"""

from __future__ import annotations

import copy
import unittest

from scripts.check_trudi_seeded_resume import (
    EXPECTED_STARTUP_VERSION,
    FIRST_EP_DISTANCE_SMOKE_THRESHOLD_M,
    check_first_episodes,
    check_startup_record,
    summarize,
)

NUM_ENVS = 4
TILE = 8.0
CONTRACT = (285, 300)
SEED_LEVELS = [0, 0, 0, 1]
SEED_TYPES = [1, 1, 3, 2]


def _grid() -> list[list[list[float]]]:
    return [
        [[row * TILE, column * TILE, 0.0] for column in range(4)] for row in range(2)
    ]


def _valid_record() -> dict:
    grid = _grid()
    origins = [grid[level][kind] for level, kind in zip(SEED_LEVELS, SEED_TYPES)]
    offsets = [(0.4, -0.3), (-0.49, 0.1), (0.0, 0.5), (0.2, -0.2)]
    return {
        "version": EXPECTED_STARTUP_VERSION,
        "num_envs": NUM_ENVS,
        "live_levels": list(SEED_LEVELS),
        "live_types": list(SEED_TYPES),
        "terrain_origins": grid,
        "live_env_origins": [list(origin) for origin in origins],
        "pre_reset_root_pos": [[0.1, 0.2, 0.8] for _ in range(NUM_ENVS)],
        "pre_reset_root_yaw": [0.5, -1.0, 2.0, 3.0],
        "post_reset_root_pos": [
            [origin[0] + dx, origin[1] + dy, 0.8]
            for origin, (dx, dy) in zip(origins, offsets)
        ],
        "post_reset_root_yaw": [-2.9, 0.1, 1.5, 3.1],
        "reset_base_pose_range": {
            "x": [-0.5, 0.5],
            "y": [-0.5, 0.5],
            "yaw": [-3.14, 3.14],
        },
        "measured": {
            "suppression_wrapper_invocations": 1,
            "assignment_changed_by_reset": False,
            "postprocess_calls": 1,
            "history_updates": 1,
            "episode_clock_max": 0,
            "root_state_replaced_envs": NUM_ENVS,
            "normalizer_state_unchanged": True,
        },
        "obs_dims": {"actor": 285, "critic": 300},
        "push_robot": {
            "interval_range_s": [5.0, 6.0],
            "timer_min": 5.1,
            "timer_max": 5.9,
        },
        "command": {"init_velocity_prob": 0.0, "shape": [NUM_ENVS, 3], "finite": True},
    }


def _audit_row(env_id: int, distance: float = 0.6, **overrides) -> dict:  # noqa: ANN003
    row = {
        "env_id": env_id,
        "distance": distance,
        "row_before": SEED_LEVELS[env_id],
        "row_after": SEED_LEVELS[env_id],
        "episode_steps": 48,
        "move_up": False,
        "move_down": True,
        "replay_consistent": True,
    }
    row.update(overrides)
    return row


def _failed(checks: dict) -> set[str]:
    return {
        name for name, entry in checks.items() if entry["gating"] and not entry["pass"]
    }


class StartupRecordTests(unittest.TestCase):
    def _check(self, record: dict) -> dict:
        return check_startup_record(record, SEED_LEVELS, SEED_TYPES, NUM_ENVS, CONTRACT)

    def test_valid_record_passes_every_gating_check(self) -> None:
        checks = self._check(_valid_record())
        self.assertEqual(_failed(checks), set())
        self.assertTrue(summarize(checks)["all_pass"])
        self.assertEqual(
            checks["info_pre_reset_roots_off_seeded_tile"]["detail"]["count"], NUM_ENVS
        )

    def test_valid_staggered_randomized_clock_record_passes(self) -> None:
        # Fix B: the measured episode_clock_max must equal the recorded draw's
        # max (not zero), every offset must sit inside [0, horizon), and the
        # draw must have nonzero spread across at least two 128-step bins.
        record = _valid_record()
        record["initial_episode_clocks"] = {
            "mode": "randomized",
            "max_episode_length": 1000,
            "offsets": [29, 939, 0, 512],
        }
        record["measured"]["episode_clock_max"] = 939
        checks = self._check(record)
        self.assertEqual(_failed(checks), set())
        self.assertTrue(checks["b_initial_episode_clocks_drawn_within_horizon"]["pass"])
        self.assertTrue(
            checks["b_initial_episode_clocks_have_required_stagger"]["pass"]
        )

    def test_all_zero_randomized_clock_offsets_are_rejected(self) -> None:
        record = _valid_record()
        record["initial_episode_clocks"] = {
            "mode": "randomized",
            "max_episode_length": 1000,
            "offsets": [0] * NUM_ENVS,
        }
        record["measured"]["episode_clock_max"] = 0
        self.assertIn(
            "b_initial_episode_clocks_have_required_stagger",
            _failed(self._check(record)),
        )

    def test_randomized_clocks_without_offsets_are_rejected(self) -> None:
        record = _valid_record()
        record["initial_episode_clocks"] = {
            "mode": "randomized",
            "max_episode_length": 1000,
        }
        failed = _failed(self._check(record))
        self.assertIn("b_initial_episode_clocks_drawn_within_horizon", failed)
        self.assertIn("b_initial_episode_clocks_have_required_stagger", failed)

    def test_randomized_clocks_without_horizon_are_rejected(self) -> None:
        record = _valid_record()
        record["initial_episode_clocks"] = {
            "mode": "randomized",
            "offsets": [29, 939, 0, 512],
        }
        record["measured"]["episode_clock_max"] = 939
        failed = _failed(self._check(record))
        self.assertIn("b_initial_episode_clocks_drawn_within_horizon", failed)
        self.assertIn("b_initial_episode_clocks_have_required_stagger", failed)

    def test_clock_max_that_disagrees_with_the_draw_is_rejected(self) -> None:
        record = _valid_record()
        record["initial_episode_clocks"] = {
            "mode": "randomized",
            "max_episode_length": 1000,
            "offsets": [29, 939, 0, 512],
        }
        record["measured"]["episode_clock_max"] = 0
        self.assertIn("b_completion_phase_measured", _failed(self._check(record)))

    def test_offset_outside_the_horizon_is_rejected(self) -> None:
        record = _valid_record()
        record["initial_episode_clocks"] = {
            "mode": "randomized",
            "max_episode_length": 1000,
            "offsets": [29, 1000, 0, 512],
        }
        record["measured"]["episode_clock_max"] = 1000
        self.assertIn(
            "b_initial_episode_clocks_drawn_within_horizon",
            _failed(self._check(record)),
        )

    def test_empty_arrays_are_rejected(self) -> None:
        record = _valid_record()
        record["post_reset_root_pos"] = []
        record["live_env_origins"] = []
        record["post_reset_root_yaw"] = []
        failed = _failed(self._check(record))
        self.assertTrue(
            {
                "a_roots_on_live_origins",
                "a_yaws_inside_reset_base_range",
                "b_live_origins_match_terrain_grid",
            }
            <= failed
        )
        self.assertFalse(summarize(self._check(record))["all_pass"])

    def test_nan_position_is_rejected(self) -> None:
        record = _valid_record()
        record["post_reset_root_pos"][2][0] = float("nan")
        self.assertIn("a_roots_on_live_origins", _failed(self._check(record)))

    def test_nan_yaw_is_rejected(self) -> None:
        record = _valid_record()
        record["post_reset_root_yaw"][1] = float("nan")
        failed = _failed(self._check(record))
        self.assertIn("a_yaws_inside_reset_base_range", failed)
        self.assertIn("a_reset_event_replaced_root_state", failed)

    def test_nan_origin_is_rejected(self) -> None:
        record = _valid_record()
        record["live_env_origins"][0][1] = float("nan")
        failed = _failed(self._check(record))
        self.assertIn("b_live_origins_match_terrain_grid", failed)
        self.assertIn("a_roots_on_live_origins", failed)

    def test_wrong_live_assignment_is_rejected(self) -> None:
        record = _valid_record()
        record["live_types"] = [1, 1, 2, 3]
        self.assertIn("b_live_assignment_equals_seed", _failed(self._check(record)))

    def test_missing_environment_is_rejected(self) -> None:
        record = _valid_record()
        for key in (
            "live_levels",
            "live_types",
            "live_env_origins",
            "post_reset_root_pos",
            "post_reset_root_yaw",
        ):
            record[key] = record[key][:-1]
        failed = _failed(self._check(record))
        self.assertTrue(
            {
                "b_live_assignment_equals_seed",
                "b_live_origins_match_terrain_grid",
                "a_roots_on_live_origins",
                "a_yaws_inside_reset_base_range",
            }
            <= failed
        )

    def test_origin_mismatched_with_the_grid_is_rejected(self) -> None:
        # Env 2's origin and root moved together one tile over: roots agree with
        # the recorded origin, so only the grid lookup can catch it.
        record = _valid_record()
        record["live_env_origins"][2][1] += TILE
        record["post_reset_root_pos"][2][1] += TILE
        failed = _failed(self._check(record))
        self.assertEqual(failed, {"b_live_origins_match_terrain_grid"})

    def test_root_off_its_origin_is_rejected(self) -> None:
        record = _valid_record()
        record["post_reset_root_pos"][3][0] += 0.6
        self.assertEqual(_failed(self._check(record)), {"a_roots_on_live_origins"})

    def test_unreplaced_root_state_is_rejected(self) -> None:
        record = _valid_record()
        record["pre_reset_root_pos"][1] = list(record["post_reset_root_pos"][1])
        record["pre_reset_root_yaw"][1] = record["post_reset_root_yaw"][1]
        self.assertIn("a_reset_event_replaced_root_state", _failed(self._check(record)))

    def test_declared_flags_do_not_substitute_for_measured_evidence(self) -> None:
        record = _valid_record()
        del record["measured"]
        record["curriculum_suppressed_during_reset"] = True
        record["history_updates"] = 1
        failed = _failed(self._check(record))
        self.assertIn("b_curriculum_suppression_measured", failed)
        self.assertIn("b_completion_phase_measured", failed)

    def test_boolean_counts_are_not_integers(self) -> None:
        record = _valid_record()
        record["measured"]["suppression_wrapper_invocations"] = True
        self.assertIn("b_curriculum_suppression_measured", _failed(self._check(record)))

    def test_changed_assignment_during_reset_is_rejected(self) -> None:
        record = _valid_record()
        record["measured"]["assignment_changed_by_reset"] = True
        self.assertIn("b_curriculum_suppression_measured", _failed(self._check(record)))

    def test_timer_outside_window_and_bad_obs_dims_are_rejected(self) -> None:
        record = _valid_record()
        record["push_robot"]["timer_max"] = 6.5
        record["obs_dims"]["critic"] = 299
        failed = _failed(self._check(record))
        self.assertEqual(
            failed, {"b_push_timer_inside_window", "b_observation_dims_match_contract"}
        )

    def test_command_width_other_than_three_is_rejected(self) -> None:
        record = _valid_record()
        record["command"]["shape"] = [NUM_ENVS, 1]
        self.assertEqual(
            _failed(self._check(record)), {"b_command_state_shape_and_finite"}
        )

    def test_old_v1_record_is_rejected(self) -> None:
        record = copy.deepcopy(_valid_record())
        record["version"] = "trudi-training-start/v1"
        self.assertIn(
            "start_record_version_and_env_count", _failed(self._check(record))
        )


class FirstEpisodeTests(unittest.TestCase):
    def _rows(self) -> list[dict]:
        return [_audit_row(env_id) for env_id in range(NUM_ENVS)] + [_audit_row(0, 0.2)]

    def test_valid_rows_pass(self) -> None:
        checks = check_first_episodes(self._rows(), SEED_LEVELS, NUM_ENVS)
        self.assertEqual(_failed(checks), set())
        self.assertTrue(checks["smoke_first_episode_distance_under_threshold"]["pass"])

    def test_correctly_placed_episode_beyond_the_smoke_threshold_still_passes(
        self,
    ) -> None:
        rows = self._rows()
        rows[1] = _audit_row(
            1, FIRST_EP_DISTANCE_SMOKE_THRESHOLD_M + 1.4, episode_steps=900
        )
        checks = check_first_episodes(
            rows, SEED_LEVELS, NUM_ENVS
        ) | check_startup_record(
            _valid_record(), SEED_LEVELS, SEED_TYPES, NUM_ENVS, CONTRACT
        )
        smoke = checks["smoke_first_episode_distance_under_threshold"]
        self.assertFalse(smoke["pass"])
        self.assertFalse(smoke["gating"])
        self.assertTrue(summarize(checks)["all_pass"])

    def test_nan_distance_is_rejected(self) -> None:
        rows = self._rows()
        rows[2]["distance"] = float("nan")
        failed = _failed(check_first_episodes(rows, SEED_LEVELS, NUM_ENVS))
        self.assertIn("c_audit_rows_well_formed", failed)
        self.assertIn("c_every_env_has_a_first_episode", failed)

    def test_missing_environment_is_rejected(self) -> None:
        rows = [row for row in self._rows() if row["env_id"] != 3]
        failed = _failed(check_first_episodes(rows, SEED_LEVELS, NUM_ENVS))
        self.assertEqual(failed, {"c_every_env_has_a_first_episode"})

    def test_env_id_outside_the_run_is_rejected(self) -> None:
        rows = self._rows() + [_audit_row(0)]
        rows[-1]["env_id"] = NUM_ENVS
        self.assertIn(
            "c_audit_rows_well_formed",
            _failed(check_first_episodes(rows, SEED_LEVELS, NUM_ENVS)),
        )

    def test_empty_audit_is_rejected(self) -> None:
        failed = _failed(check_first_episodes([], SEED_LEVELS, NUM_ENVS))
        self.assertTrue(
            {
                "c_audit_rows_well_formed",
                "c_every_env_has_a_first_episode",
                "e_replay_consistency_covers_every_row",
            }
            <= failed
        )

    def test_first_episode_on_the_wrong_row_is_rejected(self) -> None:
        rows = self._rows()
        rows[3]["row_before"] = 0
        rows[3]["row_after"] = 0
        self.assertIn(
            "c_first_episode_evaluated_on_seeded_row",
            _failed(check_first_episodes(rows, SEED_LEVELS, NUM_ENVS)),
        )

    def test_majority_promotion_and_replay_inconsistency_are_rejected(self) -> None:
        rows = self._rows()
        for env_id in range(3):
            rows[env_id]["move_up"] = True
        rows[4]["replay_consistent"] = False
        failed = _failed(check_first_episodes(rows, SEED_LEVELS, NUM_ENVS))
        self.assertEqual(
            failed, {"d_no_majority_promotion", "e_replay_consistency_covers_every_row"}
        )


class SummaryTests(unittest.TestCase):
    def test_no_gating_checks_is_not_a_pass(self) -> None:
        self.assertFalse(summarize({})["all_pass"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
