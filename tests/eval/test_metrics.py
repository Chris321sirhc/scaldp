import dataclasses
import unittest

from scaldp.eval.interfaces import (
    EpisodeRecord,
    EvalCell,
    PolicyRef,
    Condition,
    FileRef,
    StepSnapshot,
)
from scaldp.eval.metrics import (
    MetricSink,
    summarize_records,
    bootstrap_difference,
    summarize_rows,
)


def cell(
    metrics=(
        "task_return_v1",
        "survival_v1",
        "fall_v1",
        "tracking_xy_v1",
        "tracking_yaw_v1",
        "travel_v1",
    ),
):
    policy = PolicyRef(
        "p",
        "ppo_rsl_rl",
        "scan",
        FileRef("model.pt", "a" * 64),
        "deterministic_mean",
        {},
    )
    condition = Condition(
        "stairs",
        "go2",
        "native",
        {"scan": {"task_id": "stairs"}},
        "native_stratified_v2",
        (0,),
        2,
        2,
        50,
        3,
        "reward-v1",
        {"terrain": 0, "command": 0, "sensor": 0, "actor": 9},
        (1.0,),
        metrics,
    )
    return EvalCell("cell", "spec", "suite", policy, condition, 0, 2, 1.0)


def rec(
    i, metrics, *, steps=3, terminated=False, truncated=True, censored=False, ret=0.0
):
    return EpisodeRecord(
        "cell", i, 0, i, 0, 9, ret, steps, terminated, truncated, censored, {}, metrics
    )


class MetricTests(unittest.TestCase):
    def test_known_time_means_fall_and_travel(self):
        sink = MetricSink()
        sink.begin(cell(), 0, StepSnapshot({}))
        # First position is x=0. The first displacement is deliberately omitted,
        # matching the legacy path definition; subsequent deltas are 3m and 4m.
        sink.observe(
            StepSnapshot(
                {
                    "velocity_error_xy": [2.0],
                    "velocity_error_yaw": [1.0],
                    "fell_over": [False],
                    "planar_position_x": [1.0],
                    "planar_position_y": [0.0],
                    "commanded_speed": [2.0],
                    "command_progress_rate": [1.0],
                }
            ),
            (0,),
            0.1,
        )
        sink.observe(
            StepSnapshot(
                {
                    "velocity_error_xy": [4.0],
                    "velocity_error_yaw": [3.0],
                    "fell_over": [True],
                    "planar_position_x": [4.0],
                    "planar_position_y": [0.0],
                    "commanded_speed": [2.0],
                    "command_progress_rate": [1.0],
                }
            ),
            (0,),
            0.2,
        )
        sink.observe(
            StepSnapshot(
                {
                    "velocity_error_xy": [6.0],
                    "velocity_error_yaw": [5.0],
                    "fell_over": [False],
                    "planar_position_x": [4.0],
                    "planar_position_y": [4.0],
                    "commanded_speed": [2.0],
                    "command_progress_rate": [1.0],
                }
            ),
            (0,),
            0.1,
        )
        m = sink.finish(0, rec(0, {}, steps=3))
        self.assertAlmostEqual(m["tracking_xy_v1"]["value"], 4.0)
        self.assertAlmostEqual(m["tracking_yaw_v1"]["value"], 3.0)
        self.assertTrue(m["fall_v1"]["value"])
        self.assertEqual(m["travel_v1"]["path_length"]["value"], 7.0)
        self.assertAlmostEqual(m["travel_v1"]["displacement"]["value"], 5.0)
        self.assertAlmostEqual(m["travel_v1"]["commanded_path"]["value"], 0.8)
        self.assertAlmostEqual(m["travel_v1"]["path_efficiency"]["value"], 8.75)

    def test_missing_capabilities_are_null_with_reasons(self):
        sink = MetricSink(("fall_v1", "tracking_xy_v1", "travel_v1"))
        sink.begin(cell(), 0, StepSnapshot({}))
        sink.observe(StepSnapshot({}), (0,), 0.02)
        metrics = sink.finish(0, rec(0, {}))
        self.assertIsNone(metrics["fall_v1"]["value"])
        self.assertEqual(metrics["fall_v1"]["reason"], "fall_capability_unavailable")
        self.assertIsNone(metrics["tracking_xy_v1"]["value"])
        self.assertIsNone(metrics["travel_v1"]["path_length"]["value"])

    def test_survival_uses_horizon_exposure_and_preserves_all_end_facts(self):
        sink = MetricSink(("survival_v1", "fall_v1"))
        sink.begin(cell(), 0, StepSnapshot({}))
        sink.observe(StepSnapshot({"fell_over": [False]}), (0,), 0.02)
        early = sink.finish(
            0, rec(0, {}, steps=2, terminated=False, truncated=True, censored=False)
        )["survival_v1"]
        self.assertFalse(early["survived_to_horizon"])
        self.assertTrue(early["truncated"])
        self.assertFalse(early["horizon_censored"])
        sink.begin(cell(), 0, StepSnapshot({}))
        capped = sink.finish(
            0, rec(1, {}, steps=3, terminated=False, truncated=True, censored=True)
        )["survival_v1"]
        self.assertTrue(capped["survived_to_horizon"])
        self.assertTrue(capped["horizon_censored"])
        sink.begin(cell(), 0, StepSnapshot({}))
        success = sink.finish(0, rec(2, {}, steps=2, terminated=True, truncated=False))[
            "survival_v1"
        ]
        self.assertFalse(success["survived_to_horizon"])
        self.assertTrue(success["terminated"])
        sink.begin(cell(), 0, StepSnapshot({}))
        sink.observe(StepSnapshot({"fell_over": [False]}), (0,), 0.02)
        success_fall = sink.finish(
            0, rec(2, {}, steps=2, terminated=True, truncated=False)
        )
        self.assertFalse(success_fall["fall_v1"]["value"])

    def test_episode_population_sd_independent_ci_and_unpaired_difference(self):
        records = [
            rec(0, {"task_return_v1": {"value": 1.0, "reason": None}}, ret=1.0),
            rec(1, {"task_return_v1": {"value": 3.0, "reason": None}}, ret=3.0),
        ]
        summary = summarize_records(
            records, ("task_return_v1",), analysis_seed=41, bootstrap_replicates=200
        )
        item = summary["metrics"]["task_return_v1"]
        self.assertEqual(item["mean"], 2.0)
        self.assertEqual(item["population_sd"], 1.0)
        self.assertIsNotNone(item["trial_ci_95"])
        diff = bootstrap_difference(
            [1.0, 2.0], [3.0, 4.0], analysis_seed=41, replicates=200
        )
        self.assertEqual(diff["pairing"], "unpaired")
        self.assertEqual(diff["estimate"], 2.0)
        self.assertEqual(diff["valid_counts"], [2, 2])
        partial = summarize_records(
            records[:1],
            ("task_return_v1",),
            requested_count=3,
            failure_reason="step_failed",
            analysis_seed=41,
            bootstrap_replicates=100,
        )
        self.assertEqual(partial["episodes_actual"], 1)
        self.assertEqual(partial["episodes_requested"], 3)
        self.assertEqual(
            partial["metrics"]["task_return_v1"]["invalid_reasons"][
                "episode_not_completed"
            ],
            2,
        )
        self.assertEqual(partial["failure_reason"], "step_failed")

    def test_nested_survival_fall_and_travel_channels_are_summarized(self):
        one = rec(
            0,
            {
                "survival_v1": {"survived_to_horizon": True, "survival_seconds": 2.0},
                "fall_v1": {"value": False, "reason": None},
                "travel_v1": {
                    "path_length": {"value": 4.0, "reason": None},
                    "displacement": {"value": 3.0, "reason": None},
                    "straightness": {"value": 0.75, "reason": None},
                    "commanded_path": {"value": 2.0, "reason": None},
                    "path_efficiency": {"value": 2.0, "reason": None},
                    "displacement_efficiency": {"value": 1.5, "reason": None},
                    "command_progress": {"value": 1.0, "reason": None},
                    "command_progress_efficiency": {"value": 0.5, "reason": None},
                    "travel_episodes": 1,
                },
            },
        )
        two = rec(
            1,
            {
                "survival_v1": {"survived_to_horizon": False, "survival_seconds": 1.0},
                "fall_v1": {"value": True, "reason": None},
                "travel_v1": {
                    key: {"value": val, "reason": None}
                    for key, val in {
                        "path_length": 6.0,
                        "displacement": 2.0,
                        "straightness": 0.5,
                        "commanded_path": 4.0,
                        "path_efficiency": 1.5,
                        "displacement_efficiency": 0.5,
                        "command_progress": 2.0,
                        "command_progress_efficiency": 0.5,
                    }.items()
                }
                | {"travel_episodes": 1},
            },
        )
        summary = summarize_records(
            [one, two],
            ("survival_v1", "fall_v1", "travel_v1"),
            analysis_seed=2,
            bootstrap_replicates=100,
        )
        self.assertEqual(
            summary["metrics"]["survival_v1"]["survived_to_horizon_fraction"], 0.5
        )
        self.assertEqual(summary["metrics"]["fall_v1"]["mean"], 0.5)
        self.assertEqual(
            summary["metrics"]["travel_v1"]["fields"]["path_length"]["mean"], 5.0
        )

    def test_declared_weighted_row_means_do_not_weight_by_episode_count(self):
        low = [rec(0, {"task_return_v1": {"value": 1.0, "reason": None}})]
        high = [
            rec(i, {"task_return_v1": {"value": 3.0, "reason": None}}) for i in range(4)
        ]
        result = summarize_rows(
            {0: low, 3: high},
            {0: 0.75, 3: 0.25},
            ("task_return_v1",),
            analysis_seed=9,
            bootstrap_replicates=100,
        )
        self.assertEqual(result["aggregate"]["task_return_v1"]["mean"]["value"], 1.5)
        self.assertEqual(
            result["aggregate"]["task_return_v1"]["mean"]["row_weights"],
            {"0": 0.75, "3": 0.25},
        )


if __name__ == "__main__":
    unittest.main()
