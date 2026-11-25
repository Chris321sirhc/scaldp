"""Routed `stratified_v2`, post hoc (H-E51/H-E55, hub brief BV).

A fake mixed-family env drives the real `CTrudiMjlabRunner._evaluate_single`, so these
tests pin the runner path itself: the row/family stamp, the post-hoc-only lift of the
routed refusal, and that the experts and a student are scored under one fingerprint.
"""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scaldp.envs.mjlab import (
    E3_TRAVEL_SNAPSHOT_FIELDS,
    E3_TWIST_SNAPSHOT_FIELDS,
    E3_TWIST_SNAPSHOT_KEY,
)
from scaldp.supervision.oracle import OracleLabelBatch
from scaldp.training_eval.routed_stratified import (
    CLIP_REMOVED_EVENTS,
    POSTHOC_ATTRIBUTE,
    ROUTED_STRATIFIED_PROFILE,
    OracleRouterActor,
    OracleRouterTrainer,
    SinglePpoActor,
    SinglePpoTrainer,
    clip_column,
    clip_filename,
    configure_clip_env,
    episode_stamps,
    json_safe,
    row_tile_assignment,
    summarize_episodes,
)
from scaldp.runs.runner import CTrudiMjlabRunner
from scaldp.envs.terrain import build_column_map

FAMILIES = ("stairs", "slopes", "rough", "waves")
SUB_TERRAINS = {
    "pyramid_stairs": SimpleNamespace(proportion=0.25),
    "hf_pyramid_slope": SimpleNamespace(proportion=0.25),
    "random_rough": SimpleNamespace(proportion=0.25),
    "wave_terrain": SimpleNamespace(proportion=0.25),
}
NUM_ROWS, NUM_COLS = 10, 8
COLUMN_MAP = build_column_map(SUB_TERRAINS, NUM_COLS)


class FakeRoutedEnv:
    """Enough of `MixedFamilyEnv` for one evaluation: a pinned grid and a snapshot.

    Each robot walks +x at a speed that depends on its column's family, and an env on a
    "stairs" column ends early at step 40 (terminated, fell), so the per-family numbers
    differ and a stamp that pointed at the wrong episodes would show.
    """

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.device = "cpu"
        self.column_map = COLUMN_MAP
        self.oracle = SimpleNamespace(families=FAMILIES)
        generator = SimpleNamespace(
            num_rows=NUM_ROWS,
            num_cols=NUM_COLS,
            difficulty_range=(0.0, 1.0),
            sub_terrains=dict(SUB_TERRAINS),
            seed=0,
            size=(8.0, 8.0),
            border_width=20.0,
            curriculum=True,
        )
        origins = torch.zeros(NUM_ROWS, NUM_COLS, 3)
        terrain = SimpleNamespace(
            terrain_origins=origins,
            terrain_levels=torch.zeros(num_envs, dtype=torch.long),
            terrain_types=torch.zeros(num_envs, dtype=torch.long),
            env_origins=torch.zeros(num_envs, 3),
        )
        self.env = SimpleNamespace(
            cfg=SimpleNamespace(
                scene=SimpleNamespace(
                    terrain=SimpleNamespace(terrain_generator=generator)
                ),
                episode_length_s=20.0,
            ),
            scene=SimpleNamespace(terrain=terrain),
            device="cpu",
            num_envs=num_envs,
            step_dt=0.02,
        )
        self.closed = False
        self.steps = 0

    def _labels(self) -> torch.Tensor:
        lookup = torch.tensor([FAMILIES.index(entry.family) for entry in COLUMN_MAP])
        return lookup[self.env.scene.terrain.terrain_types]

    def terrain_labels(self) -> OracleLabelBatch:
        terrain = self.env.scene.terrain
        ones = torch.ones(self.num_envs, dtype=torch.bool)
        return OracleLabelBatch(
            labels=self._labels(),
            columns=terrain.terrain_types.clone(),
            rows=terrain.terrain_levels.clone(),
            column_in_range=ones,
            row_in_range=ones,
        )

    def reset(self):
        self.steps = 0
        self.x = torch.zeros(self.num_envs)
        return torch.zeros(self.num_envs, 3), torch.zeros(self.num_envs, 3)

    def step(self, action):
        self.steps += 1
        speed = 0.2 + 0.1 * self._labels().float()
        self.x = self.x + speed * 0.02
        stairs = self._labels() == 0
        terminated = stairs & (self.steps >= 40)
        truncated = torch.full((self.num_envs,), self.steps >= 1000)
        snapshot = {
            E3_TWIST_SNAPSHOT_FIELDS[0]: 0.1 * torch.ones(self.num_envs),
            E3_TWIST_SNAPSHOT_FIELDS[1]: 0.05 * torch.ones(self.num_envs),
            E3_TWIST_SNAPSHOT_FIELDS[2]: terminated.clone(),
            E3_TRAVEL_SNAPSHOT_FIELDS[0]: self.x.clone(),
            E3_TRAVEL_SNAPSHOT_FIELDS[1]: torch.zeros(self.num_envs),
            E3_TRAVEL_SNAPSHOT_FIELDS[2]: 0.5 * torch.ones(self.num_envs),
            E3_TRAVEL_SNAPSHOT_FIELDS[3]: speed.clone(),
        }
        reward = torch.ones(self.num_envs) + action.sum(dim=-1)
        return (
            torch.zeros(self.num_envs, 3),
            torch.zeros(self.num_envs, 3),
            reward,
            terminated,
            truncated,
            {E3_TWIST_SNAPSHOT_KEY: snapshot},
        )

    def close(self) -> None:
        self.closed = True


class ZeroActor:
    def sample(self, observation, sampler=None, generator=None):
        return torch.zeros(observation.shape[0], 2)


class FakeRouter:
    families = FAMILIES

    def deterministic_targets(self, observation, labels):
        # Expert i outputs i + 10 on every joint, so routing and clamping are visible.
        return (labels.float() + 10.0).unsqueeze(-1).repeat(1, 2) - 10.0


def routed_settings():
    return SimpleNamespace(
        routing=SimpleNamespace(families=FAMILIES), teacher_action_distance=False
    )


def student_trainer():
    return SimpleNamespace(
        actor=ZeroActor(),
        actor_normalizer=lambda raw: raw,
        guided_settings=routed_settings(),
        global_transitions=0,
        iteration=0,
    )


def make_runner(trainer, *, posthoc: bool = True) -> CTrudiMjlabRunner:
    runner = object.__new__(CTrudiMjlabRunner)
    runner.config = {
        "task_id": "Unitree-Go2-Rough-G1Cmd",
        "evaluation": {
            "terrain_seed": 0,
            "command_seed": 0,
            "max_episode_steps": 1000,
            "sampler": "ode",
        },
    }
    runner.env = SimpleNamespace(device="cpu")
    runner.trainer = trainer
    runner.logger = SimpleNamespace(run_id=None)
    runner._twist_metrics = True
    runner._fix_evaluation_terrain = True
    runner._guided_gate = None
    if posthoc:
        setattr(runner, POSTHOC_ATTRIBUTE, True)
    return runner


def evaluate(runner, episodes=16, row=3, sampler="ode"):
    fake = FakeRoutedEnv(episodes)
    with patch("scaldp.runs.environments.build_routed_mixed_env", return_value=fake):
        report = runner._evaluate_single(
            episodes, play_env=False, sampler_override=sampler, routed_row=row
        )
    return report, fake


class TileAssignmentTests(unittest.TestCase):
    def test_round_robin_columns_and_refusals(self):
        rows, columns = row_tile_assignment(6, 20, 10, 8)
        self.assertEqual(set(rows), {6})
        self.assertEqual(columns[:9], [0, 1, 2, 3, 4, 5, 6, 7, 0])
        with self.assertRaises(ValueError):
            row_tile_assignment(10, 20, 10, 8)
        with self.assertRaises(ValueError):
            row_tile_assignment(0, 7, 10, 8)

    def test_stamps_follow_the_column_map(self):
        stamps = episode_stamps(COLUMN_MAP, [9, 9, 9], [0, 3, 7])
        self.assertEqual(
            stamps["family"],
            [COLUMN_MAP[0].family, COLUMN_MAP[3].family, COLUMN_MAP[7].family],
        )
        self.assertEqual(stamps["sub_terrain"][2], COLUMN_MAP[7].sub_terrain)
        with self.assertRaises(ValueError):
            episode_stamps(COLUMN_MAP, [0], [NUM_COLS])


class RunnerStampTests(unittest.TestCase):
    def test_every_episode_carries_row_column_family_and_start_tile(self):
        report, fake = evaluate(make_runner(student_trainer()), episodes=16, row=3)
        detail = report["episodes_detail"]
        self.assertEqual(detail["terrain_row"], [3] * 16)
        self.assertEqual(
            detail["terrain_column"], [index % NUM_COLS for index in range(16)]
        )
        self.assertEqual(
            detail["family"],
            [COLUMN_MAP[index % NUM_COLS].family for index in range(16)],
        )
        self.assertTrue(fake.closed)
        self.assertEqual(report["evaluation_config"], ROUTED_STRATIFIED_PROFILE)
        self.assertEqual(
            report["condition_identity"]["difficulty_range"], [0.30000000000000004, 0.4]
        )
        self.assertEqual(report["condition_identity"]["control_frequency_hz"], 50.0)
        self.assertEqual(sorted(report["by_family"]), sorted(FAMILIES))
        self.assertEqual(report["by_family"]["stairs"]["fall_rate"], 1.0)
        self.assertEqual(report["by_family"]["waves"]["fall_rate"], 0.0)
        self.assertEqual(report["by_family"]["stairs"]["episodes"], 4)

    def test_family_summary_over_all_episodes_is_the_row_aggregate(self):
        report, _ = evaluate(make_runner(student_trainer()))
        pooled = summarize_episodes(
            report["episodes_detail"], range(report["episodes"])
        )
        for field in (
            "return_mean",
            "return_std",
            "episode_length_mean",
            "fall_rate",
            "terminated_fraction",
            "path_length_mean",
            "command_progress_mean",
            "command_progress_efficiency_mean",
            "path_efficiency_mean",
            "travel_episodes",
            "velocity_tracking_error_mean",
        ):
            self.assertEqual(pooled[field], report[field], msg=field)

    def test_a_reset_that_misses_the_pinned_tile_fails(self):
        class Drifting(FakeRoutedEnv):
            def reset(self):
                out = super().reset()
                self.env.scene.terrain.terrain_types[0] = 1
                return out

        runner = make_runner(student_trainer())
        with patch(
            "scaldp.runs.environments.build_routed_mixed_env", return_value=Drifting(16)
        ):
            with self.assertRaisesRegex(RuntimeError, "pinned tile"):
                runner._evaluate_single(16, play_env=False, routed_row=0)


class PostHocOnlyTests(unittest.TestCase):
    def test_a_training_runner_cannot_open_the_routed_row(self):
        runner = make_runner(student_trainer(), posthoc=False)
        with patch("scaldp.runs.environments.build_routed_mixed_env") as build:
            with self.assertRaisesRegex(ValueError, "post-hoc"):
                runner._evaluate_single(16, play_env=False, routed_row=0)
        build.assert_not_called()

    def test_a_named_condition_still_refuses_a_routed_run(self):
        runner = make_runner(student_trainer())
        with (
            patch("scaldp.runs.environments.build_routed_mixed_env"),
            patch("scaldp.envs.mjlab.build_mjlab_env"),
        ):
            with self.assertRaises(ValueError):
                runner._evaluate_single(
                    16, play_env=True, condition="stratified_v2", terrain_row=0
                )
            with self.assertRaises(ValueError):
                runner._evaluate_single(
                    16,
                    play_env=True,
                    condition="stratified_v2",
                    terrain_row=0,
                    routed_row=0,
                )

    def test_an_unrouted_run_cannot_use_a_routed_row(self):
        trainer = student_trainer()
        trainer.guided_settings = None
        runner = make_runner(trainer)
        with (
            patch("scaldp.runs.environments.build_routed_mixed_env") as build,
            patch("scaldp.envs.mjlab.build_mjlab_env"),
        ):
            with self.assertRaisesRegex(ValueError, "routed guided_distillation"):
                runner._evaluate_single(16, play_env=False, routed_row=0)
        build.assert_not_called()

    def test_the_routed_config_gate_is_unchanged(self):
        from tests.trudi.test_trudi_candidate_a_routing import g1_config
        from scaldp.config import validate_config

        config = copy.deepcopy(g1_config())
        config["evaluation"]["conditions"] = ["stratified_v2"]
        with self.assertRaisesRegex(ValueError, "set evaluation.conditions to"):
            validate_config(config)

    def test_the_ordinary_routed_evaluation_carries_no_stamp(self):
        runner = make_runner(student_trainer(), posthoc=False)
        fake = FakeRoutedEnv(16)
        with patch(
            "scaldp.runs.environments.build_routed_mixed_env", return_value=fake
        ):
            report = runner._evaluate_single(16, play_env=False)
        self.assertNotIn("by_family", report)
        self.assertNotIn("family", report["episodes_detail"])
        self.assertNotIn("path_length", report["episodes_detail"])
        self.assertNotIn("condition_metadata", report)


class ProtocolIdentityTests(unittest.TestCase):
    def test_experts_and_student_share_the_fingerprint_apart_from_the_policy(self):
        student, _ = evaluate(make_runner(student_trainer()))
        actor = OracleRouterActor(FakeRouter(), mode="unclipped")
        experts, _ = evaluate(
            make_runner(OracleRouterTrainer(actor, routed_settings()))
        )
        self.assertEqual(
            student["condition_fingerprint"], experts["condition_fingerprint"]
        )
        self.assertEqual(student["condition_identity"], experts["condition_identity"])
        self.assertEqual(student["condition_metadata"], experts["condition_metadata"])
        self.assertNotEqual(
            student["return_mean"], experts["return_mean"]
        )  # the policy differs
        sde, _ = evaluate(make_runner(student_trainer()), sampler="sde")
        self.assertNotEqual(
            student["condition_fingerprint"], sde["condition_fingerprint"]
        )
        self.assertEqual(sde["condition_identity"]["sampler"], "sde")


class OracleRouterActorTests(unittest.TestCase):
    def test_routes_by_label_and_clamps_to_the_box(self):
        env = FakeRoutedEnv(8)
        env.env.scene.terrain.terrain_types[:] = torch.arange(8)
        actor = OracleRouterActor(
            FakeRouter(),
            mode="box",
            lower=torch.tensor([-0.5, 0.0]),
            upper=torch.tensor([1.5, 2.5]),
        )
        with self.assertRaises(RuntimeError):
            actor.sample(torch.zeros(8, 3))
        actor.bind_evaluation_env(env)
        action = actor.sample(torch.zeros(8, 3))
        labels = env._labels().float()
        self.assertTrue(torch.equal(action[:, 0], labels.clamp(-0.5, 1.5)))
        self.assertTrue(torch.equal(action[:, 1], labels.clamp(0.0, 2.5)))
        stats = actor.stats()
        self.assertEqual(
            stats["routed_env_step_fraction"], {family: 0.25 for family in FAMILIES}
        )
        self.assertGreater(stats["box_clipped_coordinate_fraction"], 0.0)

    def test_unclipped_mode_and_bad_modes(self):
        env = FakeRoutedEnv(8)
        env.env.scene.terrain.terrain_types[:] = torch.arange(8)
        actor = OracleRouterActor(FakeRouter(), mode="unclipped")
        actor.bind_evaluation_env(env)
        self.assertEqual(float(actor.sample(torch.zeros(8, 3)).max()), 3.0)
        with self.assertRaises(ValueError):
            OracleRouterActor(FakeRouter(), mode="clip1")
        with self.assertRaises(ValueError):
            OracleRouterActor(FakeRouter(), mode="box")


class ClipAndRecordTests(unittest.TestCase):
    def test_clip_config_keeps_the_joint_reset_and_pins_the_command(self):
        twist = SimpleNamespace(
            ranges=SimpleNamespace(
                lin_vel_x=(-1, 1), lin_vel_y=(0, 0), ang_vel_z=(-1, 1), heading=(-3, 3)
            ),
            heading_command=True,
            rel_standing_envs=0.1,
            rel_heading_envs=0.5,
            resampling_time_range=(3, 8),
            init_velocity_prob=0.2,
        )
        events = {name: object() for name in CLIP_REMOVED_EVENTS}
        events["reset_robot_joints"] = object()
        events["reset_base"] = SimpleNamespace(
            params={
                "pose_range": {"x": (-1, 1), "y": (-1, 1), "yaw": (-3, 3), "z": (0, 0)}
            }
        )
        config = SimpleNamespace(
            commands={"twist": twist},
            events=events,
            viewer=SimpleNamespace(width=1, height=1),
        )
        configure_clip_env(960, 540)(config)
        self.assertEqual(set(config.events), {"reset_robot_joints", "reset_base"})
        self.assertEqual(
            config.events["reset_base"].params["pose_range"]["yaw"], (0.0, 0.0)
        )
        self.assertEqual(twist.ranges.lin_vel_x, (0.5, 0.5))
        self.assertEqual(twist.ranges.ang_vel_z, (0.0, 0.0))
        self.assertFalse(twist.heading_command)
        self.assertEqual((config.viewer.width, config.viewer.height), (960, 540))

    def test_clip_names_and_columns(self):
        self.assertEqual(clip_filename("slopes", 3, "kd"), "slopes-row3-kd.mp4")
        for family in FAMILIES:
            self.assertEqual(COLUMN_MAP[clip_column(COLUMN_MAP, family)].family, family)

    def test_non_finite_values_become_null(self):
        self.assertEqual(
            json_safe({"a": [float("nan"), 1.0], "b": float("inf")}),
            {"a": [None, 1.0], "b": None},
        )


class SinglePpoArmTests(unittest.TestCase):
    """The single-PPO arm (hub brief CQ, 2026-10-03): one checkpoint, no routing."""

    def test_actor_acts_deterministically_and_counts_nonfinite_steps(self):
        class Teacher:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, observation):
                self.calls += 1
                action = torch.full((observation.shape[0], 2), 0.5)
                if self.calls == 2:
                    action[0, 0] = float("nan")
                return action

        actor = SinglePpoActor(Teacher())
        actor.sample(torch.zeros(4, 3), sampler="ode", generator=None)
        second = actor.sample(torch.zeros(4, 3), sampler="sde", generator=None)
        self.assertTrue(torch.isfinite(second).all())  # the NaN step was sanitized
        stats = actor.stats()
        self.assertEqual(stats["policy_steps"], 2)
        self.assertEqual(stats["nonfinite_steps"], 1)
        self.assertEqual(stats["max_abs_action"], 0.5)
        actor.reset_stats()
        self.assertEqual(actor.stats()["policy_steps"], 0)

    def test_one_policy_runs_the_same_routed_row_path_as_student_and_experts(self):
        class PpoLikeActor:
            def sample(self, observation, sampler=None, generator=None):
                return torch.full((observation.shape[0], 2), 0.25)

            def reset_stats(self) -> None:
                pass

            def stats(self):
                return {"policy_steps": 0}

        trainer = SinglePpoTrainer(PpoLikeActor(), routed_settings())
        report, _ = evaluate(make_runner(trainer), episodes=16, row=3)
        detail = report["episodes_detail"]
        self.assertEqual(report["evaluation_config"], ROUTED_STRATIFIED_PROFILE)
        self.assertEqual(detail["terrain_row"], [3] * 16)
        self.assertEqual(
            detail["family"],
            [COLUMN_MAP[index % NUM_COLS].family for index in range(16)],
        )
        self.assertEqual(sorted(report["by_family"]), sorted(FAMILIES))
        self.assertIn("return_mean", report["by_family"]["rough"])


if __name__ == "__main__":
    unittest.main()
