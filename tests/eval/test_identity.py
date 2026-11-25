import copy
import unittest
from pathlib import Path

from scaldp.eval.interfaces import (
    Condition,
    EvalCell,
    FileRef,
    PolicyDescription,
    PolicyRef,
    ResolvedTrial,
    RuntimeOptions,
    RuntimePins,
    TrialBatch,
)
from scaldp.eval.identity import RULES, build_trial_identity, compare_trials


def resolved(
    *,
    reward="r1",
    terrain="t1",
    observation_profile="scan",
    sensor="scan-sensor",
    robot="go2",
    action="a1",
    command="cmd",
    sampler="deterministic_mean",
):
    policy_ref = PolicyRef(
        "p",
        "ppo_rsl_rl",
        observation_profile,
        FileRef(Path("model.pt"), "a" * 64),
        sampler,
        {"training_task_id": "stairs"},
    )
    condition = Condition(
        "stairs",
        robot,
        "native",
        {observation_profile: {"task_id": "stairs"}},
        "native_stratified_v2",
        (0,),
        2,
        2,
        50,
        100,
        reward,
        {"terrain": 0, "command": 0, "sensor": 0, "actor": 0},
        (1.0,),
        ("task_return_v1",),
    )
    cell = EvalCell("cell", "spec", "suite", policy_ref, condition, 0, 2, 1.0)
    desc = PolicyDescription(
        "p",
        robot,
        "stairs",
        observation_profile,
        {"profile": observation_profile},
        {"map": action},
        50,
        (),
        {},
        {},
        sampler,
        {},
    )
    return ResolvedTrial(
        cell,
        desc,
        RuntimePins("b" * 40, "c" * 40, "sha256:" + "d" * 64),
        {
            "robot": robot,
            "scene": {
                "terrain": terrain,
                "entities": {
                    "robot": {
                        "asset": robot,
                        "init_state": {"z": 1.0},
                        "controller": "c1",
                    }
                },
            },
            "events": {"spawn": "s1", "reset_base": {"pose_range": {"x": [-0.2, 0.2]}}},
            "rewards": reward,
            "commands": {"twist": command} if command is not None else None,
            "terminations": {"fell_over": "predicate-v1"},
            "episode_length_s": 2.0,
            "control_hz": 50,
            "sim": "s1",
            "decimation": 2,
        },
        {
            "profile": observation_profile,
            "schema_version": 1,
            "groups": {
                "actor": [4],
                **({"camera": [1, 4, 4]} if observation_profile == "depth" else {}),
            },
            "manager": {"actor": {"group": observation_profile}, "critic": {"v": 1}},
            "sensors": {"name": sensor},
        },
        {"execution": action},
        ("task_reward", "end_flags", "pre_reset_snapshot", "twist", "fall", "travel"),
        {"target_task_id": "stairs"},
        RuntimeOptions("cpu"),
        (TrialBatch(0, 0, 2, 0, 0),),
        lambda n, seed: None,
    )


class IdentityTests(unittest.TestCase):
    def test_additive_identity_keeps_full_facts_and_digest(self):
        ident = build_trial_identity(resolved())
        self.assertEqual(ident["schema"], "eval-trial-identity/v1")
        self.assertEqual(ident["world"]["rewards"], "r1")
        self.assertEqual(len(ident["identity_sha256"]), 64)
        self.assertEqual(ident["seeds"]["batches"][0]["actor_seed"], 0)

    def test_scan_depth_is_eligible_when_only_declared_observation_and_policy_differ(
        self,
    ):
        a, b = (
            build_trial_identity(resolved()),
            build_trial_identity(
                resolved(observation_profile="depth", sensor="depth-sensor")
            ),
        )
        verdict = compare_trials("scan_depth_native_v1", [a, b], ["task_return_v1"])
        self.assertTrue(verdict["metrics"]["task_return_v1"]["eligible"])
        self.assertNotEqual(a["observation"], b["observation"])

    def test_world_scoring_drift_blocks_even_scan_depth(self):
        verdict = compare_trials(
            "scan_depth_native_v1",
            [resolved(), resolved(reward="r2")],
            ["task_return_v1"],
        )
        item = verdict["metrics"]["task_return_v1"]
        self.assertFalse(item["eligible"])
        self.assertTrue(
            any("reward" in reason["field"] for reason in item["mismatches"])
        )

    def test_unknown_reward_refuses_return_but_does_not_hide_tracking_eligibility(self):
        a = build_trial_identity(resolved())
        b = build_trial_identity(resolved())
        del a["world"]["rewards"]
        del b["world"]["rewards"]
        verdict = compare_trials(
            "scan_depth_native_v1", [a, b], ["task_return_v1", "tracking_xy_v1"]
        )
        self.assertFalse(verdict["metrics"]["task_return_v1"]["eligible"])
        self.assertTrue(verdict["metrics"]["tracking_xy_v1"]["eligible"])

    def test_critic_facts_are_retained_but_not_used_for_actor_metric_eligibility(self):
        a = build_trial_identity(resolved())
        depth = resolved(observation_profile="depth", sensor="depth-sensor")
        b = build_trial_identity(depth)
        b["observation"]["manager"]["critic"]["v"] = 2
        b["observation"]["manager"]["camera"] = {"profile": "depth-camera"}
        b["observation"]["groups"]["teacher"] = ["privileged_height", "terrain_label"]
        self.assertNotEqual(
            a["observation"]["manager"]["critic"], b["observation"]["manager"]["critic"]
        )
        self.assertIn("teacher", b["observation"]["groups"])
        item = compare_trials("scan_depth_native_v1", [a, b], ["tracking_xy_v1"])[
            "metrics"
        ]["tracking_xy_v1"]
        self.assertTrue(item["eligible"], item)

    def test_same_profile_sensor_drift_is_not_a_perception_intervention(self):
        item = compare_trials(
            "scan_depth_native_v1",
            [resolved(sensor="scan-a"), resolved(sensor="scan-b")],
            ["tracking_xy_v1"],
        )["metrics"]["tracking_xy_v1"]
        self.assertFalse(item["eligible"])
        self.assertTrue(any("sensors" in x["field"] for x in item["mismatches"]))

    def test_unknown_required_fields_and_cross_robot_return_refused(self):
        a, b = (
            build_trial_identity(resolved()),
            build_trial_identity(resolved(robot="ant")),
        )
        b["world"].pop("commands")
        verdict = compare_trials(
            "inter_robot_command_v1", [a, b], ["task_return_v1", "tracking_xy_v1"]
        )
        self.assertFalse(verdict["metrics"]["task_return_v1"]["eligible"])
        self.assertTrue(
            any(
                x["reason"] == "cross_robot_native_return_not_rankable"
                for x in verdict["metrics"]["task_return_v1"]["mismatches"]
            )
        )
        self.assertFalse(verdict["metrics"]["tracking_xy_v1"]["eligible"])
        self.assertTrue(RULES["scan_depth_native_v1"]["allowed_differences"])

    def test_terrain_drift_only_allowed_by_named_environment_response(self):
        a, b = resolved(), resolved(terrain="t2")
        denied = compare_trials("scan_depth_native_v1", [a, b], ["task_return_v1"])
        allowed = compare_trials("environment_response_v1", [a, b], ["task_return_v1"])
        self.assertFalse(denied["metrics"]["task_return_v1"]["eligible"])
        self.assertTrue(allowed["metrics"]["task_return_v1"]["eligible"])

    def test_same_condition_allows_declared_sampler_change(self):
        item = compare_trials(
            "same_condition_policy_v1",
            [resolved(), resolved(sampler="ode")],
            ["task_return_v1"],
        )["metrics"]["task_return_v1"]
        self.assertTrue(item["eligible"], item)

    def test_scan_depth_physical_metrics_refuse_terrain_spawn_command_and_action_drift(
        self,
    ):
        baseline = build_trial_identity(resolved())
        variants = []
        for kwargs in ({"terrain": "t2"}, {"command": "cmd2"}):
            variants.append(build_trial_identity(resolved(**kwargs)))
        spawn = build_trial_identity(resolved())
        spawn["world"]["events"]["spawn"] = "other"
        variants.append(spawn)
        action = build_trial_identity(resolved())
        action["action"]["execution"] = "other"
        variants.append(action)
        for changed in variants:
            for metric in ("tracking_xy_v1", "survival_v1"):
                item = compare_trials(
                    "scan_depth_native_v1", [baseline, changed], [metric]
                )["metrics"][metric]
                self.assertFalse(item["eligible"], (metric, item))

    def test_null_commands_on_both_sides_are_unknown(self):
        item = compare_trials(
            "scan_depth_native_v1",
            [resolved(command=None), resolved(command=None)],
            ["tracking_xy_v1"],
        )["metrics"]["tracking_xy_v1"]
        self.assertFalse(item["eligible"])
        self.assertTrue(any(x["field"] == "world.commands" for x in item["unknowns"]))

    def test_required_schema_facts_removed_from_both_sides_are_unknown(self):
        removals = (
            ("protocol.inclusion", "tracking_xy_v1"),
            ("protocol.aggregation", "tracking_xy_v1"),
            ("protocol.horizon_steps", "survival_v1"),
            ("protocol.control_hz", "survival_v1"),
            ("protocol.row_weight", "tracking_xy_v1"),
            ("protocol.exposure", "survival_v1"),
            ("runtime.parent_commit", "tracking_xy_v1"),
            ("runtime.env_commit", "tracking_xy_v1"),
            ("runtime.image_digest", "tracking_xy_v1"),
            ("runtime.device", "tracking_xy_v1"),
            ("world.scene.terrain", "tracking_xy_v1"),
            ("world.events.reset_base", "survival_v1"),
        )
        for path, metric in removals:
            left, right = (
                build_trial_identity(resolved()),
                build_trial_identity(resolved()),
            )
            parts = path.split(".")
            for identity in (left, right):
                owner = identity
                for key in parts[:-1]:
                    owner = owner[key]
                del owner[parts[-1]]
            item = compare_trials("same_condition_policy_v1", [left, right], [metric])[
                "metrics"
            ][metric]
            self.assertFalse(item["eligible"], (path, item))
            self.assertTrue(item["unknowns"], (path, item))

    def test_nullable_native_leaf_is_known_when_present(self):
        a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
        a["world"]["nullable_native_option"] = None
        b["world"]["nullable_native_option"] = None
        item = compare_trials("same_condition_policy_v1", [a, b], ["task_return_v1"])[
            "metrics"
        ]["task_return_v1"]
        self.assertTrue(item["eligible"], item)

    def test_required_physics_and_action_blocks_must_be_usable(self):
        for section, value in (("sim", None), ("sim", {})):
            a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
            a["world"][section] = value
            b["world"][section] = value
            item = compare_trials("same_condition_policy_v1", [a, b], ["survival_v1"])[
                "metrics"
            ]["survival_v1"]
            self.assertFalse(item["eligible"], (section, value, item))
            self.assertTrue(any(x["field"] == "world.sim" for x in item["unknowns"]))
        a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
        a["action"] = {}
        b["action"] = {}
        item = compare_trials("same_condition_policy_v1", [a, b], ["tracking_xy_v1"])[
            "metrics"
        ]["tracking_xy_v1"]
        self.assertFalse(item["eligible"])
        self.assertTrue(any(x["field"] == "action" for x in item["unknowns"]))

    def test_inter_robot_allows_only_typed_reset_pose_difference(self):
        from scaldp.eval.interfaces import (
            FileRef,
            PolicyDescription,
            PolicyRef,
            RuntimeOptions,
            RuntimePins,
        )
        from scaldp.eval.resolve import EXPECTED_PIN, resolve_cell
        from scaldp.eval.spec import load_suite
        from scaldp.eval.protocols.native import (
            actor_observation_signature,
            build_native_config,
            describe_config,
        )

        suite = load_suite("eval/configs/suites/go2-native-stairs-v1.yaml")
        condition = suite.conditions["stairs"]
        pins = RuntimePins("b" * 40, EXPECTED_PIN, "sha256:" + "d" * 64)
        identities = []
        for profile in ("scan", "depth"):
            policy_ref = PolicyRef(
                profile,
                "ppo_rsl_rl" if profile == "scan" else "go2_depth_ppo",
                profile,
                FileRef(Path("synthetic-checkpoint.pt"), "a" * 64),
                "deterministic_mean",
                {
                    "training_task_id": condition.observation_profiles[profile][
                        "task_id"
                    ]
                },
            )
            cell = EvalCell(profile, "spec", suite.id, policy_ref, condition, 0, 2, 1.0)
            world, observation, action = describe_config(
                build_native_config(cell), cell
            )
            description = PolicyDescription(
                profile,
                condition.robot,
                policy_ref.provenance["training_task_id"],
                profile,
                actor_observation_signature(observation),
                action,
                condition.control_hz,
                (),
                {"family": policy_ref.loader},
                {},
                "deterministic_mean",
                {},
            )
            identities.append(
                build_trial_identity(
                    resolve_cell(
                        cell, description, pins, runtime_options=RuntimeOptions("cpu")
                    )
                )
            )
        left, right = identities
        reset = right["world"]["events"]["reset_base"]["fields"]
        self.assertIn("pose_range", reset["params"])
        reset["params"]["pose_range"]["x"] = [-0.3, 0.3]
        verdict = compare_trials(
            "inter_robot_command_v1", [left, right], ["tracking_xy_v1"]
        )
        self.assertTrue(verdict["metrics"]["tracking_xy_v1"]["eligible"], verdict)

        for path in ("velocity_range",):
            drift = copy.deepcopy(right)
            drift["world"]["events"]["reset_base"]["fields"]["params"][path]["x"] = [
                -1.0,
                1.0,
            ]
            refused = compare_trials(
                "inter_robot_command_v1", [left, drift], ["tracking_xy_v1"]
            )["metrics"]["tracking_xy_v1"]
            self.assertFalse(refused["eligible"], refused)
        event_drift = copy.deepcopy(right)
        event_drift["world"]["events"]["reset_base"]["fields"]["mode"] = "interval"
        refused = compare_trials(
            "inter_robot_command_v1", [left, event_drift], ["tracking_xy_v1"]
        )["metrics"]["tracking_xy_v1"]
        self.assertFalse(refused["eligible"], refused)

    def test_batch_partition_and_environment_seeds_are_required_and_matched(self):
        a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
        b["seeds"]["batches"][0]["num_envs"] = 1
        item = compare_trials("same_condition_policy_v1", [a, b], ["task_return_v1"])[
            "metrics"
        ]["task_return_v1"]
        self.assertFalse(item["eligible"])
        self.assertTrue(any(x["field"] == "seeds.batches" for x in item["mismatches"]))
        a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
        del a["seeds"]["batches"][0]["env_seed"]
        del b["seeds"]["batches"][0]["env_seed"]
        item = compare_trials("same_condition_policy_v1", [a, b], ["task_return_v1"])[
            "metrics"
        ]["task_return_v1"]
        self.assertFalse(item["eligible"])
        self.assertTrue(any("env_seed" in x["field"] for x in item["unknowns"]))
        for field in ("batch_index", "start_trial_id", "num_envs", "env_seed"):
            a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
            del a["seeds"]["batches"][0][field]
            del b["seeds"]["batches"][0][field]
            item = compare_trials(
                "same_condition_policy_v1", [a, b], ["task_return_v1"]
            )["metrics"]["task_return_v1"]
            self.assertFalse(item["eligible"], (field, item))
        a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
        b["seeds"]["batches"][0]["env_seed"] = 1
        item = compare_trials("same_condition_policy_v1", [a, b], ["task_return_v1"])[
            "metrics"
        ]["task_return_v1"]
        self.assertFalse(item["eligible"])
        self.assertTrue(any(x["field"] == "seeds.batches" for x in item["mismatches"]))

    def test_same_condition_allows_actual_actor_seed_change(self):
        a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
        b["seeds"]["declared"]["actor"] = 51
        b["seeds"]["batches"][0]["actor_seed"] = 51
        item = compare_trials("same_condition_policy_v1", [a, b], ["task_return_v1"])[
            "metrics"
        ]["task_return_v1"]
        self.assertTrue(item["eligible"], item)

    def test_missing_metric_capability_refuses_only_that_metric(self):
        a, b = build_trial_identity(resolved()), build_trial_identity(resolved())
        a["metric_capabilities"].remove("fall")
        item = compare_trials(
            "same_condition_policy_v1", [a, b], ["fall_v1", "tracking_xy_v1"]
        )["metrics"]
        self.assertFalse(item["fall_v1"]["eligible"])
        self.assertTrue(item["tracking_xy_v1"]["eligible"])

    def test_actual_ef1_scan_depth_trials_keep_full_facts_and_compare(self):
        from scaldp.eval.interfaces import (
            FileRef,
            PolicyDescription,
            PolicyRef,
            RuntimeOptions,
            RuntimePins,
        )
        from scaldp.eval.resolve import EXPECTED_PIN, resolve_cell
        from scaldp.eval.spec import load_suite
        from scaldp.eval.protocols.native import (
            actor_observation_signature,
            build_native_config,
            describe_config,
        )

        suite = load_suite("eval/configs/suites/go2-native-stairs-v1.yaml")
        condition = suite.conditions["stairs"]
        pins = RuntimePins("b" * 40, EXPECTED_PIN, "sha256:" + "d" * 64)
        trials = []
        for profile in ("scan", "depth"):
            policy_ref = PolicyRef(
                profile,
                "ppo_rsl_rl" if profile == "scan" else "go2_depth_ppo",
                profile,
                FileRef(Path("synthetic-checkpoint.pt"), "a" * 64),
                "deterministic_mean",
                {
                    "training_task_id": condition.observation_profiles[profile][
                        "task_id"
                    ],
                    "source": FileRef(Path("source.json"), "e" * 64),
                },
            )
            cell = EvalCell(profile, "spec", suite.id, policy_ref, condition, 0, 2, 1.0)
            config = build_native_config(cell)
            world, observation, action = describe_config(config, cell)
            desc = PolicyDescription(
                profile,
                condition.robot,
                policy_ref.provenance["training_task_id"],
                profile,
                actor_observation_signature(observation),
                action,
                condition.control_hz,
                (),
                {"family": policy_ref.loader},
                {"normalizer": "fixture"},
                "deterministic_mean",
                policy_ref.provenance,
            )
            trials.append(
                resolve_cell(cell, desc, pins, runtime_options=RuntimeOptions("cpu"))
            )
        left, right = map(build_trial_identity, trials)
        self.assertIn("critic", left["observation"]["manager"])
        self.assertIn("scene", left["world"])
        actual_verdict = compare_trials(
            "scan_depth_native_v1", [left, right], ["task_return_v1", "tracking_xy_v1"]
        )
        self.assertTrue(
            actual_verdict["metrics"]["task_return_v1"]["eligible"],
            actual_verdict["metrics"]["task_return_v1"],
        )
        changed = copy.deepcopy(right)
        del changed["world"]["rewards"]
        verdict = compare_trials(
            "scan_depth_native_v1",
            [left, changed],
            ["task_return_v1", "tracking_xy_v1"],
        )
        self.assertFalse(verdict["metrics"]["task_return_v1"]["eligible"])
        self.assertTrue(verdict["metrics"]["tracking_xy_v1"]["eligible"])

    def test_actual_ef1_ant_plain_known_absent_commands(self):
        from scaldp.eval.interfaces import (
            FileRef,
            PolicyDescription,
            PolicyRef,
            RuntimeOptions,
            RuntimePins,
        )
        from scaldp.eval.resolve import EXPECTED_PIN, resolve_cell
        from scaldp.eval.spec import load_suite
        from scaldp.eval.protocols.native import (
            actor_observation_signature,
            build_native_config,
            describe_config,
        )

        suite = load_suite("eval/configs/suites/ant-flat-v1.yaml")
        condition = suite.conditions["flat"]
        policy_ref = PolicyRef(
            "ant",
            "ppo_rsl_rl",
            "state",
            FileRef(Path("synthetic-ant.pt"), "a" * 64),
            "deterministic_mean",
            {"training_task_id": "Ant-Flat"},
        )
        cell = EvalCell(
            "ant-flat",
            "spec",
            suite.id,
            policy_ref,
            condition,
            None,
            condition.episodes,
            1.0,
        )
        config = build_native_config(cell)
        world, observation, action = describe_config(config, cell)
        description = PolicyDescription(
            "ant",
            "ant",
            "Ant-Flat",
            "state",
            actor_observation_signature(observation),
            action,
            condition.control_hz,
            (),
            {"family": "ppo"},
            {},
            "deterministic_mean",
            {},
        )
        pins = RuntimePins("b" * 40, EXPECTED_PIN, "sha256:" + "d" * 64)
        trial = resolve_cell(
            cell, description, pins, runtime_options=RuntimeOptions("cpu")
        )
        self.assertEqual(trial.world["commands"], {})
        self.assertIsNone(
            trial.world["events"]["reset_base"]["fields"]["interval_range_s"]
        )
        self.assertNotIn("twist", trial.capabilities)
        identity = build_trial_identity(trial)
        metrics = compare_trials(
            "same_condition_policy_v1",
            [identity, identity],
            ["task_return_v1", "survival_v1", "tracking_xy_v1"],
        )["metrics"]
        self.assertTrue(
            metrics["task_return_v1"]["eligible"], metrics["task_return_v1"]
        )
        self.assertTrue(metrics["survival_v1"]["eligible"], metrics["survival_v1"])
        self.assertFalse(metrics["tracking_xy_v1"]["eligible"])
        omitted = copy.deepcopy(identity)
        omitted["world"].pop("commands")
        refusal = compare_trials(
            "same_condition_policy_v1",
            [omitted, omitted],
            ["task_return_v1", "survival_v1"],
        )["metrics"]
        self.assertFalse(refusal["task_return_v1"]["eligible"])
        self.assertFalse(refusal["survival_v1"]["eligible"])


if __name__ == "__main__":
    unittest.main()
