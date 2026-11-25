import unittest
from dataclasses import replace
from itertools import combinations
import yaml
from tests.logging.contract import (
    Context,
    UniqueLoader,
    assert_keys,
    environment_keys,
    event_rows,
    expand,
    keys,
    lineage,
    load,
    validate_manifest,
)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.context = Context(
            families=("stairs", "waves"),
            joints=("hip", "knee"),
            timesteps=(1, 2),
            actor_parameters=("score.0.weight",),
            conditions=("play", "bridge"),
            terrain_rows=(0, 1),
            env_keys=("Episode_Reward/progress",),
            termination_causes=("time_out",),
            valid_families=("stairs", "waves"),
            active_families=("stairs", "waves"),
            visited_families=("stairs", "waves"),
            episode_history=True,
            rollout_completions=True,
        )

    def test_strict_layer_subsets_and_ppo_upstream_additions(self):
        l0 = keys("l0-common", context=self.context)[0]
        l1 = keys("l1-trudi-base", context=self.context)[0]
        self.assertLess(l0, l1)
        for name in ("l2-trudi-student", "l2-candidate-a"):
            self.assertLess(l1, keys(name, context=self.context)[0])
        self.assertEqual(
            keys("ppo", context=self.context)[0] - l0,
            {
                "Loss/value",
                "Loss/surrogate",
                "Loss/entropy",
                "Loss/learning_rate",
                "Policy/mean_std",
            },
        )

    def test_all_rows_and_diagnostics_expand_without_wildcards(self):
        for name in (
            "l0-common",
            "ppo",
            "l1-trudi-base",
            "l2-trudi-student",
            "l2-candidate-a",
        ):
            layers = lineage(name)
            rows = {row for data in layers for row in data.get("rows", {})}
            diagnostics = {
                mode for data in layers for mode in data.get("diagnostics", {})
            }
            for row in rows:
                required, optional = keys(
                    name, row, context=self.context, diagnostics=diagnostics
                )
                self.assertFalse(required & optional)
                self.assertFalse(
                    any("{" in key or "*" in key for key in required | optional)
                )

    def test_drift_is_not_hidden_by_configured_expansions(self):
        required, _ = keys("l2-candidate-a", context=self.context)
        for drift in (
            "trudi/teacher/guided_kd/new_key",
            "trudi/teacher/guided_kd/teacher_projection_rate/new_joint",
            "system/gpu",
        ):
            with self.assertRaisesRegex(AssertionError, "unexpected"):
                assert_keys(required | {drift}, "l2-candidate-a", context=self.context)
        with self.assertRaises(ValueError):
            expand(["trudi/*"], self.context)
        with self.assertRaises(ValueError):
            keys("ppo", "clip")
        with self.assertRaises(ValueError):
            keys("l1-trudi-base", diagnostics=("guided",))

    def test_media_is_an_event_not_an_update_requirement(self):
        required, optional = keys(
            "l1-trudi-base", context=Context(allow_empty=("env_key",))
        )
        self.assertNotIn("video", required | optional)
        self.assertEqual(
            keys("l1-trudi-base", "video")[0], {"iteration", "transitions", "video"}
        )
        self.assertEqual(load("l0-common")["external_telemetry"], ["system/"])
        self.assertEqual(
            event_rows("l1-trudi-base", ("video_off", "clips_off", "eval_off")),
            {"update"},
        )
        self.assertEqual(
            event_rows(
                "l2-trudi-student", ("video_on", "clips_perturbed", "eval_multi")
            ),
            {
                "update",
                "video",
                "clip",
                "clip_status",
                "clip_perturbed",
                "eval_multi",
                "eval_zero_multi",
            },
        )

    def test_named_modes_and_mapping_are_finite_and_distinct(self):
        self.assertEqual(
            set(load("l0-common")["modes"]),
            {
                "eval_off",
                "eval_single",
                "eval_multi",
                "diagnostics_off",
                "diagnostics_on",
                "clips_off",
                "clips_on",
                "clips_perturbed",
                "video_off",
                "video_on",
            },
        )
        mapping = load("l2-candidate-a")["mapping"]
        self.assertEqual(
            mapping["guided_kd/route/valid_fraction"],
            "trudi/teacher/oracle/valid_fraction",
        )
        self.assertNotIn("projection_delta_mean", str(mapping))
        self.assertNotIn("guided_kd/route/invalid_rows", mapping)

    def test_environment_profiles_have_exact_names_not_prefix_wildcards(self):
        for profile in ("ant", "g1", "go2"):
            names = environment_keys(profile)
            self.assertEqual(len(names), len(set(names)))
            self.assertIn("Episode_Metrics/action_abs_mean", names)
            self.assertIn("Episode_Metrics/action_nominal_exceedance", names)
            self.assertIn("Episode_Metrics/action_saturation", names)
            self.assertNotIn(
                "Episode_Metrics/action_saturation",
                environment_keys(profile, support_bounded=False),
            )
            self.assertFalse(
                any("*" in key or key.startswith("diag/") for key in names)
            )

    def test_slopes_progress_keys_are_opt_in_and_never_required_by_default(self):
        slopes = {
            "Episode_Metrics/command_progress_rate",
            "Episode_Reward/command_progress_deficit",
        }
        for profile in ("ant", "g1", "go2"):
            with self.subTest(profile=profile):
                self.assertFalse(slopes & set(environment_keys(profile)))
        opted = environment_keys("go2", slopes_progress=True)
        self.assertEqual(set(opted) - set(environment_keys("go2")), slopes)
        self.assertEqual(len(opted), len(set(opted)))
        with self.assertRaises(ValueError):
            environment_keys("go2", slopes_progress=1)

    def test_episode_modes_require_active_values_and_forbid_inactive_values(self):
        cold = replace(self.context, episode_history=False, rollout_completions=False)
        history = replace(self.context, rollout_completions=False)
        for name in ("ppo", "l1-trudi-base", "l2-trudi-student", "l2-candidate-a"):
            with self.subTest(name=name):
                cold_keys, cold_optional = keys(name, context=cold)
                history_keys, _ = keys(name, context=history)
                complete_keys, _ = keys(name, context=self.context)
                self.assertEqual(
                    history_keys - cold_keys,
                    {"Train/mean_reward", "Train/mean_episode_length"},
                )
                self.assertNotIn("Train/mean_reward", cold_keys | cold_optional)
                for active in history_keys - cold_keys:
                    with self.assertRaises(AssertionError):
                        assert_keys(history_keys - {active}, name, context=history)
                with self.assertRaises(AssertionError):
                    assert_keys(cold_keys | {"Train/mean_reward"}, name, context=cold)
                expected = {
                    "Episode_Metrics/action_abs_mean",
                    "Episode_Metrics/action_nominal_exceedance",
                    "Episode_Metrics/action_saturation",
                }
                if name != "ppo":
                    expected |= {"trudi/episodes_finished", "trudi/terminated_fraction"}
                if name == "l2-trudi-student":
                    expected |= {
                        "trudi/teacher/task_episode_return_mean",
                        "trudi/teacher/shaped_return_mean",
                    }
                self.assertEqual(complete_keys - history_keys, expected)
        with self.assertRaises(ValueError):
            keys("ppo", context=replace(cold, rollout_completions=True))

    def test_family_domains_separate_counts_from_sampled_means(self):
        sparse = replace(
            self.context,
            valid_families=("stairs",),
            active_families=(),
            visited_families=("stairs",),
            allow_empty=("active_family",),
        )
        required, _ = keys("l2-candidate-a", context=sparse, diagnostics=("routed",))
        for family in self.context.families:
            self.assertIn(f"trudi/teacher/guided_kd/route/count/{family}", required)
            self.assertIn(f"trudi/teacher/oracle/share_{family}", required)
            self.assertIn(
                f"trudi/teacher/family/{family}/guided_kd/active_rows", required
            )
        self.assertIn(
            "trudi/teacher/family/stairs/guided_kd/teacher_projection_rate", required
        )
        self.assertNotIn(
            "trudi/teacher/family/waves/guided_kd/teacher_projection_rate", required
        )
        self.assertFalse(
            any(
                key.startswith("trudi/teacher/family/")
                and key.endswith("/ell_a_active_mean")
                for key in required
            )
        )
        student, _ = keys("l2-trudi-student", context=sparse)
        self.assertIn("trudi/teacher/family/stairs/distance_mean", student)
        self.assertNotIn("trudi/teacher/family/waves/distance_mean", student)
        self.assertIn("trudi/teacher/stairs/action_nominal_exceedance", student)
        self.assertNotIn("trudi/teacher/waves/action_abs_mean", student)
        self.assertFalse(
            any(
                key.startswith("trudi/teacher/") and key.endswith("/action_saturation")
                for key in student | required
            )
        )
        with self.assertRaises(ValueError):
            keys("l2-candidate-a", context=replace(sparse, active_families=("waves",)))

    def test_empty_domains_unknown_variables_and_overrides_fail_closed(self):
        for templates in (
            ("x/{family}",),
            ("x/{unknown}",),
            ("x/{family",),
            ("x/{family!r}",),
            ("x/{{unknown}}",),
            ({"not": "a string"},),
        ):
            with self.subTest(templates=templates), self.assertRaises(ValueError):
                expand(templates, Context())
        self.assertEqual(
            expand(["x/{family}"], Context(allow_empty=("family",))), set()
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            expand(["x/{family}", "x/{family}"], Context(allow_empty=("family",)))
        for context in (
            Context(overrides={"unknown": ("x",)}),
            Context(overrides={"actor_term": ("unchecked",)}),
            Context(families=("stairs", "stairs")),
            Context(allow_empty=("unknown",)),
        ):
            with self.subTest(context=context), self.assertRaises(ValueError):
                expand(["literal"], context)

    def test_duplicate_literals_expansions_yaml_entries_and_schema_are_rejected(self):
        for templates in (("x", "x"), ("x/{family}", "x/stairs")):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                expand(templates, self.context)
        for group in (
            {"required": ["x", "x"]},
            {"required": ["x"], "optional": ["x"]},
            {"required": "x"},
            {"required": ["x/{unknown}"]},
            {"typo": []},
            {"when": {"unknown": {"required": ["x"]}}},
            {
                "when": {
                    "episode_history": {
                        "when": {"rollout_completions": {"required": ["x"]}}
                    }
                }
            },
        ):
            with self.subTest(group=group), self.assertRaises(ValueError):
                validate_manifest(
                    {"version": 2, "extends": [], "rows": {"update": group}}
                )
        with self.assertRaisesRegex(ValueError, "duplicate YAML"):
            yaml.load("version: 2\nversion: 2\n", Loader=UniqueLoader)
        with self.assertRaisesRegex(ValueError, "duplicate expanded"):
            from unittest.mock import patch

            manifest = {
                "version": 2,
                "extends": [],
                "axes": ["x"],
                "rows": {"update": {"required": ["x"]}},
            }
            with patch("tests.logging.contract.load", return_value=manifest):
                keys("example", context=self.context)

    def test_all_conflicting_mode_pairs_are_rejected(self):
        for group in (
            ("video_on", "video_off"),
            ("eval_off", "eval_single", "eval_multi"),
            ("clips_off", "clips_on", "clips_perturbed"),
            ("diagnostics_on", "diagnostics_off"),
        ):
            for pair in combinations(group, 2):
                with (
                    self.subTest(pair=pair),
                    self.assertRaisesRegex(ValueError, "conflicting"),
                ):
                    event_rows("l1-trudi-base", pair)

    def test_diagnostic_head_names_preserve_raw_producer_suffix(self):
        names, _ = keys(
            "l1-trudi-base", context=self.context, diagnostics=("value_heads",)
        )
        self.assertIn("trudi/diag/diag_value_task_mse", names)
        self.assertNotIn("trudi/diag/value_task_mse", names)

    def test_bounded_and_unbounded_applied_support_modes(self):
        bounded, _ = keys("ppo", context=self.context)
        unbounded_context = replace(self.context, support_bounded=False)
        unbounded, optional = keys("ppo", context=unbounded_context)
        self.assertEqual(bounded - unbounded, {"Episode_Metrics/action_saturation"})
        self.assertIn("Episode_Metrics/action_nominal_exceedance", unbounded)
        self.assertNotIn("Episode_Metrics/action_saturation", optional)
        with self.assertRaises(AssertionError):
            assert_keys(
                unbounded | {"Episode_Metrics/action_saturation"},
                "ppo",
                context=unbounded_context,
            )
        with self.assertRaises(ValueError):
            keys("l1-trudi-base", context=unbounded_context)

    def test_candidate_single_expert_and_zero_lambda_modes_are_finite(self):
        single = replace(
            self.context,
            families=("flat",),
            valid_families=("flat",),
            active_families=("flat",),
            visited_families=("flat",),
            candidate_routed=False,
        )
        required, _ = keys("l2-candidate-a", context=single, diagnostics=("guided",))
        self.assertIn("trudi/teacher/flat/action_nominal_exceedance", required)
        self.assertFalse(any("/route/" in key or "/oracle/" in key for key in required))
        self.assertFalse(any("/family/flat/guided_kd/" in key for key in required))
        off = replace(single, guided_kd_enabled=False)
        self.assertEqual(
            keys("l2-candidate-a", context=off), keys("l1-trudi-base", context=off)
        )
        self.assertFalse(
            any(
                key.startswith("trudi/teacher/")
                for key in keys("l2-candidate-a", context=off)[0]
            )
        )
        with self.assertRaises(ValueError):
            keys(
                "l2-candidate-a", context=replace(self.context, candidate_routed=False)
            )

    def test_sampleless_teacher_families_are_forbidden_not_optional(self):
        empty = replace(
            self.context,
            valid_families=(),
            active_families=(),
            visited_families=(),
            allow_empty=("valid_family", "active_family", "visited_family"),
        )
        for name in ("l2-trudi-student", "l2-candidate-a"):
            required, optional = keys(name, context=empty)
            self.assertFalse(
                any(
                    key.endswith(("/action_abs_mean", "/action_nominal_exceedance"))
                    and key.startswith("trudi/teacher/")
                    for key in required | optional
                )
            )
            with self.assertRaises(AssertionError):
                assert_keys(
                    required | {"trudi/teacher/stairs/action_abs_mean"},
                    name,
                    context=empty,
                )
