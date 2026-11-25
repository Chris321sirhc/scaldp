"""The W-0g gate C1 launch surface: the two smoke launchers and the box they pin.

A launcher is reviewed once and submitted later, so the things that make it the arm
Chris approved have to be checked mechanically rather than re-read. Two properties
matter here. The budget must be the smoke budget, because the whole reason W-0g uses one
launcher per gate is that an approved command must not be reusable at a larger spend.
And the box must be pinned to the value the evidence is pre-registered against, because
a rule is re-derived at launch from the live action scale.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from scaldp.actions.bounds import (
    ACTION_BOUNDS_RULES,
    assert_log_det,
    g1_bounds,
    parse_action_bounds_option,
    resolve_action_bounds,
)

try:
    import yaml

    HAS_YAML = True
except ImportError:  # pragma: no cover - exercised by the host-side run
    HAS_YAML = False

ROOT = Path(__file__).resolve().parents[2]
ACTION_DIM = 29

# D1, decided 2026-08-27: rom_capped at cap 2.0.
EXPECTED_LOG_DET = "14.170279892262917"
SMOKE_TRANSITIONS = 4096 * 128 * 24  # 12,582,912
SCREEN_TRANSITIONS = 4096 * 128 * 96  # 50,331,648


class ActionBoundsOptionTests(unittest.TestCase):
    """`--action-bounds`: every value the launchers can pass, and what is refused."""

    def test_a_bare_number_stays_the_uniform_pre_w0g_form(self) -> None:
        self.assertEqual(parse_action_bounds_option("1.0"), 1.0)
        self.assertEqual(parse_action_bounds_option("3.5"), 3.5)
        self.assertTrue(
            resolve_action_bounds(
                parse_action_bounds_option("1.0"), ACTION_DIM
            ).is_identity
        )

    def test_the_selected_rule_parses_to_the_selected_box(self) -> None:
        spec = parse_action_bounds_option("rom_capped:2.0")
        self.assertEqual(spec, {"rule": "rom_capped", "cap": 2.0})
        self.assertEqual(
            resolve_action_bounds(spec, ACTION_DIM).c,
            g1_bounds("rom_capped", cap=2.0).c,
        )

    def test_ctrlrange_takes_an_optional_headroom(self) -> None:
        self.assertEqual(parse_action_bounds_option("ctrlrange"), {"rule": "ctrlrange"})
        self.assertEqual(
            parse_action_bounds_option("ctrlrange:4.0"),
            {"rule": "ctrlrange", "headroom": 4.0},
        )

    def test_every_rule_name_is_accepted(self) -> None:
        for rule in ACTION_BOUNDS_RULES:
            with self.subTest(rule=rule):
                text = "rom_capped:2.0" if rule == "rom_capped" else rule
                self.assertEqual(parse_action_bounds_option(text)["rule"], rule)

    def test_a_rule_missing_or_carrying_the_wrong_parameter_refuses(self) -> None:
        # `rom_capped` with no cap is the dangerous one: it is the selected rule, and a
        # default cap would silently pick a box nobody chose.
        with self.assertRaisesRegex(ValueError, "needs a cap"):
            parse_action_bounds_option("rom_capped")
        with self.assertRaisesRegex(ValueError, "takes no parameter"):
            parse_action_bounds_option("rom:2.0")
        with self.assertRaisesRegex(ValueError, "is not a number"):
            parse_action_bounds_option("ctrlrange:wide")
        with self.assertRaisesRegex(ValueError, "neither a number nor one of"):
            parse_action_bounds_option("nonsense")
        with self.assertRaisesRegex(ValueError, "needs a value"):
            parse_action_bounds_option("   ")


class LogDetPinTests(unittest.TestCase):
    """`assert_log_det`: the check that stands between a drifted scale and a spent run."""

    def test_the_selected_box_matches_the_pinned_value(self) -> None:
        assert_log_det(g1_bounds("rom_capped", cap=2.0), float(EXPECTED_LOG_DET))

    def test_a_moved_cap_refuses_and_names_both_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            assert_log_det(g1_bounds("rom_capped", cap=2.1), float(EXPECTED_LOG_DET))
        message = str(caught.exception)
        self.assertIn("15.236203485891119", message)
        self.assertIn(EXPECTED_LOG_DET, message)
        self.assertIn("rom_capped", message)

    def test_the_identity_box_refuses_against_the_selected_pin(self) -> None:
        # The failure that would otherwise be silent: a config that lost its bounds key
        # resolves to the identity box and trains the pre-W-0g arm under a W-0g name.
        with self.assertRaisesRegex(ValueError, r"sum\(log c\) = 0\.0"):
            assert_log_det(
                resolve_action_bounds(None, ACTION_DIM), float(EXPECTED_LOG_DET)
            )

    def test_the_tolerance_is_ulp_slack_and_not_a_margin(self) -> None:
        bounds = g1_bounds("rom_capped", cap=2.0)
        assert_log_det(bounds, bounds.log_det + 5e-10)
        with self.assertRaises(ValueError):
            assert_log_det(bounds, bounds.log_det + 1e-6)

    def test_a_non_finite_expectation_refuses(self) -> None:
        for expected in (float("nan"), float("inf")):
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    assert_log_det(g1_bounds("rom_capped", cap=2.0), expected)


class BaseSmokeLauncherTests(unittest.TestCase):
    """`2026-08-27-w0g-smoke`: the campaign env that replaced the C1 smoke launcher."""

    def setUp(self) -> None:
        self.env = (
            ROOT / "containers/kit/campaigns/2026-08-27-w0g-smoke.env"
        ).read_text(encoding="utf-8")

    def test_the_launcher_is_gone_and_the_budget_stays_literal(self) -> None:
        self.assertFalse(
            (ROOT / "containers/kit-trudi-w0g-base-stairs-smoke.sbatch").exists()
        )
        self.assertIn('NUM_ENVS="4096"', self.env)
        self.assertIn("--max-iterations 24", self.env)
        self.assertNotIn("${", self.env)

    def test_the_box_is_pinned_and_passed(self) -> None:
        self.assertIn(f"--expect-action-bounds-log-det {EXPECTED_LOG_DET}", self.env)
        self.assertIn('CONFIG="configs/campaigns/2026-08-27-w0g-smoke.yaml"', self.env)

    def test_it_trains_the_base_trainer_on_stairs_at_seed_zero(self) -> None:
        for fragment in (
            'PARTITION="gpu_h100_short"',
            'TIME="00:30:00"',
            'TASK="Unitree-G1-Stairs"',
            'ENTRY_POINT="train_trudi_mjlab.py"',
            'SEED="0"',
            "--stop-on-signal",
            'RUN_ALGO="trudi-base"',
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.env)

    def test_it_carries_no_w0f_config(self) -> None:
        for stale in ("_bounds250m", "_bounds_s3p5", "_bounds_s1", "BOUNDS_ARM"):
            with self.subTest(stale=stale):
                self.assertNotIn(stale, self.env)


class CurrentCodePairedSmokeLauncherTests(unittest.TestCase):
    """The fixed two-cell current-code Base TruDi smoke, migrated to the campaign env."""

    def setUp(self) -> None:
        self.env = (
            ROOT / "containers/kit/campaigns/2026-09-01-w0g-paired-smoke.env"
        ).read_text(encoding="utf-8")

    def test_it_is_exactly_the_two_cell_fixed_array(self) -> None:
        self.assertFalse(
            (ROOT / "containers/kit-trudi-w0g-base-stairs-paired-smoke.sbatch").exists()
        )
        self.assertIn('ARRAY="0-1"', self.env)
        self.assertIn('CELL_0_ARM="identity"', self.env)
        self.assertIn('CELL_1_ARM="rom_capped"', self.env)
        self.assertIn(
            'CONFIG="configs/campaigns/2026-09-01-w0g-paired-smoke-identity.yaml"',
            self.env,
        )
        self.assertIn(
            'CELL_1_CONFIG="configs/campaigns/2026-08-27-w0g-smoke.yaml"', self.env
        )

    def test_the_mapping_pins_both_expected_logdets_and_entropy_targets(self) -> None:
        self.assertIn('CELL_0_EXPECT_LOG_DET="0.0"', self.env)
        self.assertIn('CELL_0_ENTROPY_TARGET="116"', self.env)
        self.assertIn(f'CELL_1_EXPECT_LOG_DET="{EXPECTED_LOG_DET}"', self.env)
        self.assertIn('CELL_1_ENTROPY_TARGET="101.82972010773709"', self.env)
        self.assertIn("--expect-action-bounds-log-det 0.0", self.env)
        self.assertIn(f"--expect-action-bounds-log-det {EXPECTED_LOG_DET}", self.env)

    def test_task_seed_shape_and_budget_are_literals(self) -> None:
        for fragment in (
            'TASK="Unitree-G1-Stairs"',
            'NUM_ENVS="4096"',
            'ROLLOUT_STEPS="128"',
            'SEED="0"',
            "--max-iterations 24",
            'PROFILE="canonical_reverse_base"',
            'VIDEO_EVERY="2"',
            "--curriculum-audit --stop-on-signal",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.env)

    def test_no_environment_knob_can_widen_the_fixed_budget_or_arm_set(self) -> None:
        self.assertNotIn("${", self.env)

    def test_scheduler_shape_and_run_identity_are_the_campaign_convention(self) -> None:
        for fragment in (
            'PARTITION="gpu_h100_short"',
            'TIME="00:30:00"',
            'RUN_ALGO="trudi-base"',
            "containers/kit/submit.sh 2026-09-01-w0g-paired-smoke train",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.env)


class CurrentCodePaired50MScreenLauncherTests(unittest.TestCase):
    """The fixed two-cell 50M current-code Base TruDi screen, migrated to the campaign env."""

    def setUp(self) -> None:
        self.env = (
            ROOT / "containers/kit/campaigns/2026-09-01-w0g-paired-50m.env"
        ).read_text(encoding="utf-8")

    def test_it_is_exactly_the_two_cell_mapping(self) -> None:
        self.assertFalse(
            (ROOT / "containers/kit-trudi-w0g-base-stairs-paired-50m.sbatch").exists()
        )
        self.assertIn('ARRAY="0-1"', self.env)
        self.assertIn('CELL_0_ARM="identity"', self.env)
        self.assertIn('CELL_0_EXPECT_LOG_DET="0.0"', self.env)
        self.assertIn('CELL_1_ARM="rom_capped"', self.env)
        self.assertIn(f'CELL_1_EXPECT_LOG_DET="{EXPECTED_LOG_DET}"', self.env)
        self.assertIn(
            'CONFIG="configs/campaigns/2026-09-01-w0g-paired-50m-identity.yaml"',
            self.env,
        )
        self.assertIn(
            'CELL_1_CONFIG="configs/campaigns/2026-09-01-w0g-paired-50m-rom-capped.yaml"',
            self.env,
        )

    def test_budget_arithmetic_and_training_contract_are_fixed(self) -> None:
        self.assertEqual(SCREEN_TRANSITIONS, 50331648)
        for fragment in (
            'TASK="Unitree-G1-Stairs"',
            'NUM_ENVS="4096"',
            'ROLLOUT_STEPS="128"',
            'SEED="0"',
            "--max-iterations 96",
            'PROFILE="canonical_reverse_base"',
            "--curriculum-audit --stop-on-signal",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.env)

    def test_resources_and_run_identity_are_fixed(self) -> None:
        for fragment in (
            'PARTITION="gpu_h100_il"',
            'TIME="02:00:00"',
            'RUN_ALGO="trudi-base"',
            "containers/kit/submit.sh 2026-09-01-w0g-paired-50m train",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.env)
        self.assertNotIn('PARTITION="gpu_h100"', self.env)

    def test_no_environment_override_can_widen_the_pair_or_budget(self) -> None:
        self.assertNotIn("${", self.env)
        self.assertNotIn("RESUME", self.env)


class StudentSmokeLauncherTests(unittest.TestCase):
    """`kit-trudi-w0g-student-smoke.sbatch` and the `w0g-smoke` mode it pins."""

    def setUp(self) -> None:
        self.source = (
            ROOT / "containers/kit-trudi-w0g-student-smoke.sbatch"
        ).read_text(encoding="utf-8")
        self.runner = (ROOT / "containers/kit-trudi-action-matching-run.sh").read_text(
            encoding="utf-8"
        )

    def test_the_mode_is_positional_so_an_export_cannot_widen_it(self) -> None:
        self.assertIn('kit-trudi-action-matching-run.sh" w0g-smoke', self.source)
        # The mode has to be a literal argument on the exec line, not a variable. Prose
        # in the header may name the overnight budget; no executable line may.
        executable = [
            line
            for line in self.source.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        for line in executable:
            with self.subTest(line=line):
                self.assertNotIn("overnight", line)
                self.assertNotIn("monitor-smoke", line)
        self.assertTrue(any(line.startswith("exec bash") for line in executable))

    def test_the_box_is_exported_and_pinned(self) -> None:
        self.assertIn('export ACTION_BOUNDS="rom_capped:2.0"', self.source)
        self.assertIn(f'export EXPECT_LOG_DET="{EXPECTED_LOG_DET}"', self.source)

    def test_the_w0g_mode_refuses_without_a_box(self) -> None:
        self.assertIn('if [ "$MODE" = w0g-smoke ]; then', self.runner)
        self.assertIn(
            "w0g-smoke requires ACTION_BOUNDS and EXPECT_LOG_DET", self.runner
        )

    def test_a_box_leaking_into_another_mode_refuses(self) -> None:
        # The reverse mistake: exporting the box and then submitting the overnight
        # launcher, which would run a 250M budget under a name nobody authorized.
        self.assertIn("only meaningful for the w0g-smoke mode", self.runner)

    def test_the_w0g_mode_budget_matches_the_base_arm_on_transitions(self) -> None:
        self.assertIn("  w0g-smoke)", self.runner)
        self.assertIn("    ITERATIONS=24", self.runner)
        self.assertIn(f"    CHECKPOINT_INTERVAL={SMOKE_TRANSITIONS}", self.runner)
        self.assertIn(f"    EVALUATION_INTERVAL={SMOKE_TRANSITIONS}", self.runner)
        self.assertEqual(SMOKE_TRANSITIONS, 12582912)

    def test_the_box_reaches_the_trainer(self) -> None:
        self.assertIn('--action-bounds "$ACTION_BOUNDS"', self.runner)
        self.assertIn('--expect-action-bounds-log-det "$EXPECT_LOG_DET"', self.runner)

    def test_the_overnight_budget_is_untouched(self) -> None:
        # The W-0g mode was added beside the existing modes, not folded into them.
        self.assertIn("TOTAL_TRANSITIONS=250000000", self.runner)
        self.assertIn("  smoke)", self.runner)
        self.assertIn("  monitor-smoke)", self.runner)


@unittest.skipUnless(HAS_YAML, "PyYAML is present in the simulation container")
class SmokeOverlayTests(unittest.TestCase):
    """`configs/campaigns/2026-08-27-w0g-smoke.yaml`: the Base arm's terrain and box."""

    def setUp(self) -> None:
        self.path = ROOT / "configs/campaigns/2026-08-27-w0g-smoke.yaml"
        self.overlay = yaml.safe_load(self.path.read_text(encoding="utf-8"))

    def test_it_names_stairs_and_the_smoke_budget(self) -> None:
        self.assertEqual(self.overlay["task_id"], "Unitree-G1-Stairs")
        self.assertEqual(self.overlay["terrain_family"], "stairs")
        self.assertEqual(
            self.overlay["training"]["total_transitions"], SMOKE_TRANSITIONS
        )

    def test_it_carries_the_selected_rule_and_resolves_to_the_pinned_box(self) -> None:
        spec = self.overlay["diffusion"]["action_bounds"]
        self.assertEqual(spec, {"rule": "rom_capped", "cap": 2.0})
        assert_log_det(resolve_action_bounds(spec, ACTION_DIM), float(EXPECTED_LOG_DET))

    def test_it_differs_from_the_canonical_stairs_config_in_exactly_two_keys(
        self,
    ) -> None:
        canonical = yaml.safe_load(
            (ROOT / "configs/trudi/stairs.yaml").read_text(encoding="utf-8")
        )
        differing = {
            key
            for key in set(canonical) | set(self.overlay)
            if canonical.get(key) != self.overlay.get(key)
        }
        self.assertEqual(differing, {"training", "diffusion"})


@unittest.skipUnless(HAS_YAML, "PyYAML is present in the simulation container")
class IdentitySmokeOverlayTests(unittest.TestCase):
    """`configs/campaigns/2026-09-01-w0g-paired-smoke-identity.yaml`: the named control arm."""

    def setUp(self) -> None:
        self.path = ROOT / "configs/campaigns/2026-09-01-w0g-paired-smoke-identity.yaml"
        self.overlay = yaml.safe_load(self.path.read_text(encoding="utf-8"))

    def test_it_names_stairs_and_the_fixed_smoke_budget(self) -> None:
        self.assertEqual(self.overlay["task_id"], "Unitree-G1-Stairs")
        self.assertEqual(self.overlay["terrain_family"], "stairs")
        self.assertEqual(self.overlay["teacher"], "stairs")
        self.assertEqual(
            self.overlay["training"]["total_transitions"], SMOKE_TRANSITIONS
        )

    def test_identity_box_is_explicit_and_has_zero_logdet(self) -> None:
        self.assertEqual(self.overlay["diffusion"]["action_bounds"], 1.0)
        self.assertEqual(
            resolve_action_bounds(
                self.overlay["diffusion"]["action_bounds"], ACTION_DIM
            ).log_det,
            0.0,
        )

    def test_identity_and_candidate_mirror_the_task_and_budget(self) -> None:
        candidate = yaml.safe_load(
            (ROOT / "configs/campaigns/2026-08-27-w0g-smoke.yaml").read_text(
                encoding="utf-8"
            )
        )
        for key in ("task_id", "terrain_family", "teacher"):
            self.assertEqual(self.overlay[key], candidate[key])
        self.assertEqual(self.overlay["training"], candidate["training"])


@unittest.skipUnless(HAS_YAML, "PyYAML is present in the simulation container")
class FiftyMScreenOverlayTests(unittest.TestCase):
    """The two explicit 50M overlays preserve shared evaluation/media semantics."""

    def setUp(self) -> None:
        self.shared = yaml.safe_load(
            (ROOT / "configs/trudi/shared.yaml").read_text(encoding="utf-8")
        )
        self.identity = yaml.safe_load(
            (
                ROOT / "configs/campaigns/2026-09-01-w0g-paired-50m-identity.yaml"
            ).read_text(encoding="utf-8")
        )
        self.rom = yaml.safe_load(
            (
                ROOT / "configs/campaigns/2026-09-01-w0g-paired-50m-rom-capped.yaml"
            ).read_text(encoding="utf-8")
        )

    def test_both_overlays_pin_the_same_task_and_50m_budget(self) -> None:
        for overlay in (self.identity, self.rom):
            self.assertEqual(overlay["task_id"], "Unitree-G1-Stairs")
            self.assertEqual(overlay["terrain_family"], "stairs")
            self.assertEqual(overlay["teacher"], "stairs")
            self.assertEqual(
                overlay["training"]["total_transitions"], SCREEN_TRANSITIONS
            )

    def test_the_two_action_contracts_are_explicit_and_pinned(self) -> None:
        self.assertEqual(self.identity["diffusion"]["action_bounds"], 1.0)
        self.assertEqual(
            self.rom["diffusion"]["action_bounds"], {"rule": "rom_capped", "cap": 2.0}
        )
        self.assertEqual(
            resolve_action_bounds(
                self.identity["diffusion"]["action_bounds"], ACTION_DIM
            ).log_det,
            0.0,
        )
        assert_log_det(
            resolve_action_bounds(self.rom["diffusion"]["action_bounds"], ACTION_DIM),
            float(EXPECTED_LOG_DET),
        )

    def test_evaluation_monitor_and_video_settings_are_inherited(self) -> None:
        for overlay in (self.identity, self.rom):
            self.assertNotIn("video_every_n_evaluations", overlay["training"])
            self.assertNotIn("monitor_current", overlay)
        self.assertEqual(
            self.shared["training"]["evaluation_interval_transitions"], 5000000
        )
        self.assertEqual(
            self.shared["training"]["checkpoint_interval_transitions"], 50000000
        )
        self.assertEqual(self.shared["training"]["video_every_n_evaluations"], 2)
        self.assertEqual(self.shared["evaluation"]["episodes"], 100)
        self.assertEqual(self.shared["evaluation"]["sampler"], "ode")
        self.assertFalse(self.shared["monitor_current"]["enabled"])
        self.assertEqual(
            self.shared["monitor_current"]["interval_transitions"], 10000000
        )


if __name__ == "__main__":
    unittest.main()
