import unittest
from types import SimpleNamespace
from scaldp.observations.observers import Observers

import torch

from scripts.tools.box_safety import (
    CANONICAL_JOINT_NAMES,
    SafetyCapture,
    SafetyFailure,
    close_resources,
    evaluate_gate,
    exit_status,
    instrument_runner,
    nominal_range_violation,
    parser,
    past_stop_fractions,
    resolve_seed,
)


NAMES = CANONICAL_JOINT_NAMES
RANGES = tuple((-1.0, 1.0) for _ in NAMES)


def capture(
    *, rollouts=1, steps=1, position_gate="abort", velocity_gate="abort"
) -> SafetyCapture:
    return SafetyCapture(
        NAMES,
        RANGES,
        RANGES,
        num_envs=2,
        rollout_steps=steps,
        max_iterations=rollouts,
        position_gate=position_gate,
        velocity_gate=velocity_gate,
    )


def valid_evidence(*, rollouts=1, steps=1, terms=None):
    joint = {
        "position_min_rad": -0.1,
        "position_max_rad": 0.1,
        "max_abs_velocity_rad_s": 1.0,
        "max_nominal_mjcf_violation_rad": 0.0,
        "nominal_action_range": [-1.0, 1.0],
    }
    physical = rollouts * steps
    term = {
        "calls": physical,
        "raw_min": 0.0,
        "raw_max": 1.0,
        "weighted_rate_min": 0.0,
        "weighted_rate_max": 1.0,
        "returned_dt_scaled_min": 0.0,
        "returned_dt_scaled_max": 0.02,
    }
    return {
        "joint_metrics": {name: dict(joint) for name in NAMES},
        "reward_terms": {"term": term} if terms is None else terms,
        "expected_reward_terms": ["term"],
        "reward_totals": {
            "weighted_rate_sum_min": 0.0,
            "weighted_rate_sum_max": 1.0,
            "returned_dt_scaled_sum_min": 0.0,
            "returned_dt_scaled_sum_max": 0.02,
        },
        "worst_env_reward": {"reward": 0.0, "step": 1, "env": 0},
        "action_fractions": {name: 0.0 for name in NAMES},
        "critic": {
            "boundary_fraction_max": 0.0,
            "return_target_min": -1.0,
            "return_target_max": 1.0,
        },
        "support_restarts": 0,
        "max_position_violation": 0.0,
        "max_abs_velocity": 1.0,
        "integrity": {
            "physical_steps": physical,
            "expected_physical_steps": physical,
            "state_samples": physical * 2,
            "expected_state_samples": physical * 2,
            "completed_rollouts": rollouts,
            "expected_rollouts": rollouts,
            "completed_updates": rollouts,
            "expected_updates": rollouts,
            "first_rollout_action_batches": steps,
            "expected_first_rollout_action_batches": steps,
            "capture_failures": [],
        },
    }


class ArithmeticTests(unittest.TestCase):
    def test_default_seed_preserves_config_and_explicit_seed_overrides(self):
        self.assertEqual(resolve_seed(0, None), 0)
        self.assertEqual(resolve_seed(0, 1), 1)

    def test_signed_negative_extreme_is_a_violation(self):
        values = torch.zeros(2, 29)
        values[0, 3] = -2.0
        violation = nominal_range_violation(values, [-1.0] * 29, [1.0] * 29)
        self.assertEqual(float(violation[0, 3]), 1.0)
        self.assertEqual(float(violation[1, 3]), 0.0)

    def test_past_stop_fraction_is_per_joint(self):
        actions = torch.zeros(4, 29)
        actions[:, 2] = torch.tensor([-2.0, 0.0, 2.0, 0.0])
        fractions = past_stop_fractions(actions, [-1.0] * 29, [1.0] * 29)
        self.assertEqual(fractions[2], 0.5)
        self.assertEqual(sum(fractions), 0.5)


class GateTests(unittest.TestCase):
    def test_complete_contract_passes(self):
        self.assertTrue(evaluate_gate(valid_evidence())["passed"])

    def test_missing_joint_fields_fail_closed(self):
        evidence = valid_evidence()
        del evidence["joint_metrics"][NAMES[0]]["position_min_rad"]
        self.assertFalse(evaluate_gate(evidence)["passed"])

    def test_missing_reward_term_fails_closed(self):
        evidence = valid_evidence(terms={})
        evidence["integrity"]["capture_failures"] = ["missing expected term"]
        self.assertFalse(evaluate_gate(evidence)["passed"])

    def test_missing_rollout_critic_metrics_fail_closed(self):
        evidence = valid_evidence()
        evidence["critic"]["return_target_min"] = None
        self.assertFalse(evaluate_gate(evidence)["passed"])

    def test_nan_after_finite_metric_fails_closed(self):
        evidence = valid_evidence()
        evidence["critic"]["boundary_fraction_max"] = float("nan")
        self.assertFalse(evaluate_gate(evidence)["passed"])

    def test_extra_or_less_joint_coverage_fails_closed(self):
        evidence = valid_evidence()
        evidence["joint_metrics"].pop(NAMES[-1])
        self.assertFalse(evaluate_gate(evidence)["passed"])
        evidence = valid_evidence()
        evidence["joint_metrics"]["extra_joint"] = dict(
            next(iter(evidence["joint_metrics"].values()))
        )
        self.assertFalse(evaluate_gate(evidence)["passed"])

    def test_missing_or_extra_integrity_counts_fail_closed(self):
        evidence = valid_evidence()
        del evidence["integrity"]["state_samples"]
        self.assertFalse(evaluate_gate(evidence)["passed"])
        evidence = valid_evidence()
        evidence["integrity"]["physical_steps"] += 1
        self.assertFalse(evaluate_gate(evidence)["passed"])

    def test_reward_total_minimum_must_match_worst_environment_reward(self):
        evidence = valid_evidence()
        evidence["worst_env_reward"]["reward"] = -1.0
        gate = evaluate_gate(evidence)
        self.assertFalse(gate["passed"])
        self.assertIn(
            "returned reward minimum does not match worst environment reward",
            gate["failures"],
        )


class CaptureTests(unittest.TestCase):
    def test_raw_term_is_called_once_and_nan_sanitized_output_does_not_hide_it(self):
        probe = capture()
        probe.begin_reward_compute(0.02, True)
        probe.observe_reward_term("term", torch.tensor([float("nan"), 2.0]), -0.5)
        probe.finish_step(torch.tensor([0.0, -0.02]), torch.zeros(2, dtype=torch.bool))
        self.assertEqual(probe.reward_terms["term"]["calls"], 1)
        self.assertTrue(probe.raw_nonfinite)
        self.assertAlmostEqual(
            probe.reward_terms["term"]["returned_dt_scaled_min"], -0.02, places=6
        )

    def test_returned_reward_snapshot_survives_reused_buffer_and_matches_worst(self):
        probe = capture(steps=2)
        reward = torch.tensor([1.0, 2.0])
        for value in (reward, reward):
            probe.begin_reward_compute(1.0, False)
            probe.observe_reward_term("term", torch.zeros(2), 1.0)
            probe.finish_step(value, torch.zeros(2, dtype=torch.bool))
            reward.mul_(10.0)
        report = probe.report(config="fake", status="completed")
        self.assertEqual(probe.reward_return_sums[0].tolist(), [1.0, 2.0])
        self.assertEqual(
            report["reward_totals"]["returned_dt_scaled_sum_min"],
            report["worst_env_reward"]["reward"],
        )

    def test_pre_reset_state_is_captured_and_negative_extreme_survives(self):
        probe = capture()
        positions = torch.zeros(2, 29)
        positions[0, 0] = -4.0
        probe.observe_state(positions, torch.zeros(2, 29))
        self.assertEqual(probe.state_samples, 2)
        self.assertEqual(float(probe.max_position_violation[0]), 3.0)

    def test_multiple_rollouts_freeze_first_rollout_counts(self):
        probe = capture(rollouts=2)
        for rollout in range(2):
            probe.begin_rollout(rollout)
            action = torch.zeros(2, 29)
            probe.observe_actor_sample(action, "sde")
            probe.observe_action(action)
            probe.begin_reward_compute(0.02, True)
            probe.observe_reward_term("term", torch.zeros(2), 1.0)
            probe.finish_step(torch.zeros(2), torch.zeros(2, dtype=torch.bool))
            probe.end_rollout()
            probe.complete_rollout()
        report = probe.report(config="fake", status="completed")
        self.assertEqual(
            report["rollout"]["actor_action_hook_matches_first_rollout"], 1
        )
        self.assertEqual(report["rollout"]["actual_action_batches_first_rollout"], 1)

    def test_sampler_shape_and_correspondence_are_checked(self):
        probe = capture()
        probe.begin_rollout(0)
        actor_action = torch.zeros(2, 29)
        probe.observe_actor_sample(actor_action, "ode")
        probe.observe_action(torch.ones(2, 29))
        self.assertTrue(probe.failures)


class ContextCleanupTests(unittest.TestCase):
    def _runner(self, *, with_reset=True):
        def term(_env):
            return torch.zeros(2)

        class Manager:
            _term_names = ["term"]
            _term_cfgs = [SimpleNamespace(func=term, weight=1.0)]
            _scale_by_dt = True

            def compute(self, dt):
                return self._term_cfgs[0].func(self)

        state = SimpleNamespace(
            joint_pos=torch.zeros(2, 29),
            joint_vel=torch.zeros(2, 29),
            default_joint_pos_limits=torch.ones(2, 29, 2),
        )
        robot = SimpleNamespace(joint_names=NAMES, data=state)
        fields = {
            "reward": torch.zeros(2),
            "reward_manager": Manager(),
            "scene": {"robot": robot},
            "action_manager": SimpleNamespace(_terms={}),
        }
        if with_reset:
            fields["_reset_idx"] = lambda env_ids: None
        live = SimpleNamespace(**fields)
        samples, steps = Observers(), Observers()

        def sample(observation, *args, **kwargs):
            action = torch.zeros(2, 29)
            samples.emit(action, kwargs.get("sampler", args[0] if args else None))
            return action

        def step(action):
            steps.emit("before", action)
            result = (None, None, live.reward, torch.zeros(2), torch.zeros(2), {})
            steps.emit("after", result)
            return result

        actor = SimpleNamespace(sample=sample, sample_observers=samples)
        adapter = SimpleNamespace(env=live, step=step, step_observers=steps)
        runner = SimpleNamespace(
            env=adapter,
            trainer=SimpleNamespace(actor=actor),
            _underlying_env=lambda: live,
        )
        return runner, live

    def test_context_restores_wrappers_after_success_and_failure(self):
        runner, live = self._runner()
        original_step = runner.env.step
        original_compute = live.reward_manager.compute
        original_func = live.reward_manager._term_cfgs[0].func
        with instrument_runner(runner, capture()):
            self.assertIs(runner.env.step, original_step)
            self.assertEqual(len(runner.env.step_observers.callbacks), 1)
            self.assertEqual(len(runner.trainer.actor.sample_observers.callbacks), 1)
        self.assertIs(runner.env.step, original_step)
        self.assertIs(live.reward_manager.compute.__func__, original_compute.__func__)
        self.assertIs(live.reward_manager._term_cfgs[0].func, original_func)
        with self.assertRaises(RuntimeError):
            with instrument_runner(runner, capture()):
                raise RuntimeError("synthetic failure")
        self.assertIs(runner.env.step, original_step)

    def test_setup_failure_does_not_leave_half_installed_wrappers(self):
        runner, live = self._runner(with_reset=False)
        original_step = runner.env.step
        original_compute = live.reward_manager.compute
        with self.assertRaises(RuntimeError):
            with instrument_runner(runner, capture()):
                pass
        self.assertIs(runner.env.step, original_step)
        self.assertIs(live.reward_manager.compute.__func__, original_compute.__func__)

    def test_position_gate_abort_is_default_and_record_completes_with_failed_verdict(
        self,
    ):
        runner, live = self._runner()
        live.scene["robot"].data.joint_pos[0, 0] = 2.0
        abort_probe = capture()
        with instrument_runner(runner, abort_probe):
            live.reward_manager.compute(0.02)
            with self.assertRaises(SafetyFailure):
                runner.env.step(torch.zeros(2, 29))

        runner, live = self._runner()
        live.scene["robot"].data.joint_pos[0, 0] = 2.0
        record_probe = capture(position_gate="record")
        with instrument_runner(runner, record_probe):
            live.reward_manager.compute(0.02)
            runner.env.step(torch.zeros(2, 29))
        report = record_probe.report(config="fake", status="completed")
        self.assertEqual(report["position_gate"]["mode"], "record")
        self.assertEqual(report["position_gate"]["verdict"], "FAIL")
        self.assertFalse(report["gate"]["passed"])

    def test_nonfinite_reward_and_velocity_still_abort_in_record_mode(self):
        runner, live = self._runner()
        probe = capture(position_gate="record")
        live.reward = torch.tensor([float("nan"), 0.0])
        with instrument_runner(runner, probe):
            live.reward_manager.compute(0.02)
            with self.assertRaises(SafetyFailure):
                runner.env.step(torch.zeros(2, 29))

        runner, live = self._runner()
        live.scene["robot"].data.joint_vel[0, 0] = 61.0
        probe = capture(position_gate="record")
        with instrument_runner(runner, probe):
            live.reward_manager.compute(0.02)
            with self.assertRaises(SafetyFailure):
                runner.env.step(torch.zeros(2, 29))


class ReportModeTests(unittest.TestCase):
    """``--position-gate report``: overshoot is recorded but never gates (Chris, 2026-09-15)."""

    @staticmethod
    def overshoot_only_evidence():
        evidence = valid_evidence()
        evidence["max_position_violation"] = 0.784
        for metric in evidence["joint_metrics"].values():
            metric["max_nominal_mjcf_violation_rad"] = 0.784
        return evidence

    def test_default_gating_is_unchanged_for_overshoot(self):
        gate = evaluate_gate(self.overshoot_only_evidence())
        self.assertFalse(gate["passed"])
        self.assertEqual(
            gate["failures"], ["nominal MJCF range violation 0.784 rad > 0.25 rad"]
        )
        self.assertEqual(gate["thresholds"]["nominal_position_violation_rad_max"], 0.25)
        self.assertEqual(exit_status({"gate": gate}, "completed"), 1)

    def test_overshoot_only_capture_passes_with_exit_zero(self):
        gate = evaluate_gate(self.overshoot_only_evidence(), position_gating=False)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["failures"], [])
        self.assertEqual(
            gate["thresholds"],
            {
                "critic_boundary_fraction_max": 0.01,
                "joint_velocity_rad_s_max": 60.0,
                "support_restarts_max": 0,
            },
        )
        self.assertEqual(exit_status({"gate": gate}, "completed"), 0)
        self.assertEqual(exit_status({"gate": gate}, "failed"), 1)

    def test_report_mode_still_gates_the_four_blow_up_checks_and_position_evidence(
        self,
    ):
        cases = {
            "velocity above 60 rad/s": ("max_abs_velocity", 60.5),
            "critic boundary above 0.01": (
                "critic",
                {
                    "boundary_fraction_max": 0.02,
                    "return_target_min": -1.0,
                    "return_target_max": 1.0,
                },
            ),
            "support restart": ("support_restarts", 1),
            "non-finite state": ("state_nonfinite", True),
            "non-finite reward": ("raw_nonfinite", True),
            "missing position evidence": ("max_position_violation", None),
            "non-finite position evidence": ("max_position_violation", float("nan")),
        }
        for label, (key, value) in cases.items():
            with self.subTest(case=label):
                evidence = self.overshoot_only_evidence()
                evidence[key] = value
                gate = evaluate_gate(evidence, position_gating=False)
                self.assertFalse(gate["passed"])
                self.assertEqual(exit_status({"gate": gate}, "completed"), 1)
        evidence = self.overshoot_only_evidence()
        evidence["max_abs_velocity"] = 60.0
        self.assertTrue(evaluate_gate(evidence, position_gating=False)["passed"])

    def test_report_capture_differs_from_record_only_by_the_overshoot_failure(self):
        reports = {}
        for mode in ("record", "report"):
            runner, live = ContextCleanupTests()._runner()
            live.scene["robot"].data.joint_pos[0, 0] = 2.0
            probe = capture(position_gate=mode)
            with instrument_runner(runner, probe):
                live.reward_manager.compute(0.02)
                runner.env.step(torch.zeros(2, 29))
            reports[mode] = probe.report(config="fake", status="completed")
        record_failures = reports["record"]["gate"]["failures"]
        overshoot = [
            item
            for item in record_failures
            if item.startswith("nominal MJCF range violation")
        ]
        self.assertEqual(overshoot, ["nominal MJCF range violation 1 rad > 0.25 rad"])
        self.assertEqual(
            [item for item in record_failures if item not in overshoot],
            reports["report"]["gate"]["failures"],
        )
        self.assertEqual(
            reports["report"]["position_gate"],
            {
                "mode": "report",
                "gating": False,
                "verdict": "NOT GATING",
                "max_nominal_mjcf_violation_rad": 1.0,
            },
        )
        self.assertEqual(
            reports["record"]["position_gate"],
            {
                "mode": "record",
                "threshold_rad": 0.25,
                "verdict": "FAIL",
                "passed": False,
            },
        )
        self.assertEqual(
            reports["report"]["joint_metrics"][NAMES[0]][
                "max_nominal_mjcf_violation_rad"
            ],
            1.0,
        )

    def test_report_mode_does_not_abort_on_overshoot_but_aborts_on_velocity(self):
        runner, live = ContextCleanupTests()._runner()
        live.scene["robot"].data.joint_pos[0, 0] = 5.0
        with instrument_runner(runner, capture(position_gate="report")):
            live.reward_manager.compute(0.02)
            runner.env.step(torch.zeros(2, 29))

        runner, live = ContextCleanupTests()._runner()
        live.scene["robot"].data.joint_vel[0, 0] = 61.0
        with instrument_runner(runner, capture(position_gate="report")):
            live.reward_manager.compute(0.02)
            with self.assertRaises(SafetyFailure):
                runner.env.step(torch.zeros(2, 29))

    def test_unknown_mode_refuses_and_parser_accepts_report_with_log_det_pin(self):
        with self.assertRaises(ValueError):
            capture(position_gate="off")
        args = parser().parse_args(
            [
                "--config",
                "c",
                "--output",
                "o",
                "--position-gate",
                "report",
                "--expect-action-bounds-log-det",
                "6.0590307564472035",
            ]
        )
        self.assertEqual(args.position_gate, "report")
        self.assertEqual(args.expect_action_bounds_log_det, 6.0590307564472035)
        self.assertIsNone(
            parser()
            .parse_args(["--config", "c", "--output", "o"])
            .expect_action_bounds_log_det
        )
        with self.assertRaises(SystemExit):
            parser().parse_args(
                ["--config", "c", "--output", "o", "--position-gate", "off"]
            )


class VelocityReportModeTests(unittest.TestCase):
    """``--velocity-gate report``: joint speed is recorded but never gates (Chris, 2026-09-21).

    Array 7086140 aborted all five critic-range cells on this gate before any critic
    target existed. The reward already penalises joint speed, so the critic-range test
    must run through it and record it.
    """

    @staticmethod
    def fast_only_evidence():
        evidence = valid_evidence()
        evidence["max_abs_velocity"] = 75.37
        return evidence

    def test_default_gating_is_unchanged_for_speed(self):
        gate = evaluate_gate(self.fast_only_evidence())
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["failures"], ["joint velocity 75.37 rad/s > 60.0 rad/s"])
        self.assertEqual(
            parser().parse_args(["--config", "c", "--output", "o"]).velocity_gate,
            "abort",
        )

    def test_speed_only_evidence_passes_and_drops_the_threshold(self):
        gate = evaluate_gate(self.fast_only_evidence(), velocity_gating=False)
        self.assertTrue(gate["passed"])
        self.assertNotIn("joint_velocity_rad_s_max", gate["thresholds"])
        self.assertEqual(exit_status({"gate": gate}, "completed"), 0)

    def test_report_mode_still_gates_missing_or_nonfinite_speed_and_the_critic(self):
        cases = {
            "missing velocity evidence": ("max_abs_velocity", None),
            "non-finite velocity evidence": ("max_abs_velocity", float("nan")),
            "critic boundary above 0.01": (
                "critic",
                {
                    "boundary_fraction_max": 0.02,
                    "return_target_min": -1.0,
                    "return_target_max": 1.0,
                },
            ),
        }
        for label, (key, value) in cases.items():
            with self.subTest(case=label):
                evidence = self.fast_only_evidence()
                evidence[key] = value
                self.assertFalse(
                    evaluate_gate(evidence, velocity_gating=False)["passed"]
                )

    def test_report_capture_does_not_abort_on_speed_and_records_it(self):
        runner, live = ContextCleanupTests()._runner()
        live.scene["robot"].data.joint_vel[0, 0] = 75.0
        probe = capture(position_gate="report", velocity_gate="report")
        with instrument_runner(runner, probe):
            live.reward_manager.compute(0.02)
            runner.env.step(torch.zeros(2, 29))
        report = probe.report(config="fake", status="completed")
        self.assertEqual(report["velocity_gate"]["mode"], "report")
        self.assertFalse(report["velocity_gate"]["gating"])
        self.assertEqual(report["velocity_gate"]["max_abs_velocity_rad_s"], 75.0)
        self.assertFalse(
            any(
                item.startswith("joint velocity") for item in report["gate"]["failures"]
            )
        )

    def test_report_capture_still_aborts_on_nonfinite_reward(self):
        runner, live = ContextCleanupTests()._runner()
        live.reward = torch.tensor([float("nan"), 0.0])
        with instrument_runner(runner, capture(velocity_gate="report")):
            live.reward_manager.compute(0.02)
            with self.assertRaises(SafetyFailure):
                runner.env.step(torch.zeros(2, 29))

    def test_abort_capture_still_stops_on_speed(self):
        runner, live = ContextCleanupTests()._runner()
        live.scene["robot"].data.joint_vel[0, 0] = 75.0
        with instrument_runner(runner, capture(position_gate="report")):
            live.reward_manager.compute(0.02)
            with self.assertRaises(SafetyFailure):
                runner.env.step(torch.zeros(2, 29))

    def test_unknown_velocity_mode_refuses(self):
        with self.assertRaises(ValueError):
            capture(velocity_gate="record")
        with self.assertRaises(SystemExit):
            parser().parse_args(
                ["--config", "c", "--output", "o", "--velocity-gate", "off"]
            )


class FinalisationTests(unittest.TestCase):
    def test_runtime_error_after_complete_evidence_fails(self):
        probe = capture()
        report = probe.report(config="fake", status="completed", error="close failed")
        self.assertFalse(report["gate"]["passed"])

    def test_each_close_operation_is_recorded_as_a_failure(self):
        class Broken:
            def close(self):
                raise RuntimeError("broken close")

            def finish(self):
                raise RuntimeError("broken finish")

        errors = close_resources(Broken(), Broken(), Broken())
        self.assertEqual(len(errors), 3)
        self.assertTrue(any("runner" in error for error in errors))
        self.assertTrue(any("logger" in error for error in errors))
        self.assertTrue(any("environment" in error for error in errors))

    def test_device_is_recorded_and_reduced_cpu_is_not_acceptance_mode(self):
        probe = capture()
        probe.configure_devices(
            SimpleNamespace(device="cpu"), SimpleNamespace(device=torch.device("cpu"))
        )
        report = probe.report(config="fake", status="failed")
        self.assertEqual(report["device"]["actual_env"], "cpu")
        self.assertFalse(report["device"]["acceptance_mode"])


if __name__ == "__main__":
    unittest.main()
