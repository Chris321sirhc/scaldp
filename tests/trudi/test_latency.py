"""Latency timing includes synchronization and excludes action validation."""

import unittest
from unittest.mock import patch
from scaldp.training_eval.latency import measure_policy_latency, latency_report


class LatencyTests(unittest.TestCase):
    def test_warmup_sync_and_validation_order(self):
        events = []
        ticks = iter((0.0, 0.001, 1.0, 1.002))

        def call():
            events.append("call")
            return "action"

        def tick():
            events.append("tick")
            return next(ticks)

        with (
            patch("scaldp.training_eval.latency.time.perf_counter", side_effect=tick),
            patch(
                "scaldp.training_eval.latency.torch.cuda.synchronize",
                side_effect=lambda: events.append("sync"),
            ),
        ):
            values = measure_policy_latency(
                call,
                "cuda:0",
                warmup=1,
                samples=2,
                validate=lambda action: events.append("validate:" + action),
            )
        self.assertEqual(
            events,
            [
                "call",
                "sync",
                "tick",
                "call",
                "sync",
                "tick",
                "validate:action",
                "tick",
                "call",
                "sync",
                "tick",
                "validate:action",
            ],
        )
        self.assertAlmostEqual(values[0], 1.0)
        self.assertAlmostEqual(values[1], 2.0)

    def test_invalid_action_propagates(self):
        def validate(action):
            raise ValueError("invalid action")

        with self.assertRaisesRegex(ValueError, "invalid action"):
            measure_policy_latency(
                lambda: None, "cpu", warmup=0, samples=1, validate=validate
            )

    def test_p95_gate_is_strict_and_keeps_sample_count(self):
        report = latency_report([1.0, 2.0, 3.0], 2.9)
        self.assertEqual(report["policy_latency_samples"], 3)
        self.assertEqual(report["policy_latency_p95_ms"], 2.9)
        self.assertEqual(report["policy_latency_mean_ms"], 2.0)
        self.assertFalse(report["latency_pass"])
