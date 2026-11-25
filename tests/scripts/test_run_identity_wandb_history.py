"""Offline evidence checks: mock all W&B reads, timestamps, and retry waits."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from scripts import check_run_identity_wandb_history as reader


KEY = "train/actor_loss"


def rows(*entries):
    return [{"_step": step, KEY: value} for step, value in entries]


class HistoryTests(unittest.TestCase):
    def make_api(self, scan_1000, scan_50=None, sample=None):
        run = MagicMock()
        by_page = {1000: scan_1000, 50: scan_50 if scan_50 is not None else scan_1000}
        run.scan_history.side_effect = lambda **kwargs: iter(
            by_page[kwargs["page_size"]]
        )
        run.history.return_value = sample if sample is not None else scan_1000
        api = MagicMock()
        api.run.return_value = run
        return api, run

    def check(self, api, **kwargs):
        sleep = MagicMock()
        evidence = reader.check_run(
            "entity/project/id",
            step_delta=32,
            api=api,
            clock=lambda: "2026-09-27T12:00:00Z",
            sleep=sleep,
            **kwargs,
        )
        return evidence, sleep

    def test_exact_duplicate_is_dropped_and_retried_once(self):
        duplicate = rows((0, 1.0), (32, 2.0), (32, 2.0), (64, 3.0))
        api, run = self.make_api(duplicate, sample=rows((0, 1.0), (64, 3.0)))
        evidence, sleep = self.check(api, boundary=32)
        self.assertTrue(evidence["retried"])
        self.assertEqual(evidence["reads"][0]["scan_1000"]["duplicate_count"], 1)
        self.assertEqual(evidence["unique_count"], 3)
        self.assertEqual(evidence["boundary_next_step"], 64)
        self.assertEqual(len(evidence["reads"]), 2)
        self.assertEqual(run.scan_history.call_count, 4)
        sleep.assert_called_once_with(5.0)

    def test_conflicting_duplicate_fails_without_retry(self):
        api, run = self.make_api(rows((0, 1.0), (0, 2.0)))
        sleep = MagicMock()
        with self.assertRaisesRegex(
            reader.HistoryError, "conflicting values at step 0"
        ):
            reader.check_run("e/p/id", step_delta=32, api=api, sleep=sleep)
        sleep.assert_not_called()
        self.assertEqual(run.scan_history.call_count, 1)

    def test_conflicting_sample_duplicate_fails_without_retry(self):
        api, _ = self.make_api(rows((0, 1.0)), sample=rows((0, 1.0), (0, 2.0)))
        with self.assertRaisesRegex(
            reader.HistoryError, "history_sample: conflicting values"
        ):
            self.check(api)

    def test_gap_is_rejected(self):
        api, _ = self.make_api(rows((0, 1.0), (64, 2.0)))
        with self.assertRaisesRegex(reader.HistoryError, "step gap: 0 -> 64"):
            self.check(api)

    def test_clean_queries_agree_and_no_retry(self):
        api, run = self.make_api(
            rows((0, 1.0), (32, 2.0), (64, 3.0)), sample=rows((0, 1.0), (64, 3.0))
        )
        evidence, sleep = self.check(api, boundary=32)
        self.assertFalse(evidence["retried"])
        self.assertEqual(evidence["first_step"], 0)
        self.assertEqual(evidence["last_step"], 64)
        self.assertEqual(evidence["reads"][0]["scan_50"]["raw_count"], 3)
        self.assertEqual(evidence["reads"][0]["history_sample"]["unique_count"], 2)
        self.assertEqual(
            evidence["reads"][0]["scan_1000"]["read_at_utc"], "2026-09-27T12:00:00Z"
        )
        self.assertEqual(run.scan_history.call_args_list[0].kwargs["use_cache"], False)
        sleep.assert_not_called()

    def test_scans_must_agree_even_if_sample_is_clean(self):
        api, _ = self.make_api(
            rows((0, 1.0), (32, 2.0)), rows((0, 1.0)), rows((0, 1.0))
        )
        with self.assertRaisesRegex(
            reader.HistoryError, "scan_1000 and scan_50 disagree"
        ):
            self.check(api)

    def test_sample_must_correspond_to_full_scan(self):
        api, _ = self.make_api(rows((0, 1.0)), sample=rows((0, 9.0)))
        with self.assertRaisesRegex(
            reader.HistoryError, "sampled history .* disagrees"
        ):
            self.check(api)

    def test_boundary_must_be_present(self):
        api, _ = self.make_api(rows((0, 1.0), (32, 2.0)))
        with self.assertRaisesRegex(
            reader.HistoryError, "boundary 32 and next step 64"
        ):
            self.check(api, boundary=32)

    def test_cli_prints_json(self):
        api, _ = self.make_api(rows((0, 1.0), (1, 2.0)))
        out = io.StringIO()
        with (
            patch.object(reader, "wandb") as wandb,
            patch.object(reader, "utc_now", return_value="2026-09-27T12:00:00Z"),
        ):
            wandb.Api.return_value = api
            with redirect_stdout(out):
                self.assertEqual(
                    reader.main(
                        ["entity/project/id", "--step-delta", "1", "--boundary", "0"]
                    ),
                    0,
                )
        printed = json.loads(out.getvalue())
        self.assertEqual(printed["unique_count"], 2)
        self.assertEqual(printed["boundary_next_step"], 1)
        self.assertEqual(printed["sampled_history_role"], "corroboration_only")


if __name__ == "__main__":
    unittest.main()
