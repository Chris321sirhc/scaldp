"""Key inventory over toy run dirs: per-figure coverage and W&B pairing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx
from scaldp.reporting.thesis import key_inventory


class KeyInventoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.campaign = Path(self._tmp.name)
        self.runs = self.campaign / "runs"

    def test_zero_kd_run_covers_f3_f11_f12_without_kd_keys(self):
        run = fx.write_run(self.runs, "cell-21")
        fx.write_wandb_offline(self.campaign, "abcd1234")
        payload = key_inventory.inventory([run], self.campaign / "wandb")
        record = payload["runs"][0]
        self.assertEqual(record["rows"], 7)
        self.assertEqual(record["media_rows"], 1)
        for figure in ("F3", "F11", "F12"):
            self.assertEqual(record["figures"][figure]["state"], "covered", figure)
        self.assertEqual(record["figures"]["F11"]["prefixed_keys"], [])
        self.assertEqual(
            record["figures"]["F12"]["prefixed_keys"],
            ["Episode_Reward/action_rate_l2", "Episode_Reward/track_linear_velocity"],
        )
        self.assertEqual(record["wandb"]["state"], "binary_only")
        self.assertEqual(
            record["keys"]["Perf/collection_time"], {"rows": 6, "non_null": 6}
        )

    def test_kd_run_lists_guided_kd_keys(self):
        run = fx.write_run(self.runs, "cell-kd", rows=fx.metrics_rows(kd=True))
        record = key_inventory.inventory([run])["runs"][0]
        self.assertEqual(
            record["figures"]["F11"]["prefixed_keys"], ["trudi/guided_kd/loss"]
        )

    def test_missing_perf_key_marks_f3_missing(self):
        rows = fx.metrics_rows()
        for row in rows:
            row.pop("Perf/learning_time", None)
        run = fx.write_run(self.runs, "cell-x", rows=rows)
        record = key_inventory.inventory([run])["runs"][0]
        self.assertEqual(record["figures"]["F3"]["state"], "missing")
        self.assertEqual(
            record["figures"]["F3"]["missing_required"], ["Perf/learning_time"]
        )

    def test_keys_in_some_runs_names_the_difference(self):
        a = fx.write_run(self.runs, "a")
        b = fx.write_run(self.runs, "b", rows=fx.metrics_rows(kd=True))
        payload = key_inventory.inventory([a, b])
        self.assertEqual(payload["keys_in_some_runs"], ["trudi/guided_kd/loss"])

    def test_run_without_metrics_is_reported_not_skipped(self):
        empty = self.runs / "empty"
        empty.mkdir(parents=True)
        payload = key_inventory.inventory([empty])
        self.assertEqual(payload["runs"][0]["state"], "no_metrics_jsonl")


if __name__ == "__main__":
    unittest.main()
