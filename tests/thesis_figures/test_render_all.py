"""The one command over a toy campaign: index states, T5, exclusions, plan cuts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx
from scaldp.reporting.thesis import figures_plan, render_all

ROOT = fx.ROOT
ENV = ROOT / "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env"
SUITE = ROOT / "eval/configs/suites/go2-depth-final-v1.yaml"


class PlanTests(unittest.TestCase):
    def test_register_ids_are_unique_and_cuts_partition(self):
        ids = [entry.register_id for entry in figures_plan.PLAN]
        self.assertEqual(len(ids), len(set(ids)))
        main = {e.register_id for e in figures_plan.entries("main")}
        appendix = {e.register_id for e in figures_plan.entries("appendix")}
        self.assertFalse(main & appendix)
        self.assertEqual(main | appendix, set(ids))

    def test_blocked_entries_name_a_reason(self):
        for entry in figures_plan.PLAN:
            if entry.kind == "blocked":
                self.assertTrue(entry.blocked_reason, entry.register_id)


class RenderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.campaign = self.root / "campaign"
        runs = self.campaign / "runs"
        for seed in range(3):
            fx.write_run(
                runs,
                fx.run_name(seed, 21 + seed),
                seed=seed,
                identity={"cell": "zero_kd"},
            )
        fx.write_run(runs, "stray-dir", complete=False)

    def render(self, **kwargs):
        inputs = render_all.Inputs(
            campaigns=[self.campaign], out=self.root / "out", config_root=ROOT, **kwargs
        )
        return render_all.render(inputs)

    def test_index_lists_every_register_id_and_the_exclusion(self):
        index, _code = self.render(campaign_env=ENV, suite=SUITE)
        self.assertEqual(index["schema_version"], "thesis-figure-index/v1")
        self.assertEqual(
            [item["register_id"] for item in index["figures"]],
            [entry.register_id for entry in figures_plan.PLAN],
        )
        self.assertEqual([item["run"] for item in index["excluded"]], ["stray-dir"])
        self.assertEqual(len(index["runs"]), 3)
        on_disk = json.loads(
            (self.root / "out" / "thesis-figure-index.json").read_text()
        )
        self.assertEqual(on_disk["figures"], index["figures"])

    def test_t5_rows_and_hashes(self):
        index, _code = self.render(campaign_env=ENV, suite=SUITE)
        t5 = next(item for item in index["figures"] if item["register_id"] == "T5")
        self.assertEqual(t5["state"], "rendered")
        self.assertEqual(t5["rows"], 14)
        for artifact in t5["artifacts"]:
            self.assertRegex(artifact["sha256"], "^[0-9a-f]{64}$")
            self.assertTrue((self.root / "out" / artifact["relative_path"]).is_file())

    def test_t5_without_configs_is_unavailable(self):
        index, code = self.render()
        t5 = next(item for item in index["figures"] if item["register_id"] == "T5")
        self.assertEqual(t5["state"], "unavailable")
        self.assertEqual(code, 1)

    def test_grid_figures_unavailable_without_receipt(self):
        index, _code = self.render(campaign_env=ENV, suite=SUITE)
        f10 = next(item for item in index["figures"] if item["register_id"] == "F10")
        if f10["state"] != "not_built":
            self.assertEqual(f10["state"], "unavailable")
            self.assertIn("grid", f10["reason"])


if __name__ == "__main__":
    unittest.main()
