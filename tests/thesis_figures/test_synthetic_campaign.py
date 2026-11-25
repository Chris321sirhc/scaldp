"""The seeded synthetic campaign: determinism, admission, and a full render.

`synthetic.write_campaign` stands in for the final campaign so the unchanged
pipeline (`render_all.render`) admits every run and renders every plan id
that has an analysis, generator, method or published figure. F13 needs the verified
action-probe harvest and F14 a separate reproduction run set: without their real
inputs both stay unavailable (probe data is never synthesized) and the render exits 1.
The same seed must write byte-identical files, clips included.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx  # noqa: F401  (puts src on sys.path)

FULL = all(
    importlib.util.find_spec(name)
    for name in ("numpy", "matplotlib", "yaml", "imageio", "imageio_ffmpeg")
)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@unittest.skipUnless(FULL, "needs the analysis and media extras")
class SyntheticCampaignTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("MPLBACKEND", "Agg")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_same_seed_writes_byte_identical_files(self):
        from scaldp.reporting.thesis import synthetic

        synthetic.write_campaign(self.root / "a", seed=0)
        synthetic.write_campaign(self.root / "b", seed=0)
        first, second = _tree_hashes(self.root / "a"), _tree_hashes(self.root / "b")
        self.assertTrue(first)
        self.assertEqual(first, second)

    def test_render_admits_every_run_and_renders_every_plan_id(self):
        from scaldp.reporting.thesis import figures_plan, render_all, synthetic

        campaign = synthetic.write_campaign(self.root / "inputs", seed=0)
        constants = fx.write_constants(self.root / "inputs" / "constants.json")
        results = fx.write_results_scope(self.root / "inputs" / "results")
        self.assertTrue(campaign.campaign_env.is_file())
        self.assertTrue(campaign.suite.is_file())
        index, code = render_all.render(
            render_all.Inputs(
                campaigns=[campaign.campaign],
                out=self.root / "out",
                cut="all",
                receipts=list(campaign.receipts),
                renders=campaign.renders,
                campaign_env=campaign.campaign_env,
                suite=campaign.suite,
                config_root=fx.ROOT,
                parameters={
                    "threshold_crossings": {
                        "reference_file": str(campaign.reference_return)
                    }
                },
                constants=constants,
                results=results,
            )
        )
        self.assertEqual(index["excluded"], [])
        self.assertEqual(len(index["runs"]), 42)
        figures = {item["register_id"]: item for item in index["figures"]}
        for entry in figures_plan.PLAN:
            if entry.kind in ("analysis", "generator", "method", "published"):
                self.assertEqual(
                    figures[entry.register_id]["state"],
                    "rendered",
                    (entry.register_id, figures[entry.register_id].get("reason")),
                )
        # This campaign has no action-probe harvest and no paper-repro input. Keep the
        # incomplete-render exit contract and require F13 and F14 to be the only
        # unavailable figures; neither kind is ever filled synthetically.
        unavailable = {
            register_id: item["reason"]
            for register_id, item in figures.items()
            if item["state"] == "unavailable"
        }
        self.assertEqual(
            unavailable,
            {
                "F13": "F13 needs --action-probes <harvest folder>",
                "F14": "F14 needs --repro <paper-repro directory>",
            },
        )
        self.assertEqual(figures["F14"].get("artifacts", []), [])
        self.assertEqual(figures["F14"]["by_id"], [])
        self.assertEqual(code, 1)

        # The censoring path renders: exactly one seed never reaches the
        # headline threshold and F2 marks it right-censored at its last grid
        # point, with every other seed crossing.
        table = next(
            artifact
            for artifact in figures["F2"]["artifacts"]
            if artifact["media"] == "csv"
        )
        rows = list(csv.DictReader((self.root / "out" / table["relative_path"]).open()))
        headline = [row for row in rows if row["headline"] == "True"]
        self.assertEqual(len(headline), 42)
        censored = [row for row in headline if row["censored"] == "True"]
        self.assertEqual(len(censored), 1)
        self.assertEqual(censored[0]["censored_at"], "150000000")
        self.assertTrue(
            all(row["crossing_transitions"] for row in headline if row is not censored[0])
        )


if __name__ == "__main__":
    unittest.main()
