"""Synthetic mode (H-E154): the watermark, placeholders, by-id export, and the switch."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests.thesis_figures import fixtures as fx
from scaldp.reporting import thesis as thesis_pkg
from scaldp.reporting.thesis import figures_plan, placeholders, render_all

ROOT = fx.ROOT
ENV = ROOT / "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env"
SUITE = ROOT / "eval/configs/suites/go2-depth-final-v1.yaml"
HAVE_MPL = importlib.util.find_spec("matplotlib") is not None


def png_description(path: Path) -> str | None:
    from PIL import Image

    with Image.open(path) as image:
        return image.info.get("Description")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(HAVE_MPL, "needs matplotlib")
class WatermarkTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _save(self, name: str) -> Path:
        from scaldp.analysis import figures

        plt = figures.mpl()
        fig = plt.figure(figsize=(4, 3))
        fig.add_subplot().plot([0, 1], [0, 1])
        path = self.root / name
        fig.savefig(path, facecolor=figures.SURFACE)
        plt.close(fig)
        return path

    def test_mark_only_inside_the_block_and_bytes_stable(self):
        plain = self._save("plain.png")
        with placeholders.watermarking():
            first = self._save("first.png")
            second = self._save("second.png")
        after = self._save("after.png")
        self.assertIsNone(png_description(plain))
        self.assertEqual(png_description(first), "SYNTHETIC")
        self.assertEqual(sha(first), sha(second))
        self.assertNotEqual(sha(first), sha(plain))
        self.assertEqual(sha(plain), sha(after))

    def test_svg_twin_is_marked(self):
        with placeholders.watermarking():
            svg = self._save("twin.svg")
        text = svg.read_text(encoding="utf-8")
        self.assertIn("SYNTHETIC", text)

    def test_placeholder_card(self):
        with placeholders.watermarking():
            card = placeholders.placeholder_figure(
                "F5", "Disagreement vs gain", "blocked on O4", self.root / "F5.png"
            )
        self.assertEqual(png_description(card), "SYNTHETIC")


class TableExportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name)
        (self.out / "a").mkdir()
        with (self.out / "a" / "t.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows([["cell", "iqm_%"], ["G-0", "1.0"]])

    def entry(self, synthetic: bool) -> dict:
        return {
            "register_id": "T1",
            "state": "synthetic" if synthetic else "rendered",
            "synthetic": synthetic,
            "artifacts": [
                {"relative_path": "a/t.csv", "media": "csv", "status": "available"}
            ],
        }

    def test_synthetic_table_leads_with_marker_row(self):
        paths = placeholders.export_by_id(self.entry(True), self.out)
        self.assertEqual(paths, ["by-id/T1.csv", "by-id/T1.tex"])
        rows = list(csv.reader((self.out / "by-id/T1.csv").open()))
        self.assertEqual(rows[1][0], "SYNTHETIC")
        tex = (self.out / "by-id/T1.tex").read_text()
        self.assertIn(r"\multicolumn{2}{c}{\textbf{SYNTHETIC}}", tex)
        self.assertIn(r"iqm\_\%", tex)

    def test_tex_escape_maps_lambda_and_minus(self):
        self.assertEqual(placeholders.tex_escape("\u03bb=\u22121"), r"$\lambda$=$-$1")

    def test_real_table_has_no_marker_and_replaces_synthetic(self):
        placeholders.export_by_id(self.entry(True), self.out)
        placeholders.export_by_id(self.entry(False), self.out)
        self.assertNotIn("SYNTHETIC", (self.out / "by-id/T1.csv").read_text())
        self.assertNotIn("SYNTHETIC", (self.out / "by-id/T1.tex").read_text())

    def test_empty_real_table_replaces_synthetic_with_no_rows(self):
        placeholders.export_by_id(self.entry(True), self.out)
        (self.out / "a" / "t.csv").write_text("")
        placeholders.export_by_id(self.entry(False), self.out)
        self.assertEqual((self.out / "by-id/T1.csv").read_text(), "no rows\n")
        tex = (self.out / "by-id/T1.tex").read_text()
        self.assertIn("no rows", tex)
        self.assertNotIn("SYNTHETIC", tex)

    def test_unrendered_id_leaves_no_file(self):
        placeholders.export_by_id(self.entry(True), self.out)
        gone = {**self.entry(False), "state": "unavailable"}
        self.assertEqual(placeholders.export_by_id(gone, self.out), [])
        self.assertFalse(list((self.out / "by-id").glob("T1.*")))


@unittest.skipUnless(HAVE_MPL, "needs matplotlib")
class SyntheticSwitchTests(unittest.TestCase):
    """The switch over a stub generator: the toy campaign stands in for synthetic inputs."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.real = self.root / "real"
        for seed in range(3):
            fx.write_run(
                self.real / "runs",
                fx.run_name(seed, 21 + seed),
                seed=seed,
                identity={"cell": "zero_kd"},
            )
        stub = types.SimpleNamespace(write_campaign=self._write_campaign)
        patches = [
            mock.patch.dict(sys.modules, {"scaldp.reporting.thesis.synthetic": stub}),
            mock.patch.object(thesis_pkg, "synthetic", stub, create=True),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _write_campaign(self, root: Path, *, seed: int = 0):
        campaign = root / "campaign"
        for s in range(3):
            fx.write_run(
                campaign / "runs",
                fx.run_name(s, 31 + s),
                seed=s,
                identity={"cell": "zero_kd"},
            )
        reference = root / "reference.json"
        reference.write_text("{}", encoding="utf-8")
        return types.SimpleNamespace(
            campaign=campaign,
            receipts=[],
            renders=None,
            reference_return=reference,
            campaign_env=ENV,
            suite=SUITE,
        )

    def render(self, campaigns):
        inputs = render_all.Inputs(
            campaigns=campaigns,
            out=self.root / "out",
            config_root=ROOT,
            synthetic=True,
        )
        return render_all.render(inputs)

    def test_every_id_gets_a_by_id_file_and_real_ids_stay_real(self):
        index, code = self.render([self.real])
        self.assertEqual(code, 0)
        self.assertEqual(index["mode"], "mixed")
        out = self.root / "out"
        by_state = {item["register_id"]: item for item in index["figures"]}
        self.assertEqual(
            set(by_state), {entry.register_id for entry in figures_plan.PLAN}
        )
        for register_id, item in by_state.items():
            self.assertTrue(item["by_id"], register_id)
            for rel in item["by_id"]:
                path = out / rel
                self.assertTrue(path.is_file(), rel)
                if path.suffix == ".png":
                    mark = png_description(path)
                    self.assertEqual(
                        mark, "SYNTHETIC" if item["synthetic"] else None, rel
                    )
                if path.suffix == ".csv":
                    has_mark = "SYNTHETIC" in path.read_text()
                    self.assertEqual(has_mark, item["synthetic"], rel)
        # The toy real campaign carries metrics, so F11 renders real; T5 had no configs.
        self.assertFalse(by_state["F11"]["synthetic"])
        self.assertTrue(by_state["T5"]["synthetic"])
        self.assertEqual(by_state["T5"]["real_state"], "unavailable")
        self.assertEqual(by_state["F5"]["state"], "placeholder")

    def test_no_campaign_means_all_synthetic(self):
        """Every run-data id is synthetic; a method figure needing no input stays real."""
        index, code = self.render([])
        self.assertEqual(code, 0)
        self.assertEqual(index["mode"], "mixed")
        for item in index["figures"]:
            entry = figures_plan.by_id(item["register_id"])
            real = entry.kind == "method" and entry.constants is None
            self.assertEqual(item["synthetic"], not real, item["register_id"])


if __name__ == "__main__":
    unittest.main()
