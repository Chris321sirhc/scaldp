"""Thesis exports must ignore machine font defaults and omit dated metadata."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx

HAVE_MPL = all(importlib.util.find_spec(n) for n in ("numpy", "matplotlib"))


@unittest.skipUnless(HAVE_MPL, "needs the analysis extra")
class DeterministicExportTests(unittest.TestCase):
    def test_method_and_published_bytes_ignore_ambient_font(self):
        import matplotlib as mpl
        from PIL import Image
        from scaldp.reporting.thesis import method_figures as mf
        from scaldp.reporting.thesis import published_figures as pf

        with tempfile.TemporaryDirectory() as tmp, mpl.rc_context():
            root = Path(tmp)
            constants = fx.write_constants(root / "constants.json")
            record = json.loads(constants.read_text())
            scope = fx.write_results_scope(root / "scope")
            for label, family in (("first", "serif"), ("second", "monospace")):
                mpl.rcParams["font.family"] = family
                mf.render("F15", record, root / label)
                # Change the default again so each renderer must pin its own font.
                mpl.rcParams["font.family"] = family
                pf.render("F19", pf.PublishedResults(scope), root / label)
            for ident in ("F15", "F19"):
                for suffix in ("png", "pdf"):
                    name = f"{ident}.{suffix}"
                    first = (root / "first" / name).read_bytes()
                    second = (root / "second" / name).read_bytes()
                    self.assertEqual(first, second, name)
                    if suffix == "pdf":
                        self.assertNotIn(b"/CreationDate", first)
                        self.assertNotIn(b"/ModDate", first)
                    else:
                        with Image.open(root / "first" / name) as image:
                            self.assertNotIn("Creation Time", image.info)
                            self.assertNotIn("date:create", image.info)
