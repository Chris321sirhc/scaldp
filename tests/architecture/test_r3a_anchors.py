"""Each R3a resource anchor retains its robot path under the configured native root."""

import os
from pathlib import Path
import unittest


class R3aAnchors(unittest.TestCase):
    def test_g1_xml(self):
        from scaldp.actions.bounds import _G1_XML

        root = Path(__file__).resolve().parents[2]
        self.assertEqual(
            _G1_XML,
            Path(os.environ.get("SCALDP_NATIVE_ROOT", root / "unitree_rl_mjlab"))
            / "src/assets/robots/unitree_g1/xmls/g1.xml",
        )

    def test_go2_xml(self):
        from scaldp.actions.bounds import _GO2_XML

        root = Path(__file__).resolve().parents[2]
        self.assertEqual(
            _GO2_XML,
            Path(os.environ.get("SCALDP_NATIVE_ROOT", root / "unitree_rl_mjlab"))
            / "src/assets/robots/unitree_go2/xmls/go2.xml",
        )
