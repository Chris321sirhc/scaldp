"""Render tests: placeholders for missing slots, sidecar overrides, chart markup."""

from __future__ import annotations

import json
import copy
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml  # noqa: E402

import fixtures as fx  # noqa: E402
from scripts.brief.render import draft_tldr, dots_chart, main as render_main, _dot_value  # noqa: E402


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        temp = Path(cls._tmp.name)
        fx.build_brief_data(temp)
        cls.data = json.loads((temp / "brief-data.json").read_text())
        cls.temp = temp

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def render(self, sidecar=None):
        out = self.temp / f"out-{len(list(self.temp.iterdir()))}"
        args = [str(self.temp / "brief-data.json"), "--out", str(out)]
        if sidecar is not None:
            sc = self.temp / "sidecar.yaml"
            sc.write_text(yaml.safe_dump(sidecar))
            args += ["--sidecar", str(sc)]

        def fake_transcode(_source, webm):
            webm.write_bytes(b"fake webm")

        with patch("scripts.brief.render._transcode_webm", side_effect=fake_transcode):
            rc = render_main(args)
        self.assertEqual(rc, 0)
        return (out / "index.html").read_text()

    def test_missing_slots_render_as_placeholders(self):
        page = self.render()
        self.assertIn("PLACEHOLDER: hero sentence.", page)
        self.assertIn("PLACEHOLDER: problem lead.", page)
        self.assertNotIn("{{", page)

    def test_sidecar_slots_are_escaped(self):
        page = self.render(
            {
                "hero": {"sentence": "KD <wins> & leads"},
                "sections": {"problem": "The <question>"},
            }
        )
        self.assertIn("KD &lt;wins&gt; &amp; leads", page)
        self.assertIn("The &lt;question&gt;", page)
        self.assertNotIn("PLACEHOLDER: hero sentence.", page)
        self.assertNotIn("<wins>", page)

    def test_sidecar_bold_is_rendered_after_escaping(self):
        page = self.render(
            {
                "sections": {
                    "experts_points": [
                        "A **bold point** with <script>alert(1)</script>"
                    ],
                    "supports": ["A **supported** claim"],
                }
            }
        )
        self.assertIn(
            "A <b>bold point</b> with &lt;script&gt;alert(1)&lt;/script&gt;", page
        )
        self.assertIn("A <b>supported</b> claim", page)
        self.assertNotIn("**bold point**", page)
        self.assertNotIn("<script>alert(1)</script>", page)

    def test_return_bands_use_the_chart_x_scale(self):
        page = self.render()
        band = re.search(r'<path d="([^"]+)" class="band-ct"', page).group(1)
        line = re.search(r'<path d="([^"]+)" class="ln-ct draw"', page).group(1)
        self.assertEqual(
            re.match(r"M([0-9.]+),", band).group(1),
            re.match(r"M([0-9.]+),", line).group(1),
        )

    def test_cpe_chart_and_tldr_use_spawn_excluded_values(self):
        data = copy.deepcopy(self.data)
        experts = data["experts"]
        accent, plain = "kd0.01", "control"
        ode_cells = [
            cell for name, cell in experts["cells"].items() if name.startswith("ode/")
        ]
        for cell in ode_cells:
            for key, value in ((accent, 0.31), (plain, 0.21)):
                cell["arms"][key]["defined"]["cpe"]["mean"] = 9.0
                cell["arms"][key]["excl"]["cpe"]["mean"] = value
            reference = cell["experts"][experts["reference_expert"]]
            reference["command_progress_efficiency_mean"] = 9.0
            reference["command_progress_efficiency_excl_spawn"] = 0.45

        spec = next(
            spec
            for spec in experts["groups"]
            if f"ode/{spec['key']}" in experts["cells"]
        )
        self.assertEqual(
            _dot_value(
                experts["cells"][f"ode/{spec['key']}"],
                accent,
                "cpe",
                "ode",
                spec,
                experts["reference_expert"],
                "mean",
            ),
            0.31,
        )
        chart = dots_chart(data, "ode", "cpe", accent, plain)
        self.assertIn("<title>expert: 0.45</title>", chart)
        tldr = " ".join(draft_tldr(data))
        self.assertIn("0.21 vs 0.31, expert 0.45", tldr)

    def test_charts_are_inline_svg(self):
        page = self.render()
        self.assertIn('class="ln-kd draw"', page)
        self.assertIn('class="eta-kd"', page)
        self.assertIn("0.5 solving rule", page)
        self.assertIn("clamp bound 1.25", page)

    def test_real_approach_diagram_keeps_arrowhead_style(self):
        page = self.render()
        self.assertIn("PPO expert · stairs", page)
        self.assertIn("Go2 mixed grid", page)
        self.assertIn("svg .ahp{fill:var(--faint)}", page)

    def test_video_sources_put_vp9_webm_before_mp4(self):
        page = self.render()
        webm = page.index(
            '<source src="assets/clips/alpha-row0-control.webm" type="video/webm">'
        )
        mp4 = page.index(
            '<source src="assets/clips/alpha-row0-control.mp4" type="video/mp4">'
        )
        self.assertLess(webm, mp4)

    def test_lightbox_and_magnify_controls_are_in_template_and_hidden_in_print(self):
        page = self.render()
        self.assertIn('id="lb" role="dialog"', page)
        self.assertIn("className='mag'", page)
        self.assertIn(".vw .mag,.lb,.tbar{display:none!important}", page)

    def test_topics_bar_has_section_links_and_theme_toggle(self):
        page = self.render()
        self.assertIn('class="tbar"', page)
        self.assertIn('id="tnav"', page)
        self.assertIn('id="ttheme"', page)
        self.assertIn("section[id]", page)

    def test_single_file_package_inlines_media_and_zip_keeps_bundle(self):
        from scripts.brief.package import package
        import zipfile

        out = self.temp / "package-fixture"
        assets = out / "assets" / "clips"
        assets.mkdir(parents=True)
        (assets / "clip.webm").write_bytes(b"webm bytes")
        (assets / "clip.mp4").write_bytes(b"mp4 bytes")
        (assets / "clip.jpg").write_bytes(b"poster bytes")
        (out / "index.html").write_text(
            '<video poster="assets/clips/clip.jpg">'
            '<source src="assets/clips/clip.webm" type="video/webm">'
            '<source src="assets/clips/clip.mp4" type="video/mp4"></video>'
        )

        single, archive = package(out)
        page = single.read_text()
        self.assertNotIn("assets/", page)
        self.assertNotIn("video/mp4", page)
        self.assertIn("data:video/webm;base64,d2VibSBieXRlcw==", page)
        self.assertIn("data:image/jpeg;base64,cG9zdGVyIGJ5dGVz", page)
        with zipfile.ZipFile(archive) as zf:
            self.assertEqual(
                set(zf.namelist()),
                {
                    "index.html",
                    "assets/clips/clip.webm",
                    "assets/clips/clip.mp4",
                    "assets/clips/clip.jpg",
                },
            )

    def test_tldr_draft_items_present(self):
        page = self.render()
        self.assertIn('<ol class="tldr">', page)
        self.assertIn("ODE)", page)


if __name__ == "__main__":
    unittest.main()
