"""Method figures from code constants (F15-F18): the plan checks and the render path.

The constants tests build the real record from the repo's code and configs, so they
need torch; the render tests use the toy fixture record and need matplotlib only.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx

HAVE_MPL = all(importlib.util.find_spec(n) for n in ("numpy", "matplotlib", "yaml"))
HAVE_TORCH = HAVE_MPL and importlib.util.find_spec("torch") is not None
ROOT = fx.ROOT


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(HAVE_TORCH, "needs torch and the analysis extra")
class ConstantsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scaldp.tooling import thesis_constants

        cls.tc = thesis_constants
        cls.record = thesis_constants.build(ROOT)

    def test_p1_check_v_recursion_and_kappa_floor(self):
        """P1 Check: V_r = kappa_r^2 V_{r-1} + d_r to 1e-12; kappa_r >= 0.8."""
        chain = self.record["trudi_chain"]
        self.assertEqual(self.tc.check(self.record), [])
        previous = 0.0
        for kappa, d, value in zip(chain["kappa"], chain["d"], chain["V"]):
            previous = kappa**2 * previous + d
            self.assertLessEqual(abs(value - previous), 1e-12)
            self.assertGreaterEqual(kappa, 0.8)

    def test_chain_is_the_canonical_schedule_at_init(self):
        from scaldp.policies.diffusion import CANONICAL_DT_SCHEDULE

        chain = self.record["trudi_chain"]
        self.assertTrue(chain["dt_factors_are_canonical"])
        self.assertEqual(chain["steps"], 8)
        self.assertEqual(chain["initial_std"], 2.5)
        self.assertEqual(chain["eta_bounds"], [1e-4, 0.2 * 2.5**2])
        self.assertFalse(chain["eta_clamp_active"])
        # friction 1 at init: eta per sampler step is dt_base * factor, the schedule.
        for eta, dt in zip(chain["eta_by_code_step"], CANONICAL_DT_SCHEDULE):
            self.assertTrue(math.isclose(eta, dt, rel_tol=1e-6), (eta, dt))
        # The corruption chain runs clean -> noisy, so it is the sampler order reversed.
        self.assertEqual(chain["eta"], chain["eta_by_code_step"][::-1])

    def test_p2_check_box_edges_rederive_with_the_campaign_checker(self):
        """P2 Check: scripts/check_go2_action_boxes.py rederives the drawn edges exactly."""
        import importlib.util as util

        spec = util.spec_from_file_location(
            "check_go2_action_boxes", ROOT / "scripts/check_go2_action_boxes.py"
        )
        checker = util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        box = self.record["action_box"]
        source = json.loads((ROOT / box["record"]).read_text())
        checker.check_record(ROOT, source)  # raises unless the box rederives
        self.assertEqual(box["b"], source["action_bounds"]["b"])
        self.assertEqual(box["c"], source["action_bounds"]["c"])
        for lo, hi, b, c in zip(box["lower"], box["upper"], box["b"], box["c"]):
            self.assertEqual(((lo + hi) / 2, (hi - lo) / 2), (b, c))
        self.assertEqual(len(box["measurements"]), 8)
        self.assertEqual(box["families"], ["stairs", "slopes", "rough", "waves"])
        self.assertEqual(box["delta"], 0.02)
        self.assertFalse(any(any(sides) for sides in box["cap_binds"]))

    def test_p3_check_extents_match_the_config_numbers(self):
        """P3 Check: scan grids give the contract's ray counts; the camera pose meets
        the ground where Ch4 says (0.5-2.1 m, within 0.1 m) and inside the far clamp."""
        block = self.record["observation_footprints"]
        contract = block["contract"]
        self.assertEqual(contract["teacher_kind"], "fwdscan_actor")
        self.assertEqual(block["teacher_scan"]["rays"], 341)
        self.assertEqual(
            contract["teacher_observation_dim"] - contract["actor_observation_dim"], 341
        )
        self.assertEqual(block["critic_scan"]["rays"], contract["forward_scan_rays"])
        self.assertEqual(block["critic_scan"]["rays"], 961)
        self.assertEqual(block["teacher_scan"]["x"], [-0.8, 2.2])
        self.assertEqual(block["teacher_scan"]["y"], [-0.5, 0.5])
        self.assertEqual(block["critic_scan"]["y"], [-1.5, 1.5])
        camera = block["camera"]
        self.assertEqual(camera["mount"], [0.35, 0.0, 0.1])
        self.assertEqual(camera["fovy_deg"], 58.0)
        near, far = camera["ground_x"]
        self.assertLessEqual(abs(near - 0.5), 0.1)
        self.assertLessEqual(abs(far - 2.1), 0.1)
        self.assertLess(max(camera["ray_lengths"]), camera["near_far_m"][1])
        # The trapezoid is symmetric about the body axis.
        ys = sorted(round(y, 9) for _, y in camera["corners"])
        self.assertEqual(ys, sorted(-y for y in ys))

    def test_base_height_is_an_explicit_recorded_input(self):
        low = self.tc.build(ROOT, base_height=0.25)["observation_footprints"]["camera"]
        self.assertEqual(low["base_height"], 0.25)
        here = self.record["observation_footprints"]["camera"]
        self.assertEqual(here["base_height"], 0.32)
        self.assertIn(
            "go2_constants.py",
            self.record["observation_footprints"]["base_height_source"],
        )
        self.assertLess(low["ground_x"][1], here["ground_x"][1])

    def test_check_catches_a_broken_record(self):
        broken = copy.deepcopy(self.record)
        broken["trudi_chain"]["V"][3] += 1e-9
        broken["trudi_chain"]["kappa"][0] = 0.79
        broken["action_box"]["upper"][2] += 1e-9
        broken["observation_footprints"]["teacher_scan"]["rays"] = 340
        broken["observation_footprints"]["camera"]["ground_x"][1] = 2.5
        failures = self.tc.check(broken)
        self.assertTrue(any("V" in item for item in failures), failures)
        self.assertTrue(any("< 0.8" in item for item in failures), failures)
        self.assertTrue(any("FL_calf_joint" in item for item in failures), failures)
        self.assertTrue(any("teacher scan" in item for item in failures), failures)
        self.assertTrue(
            any("camera ground edge" in item for item in failures), failures
        )

    def test_sources_name_real_files_by_hash(self):
        paths = [source["path"] for source in self.record["sources"]]
        self.assertEqual(paths[0], self.tc.DEFAULT_CONFIG)
        self.assertIn("configs/trudi/shared.yaml", paths)
        for source in self.record["sources"]:
            self.assertEqual(_sha(ROOT / source["path"]), source["sha256"])

    def test_cli_writes_the_record_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "constants.json"
            self.assertEqual(self.tc.main(["--out", str(out)]), 0)
            written = json.loads(out.read_text())
            self.assertEqual(written["schema_version"], "thesis-constants/v1")
            self.assertEqual(written["trudi_chain"], self.record["trudi_chain"])


@unittest.skipUnless(HAVE_MPL, "needs the analysis extra (numpy, matplotlib)")
class ModeAveragingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scaldp.reporting.thesis import method_figures

        cls.mf = method_figures
        cls.toy = method_figures.mode_averaging_toy()

    def test_p4_check_mse_fit_is_the_conditional_mean(self):
        """P4 Check: the MSE fit equals E[a | s] within sampling error (|z| <= 3)."""
        self.assertLessEqual(self.toy["max_z"], self.mf.TOY["check_z"])
        self.assertEqual(len(self.toy["z"]), 39)

    def test_schedule_has_the_trudi_form(self):
        chain = self.mf.toy_schedule()
        v = self.mf.TOY["prior_variance"]
        for eta, kappa, d in zip(chain["eta"], chain["kappa"], chain["d"]):
            self.assertAlmostEqual(kappa, 1.0 - eta / v, places=12)
            self.assertAlmostEqual(d, 2.0 * eta, places=12)
            self.assertGreater(eta, 0.0)
            self.assertLess(eta, v)
        self.assertEqual(len(chain["kappa"]), 8)
        self.assertAlmostEqual(chain["K"][-1], self.mf.TOY["final_signal"], places=12)

    def test_diffusion_keeps_both_modes_where_the_gaussian_does_not(self):
        import numpy as np

        centre = self.toy["centre"]
        mean = float(np.interp(0.0, self.toy["grid"], self.toy["fit"]))
        between = float(np.mean(np.abs(centre - mean) < 0.25))
        self.assertLess(between, 0.05)
        upper = float(np.mean(centre > mean))
        self.assertTrue(0.4 < upper < 0.6, upper)
        # The Gaussian policy puts about a third of its mass in that same window.
        from math import erf, sqrt

        gaussian = erf(0.25 / (self.toy["sigma"] * sqrt(2)))
        self.assertGreater(gaussian, 0.3)

    def test_toy_is_deterministic(self):
        again = self.mf.mode_averaging_toy()
        self.assertEqual(again["max_z"], self.toy["max_z"])
        self.assertEqual(list(again["centre"]), list(self.toy["centre"]))


@unittest.skipUnless(HAVE_MPL, "needs the analysis extra (numpy, matplotlib)")
class RenderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.constants = fx.write_constants(self.root / "constants.json")

    def render(self, out: str, **kwargs):
        from scaldp.reporting.thesis import figures_plan, render_all

        method = frozenset(
            e.register_id for e in figures_plan.PLAN if e.kind == "method"
        )
        inputs = render_all.Inputs(
            campaigns=[], out=self.root / out, synthetic=True, only=method, **kwargs
        )
        index, code = render_all.render(inputs)
        return {item["register_id"]: item for item in index["figures"]}, code

    def test_method_ids_render_real_from_the_constants(self):
        figures, code = self.render("out", constants=self.constants)
        self.assertEqual(code, 0)
        for register_id, item in figures.items():
            self.assertEqual(item["state"], "rendered", register_id)
            self.assertFalse(item["synthetic"], register_id)
            self.assertEqual(
                sorted(item["by_id"]),
                [f"by-id/{register_id}.pdf", f"by-id/{register_id}.png"],
            )
            png = self.root / "out" / f"by-id/{register_id}.png"
            from tests.thesis_figures.test_placeholders import png_description

            self.assertIsNone(png_description(png), register_id)
        f15 = figures["F15"]
        self.assertEqual(f15["inputs"][0]["sha256"], _sha(self.constants))
        csv_rows = (
            (self.root / "out/generated/F15/F15-data.csv").read_text().splitlines()
        )
        self.assertEqual(csv_rows[0], "r,eta,kappa,d,K,V")
        self.assertEqual(len(csv_rows), 9)

    def test_f16_data_rows_carry_the_drawn_box_edges(self):
        self.render("out", constants=self.constants)
        rows = (self.root / "out/generated/F16/F16-data.csv").read_text().splitlines()
        self.assertEqual(rows[0], "joint,family,condition,p1,p99")
        self.assertIn("FL_thigh_joint,box,,-1.84,2.64", rows)
        self.assertEqual(len(rows), 1 + 2 * 2 + 2)

    def test_f17_data_rows_carry_the_drawn_extents(self):
        self.render("out", constants=self.constants)
        rows = (self.root / "out/generated/F17/F17-data.csv").read_text().splitlines()
        self.assertEqual(rows[0], "region,x_min,x_max,y_min,y_max,rays")
        self.assertIn("teacher_scan,-0.8,2.2,-0.5,0.5,341", rows)
        self.assertIn("critic_scan,-0.8,2.2,-1.5,1.5,961", rows)

    def test_f18_renders_real_with_no_input_at_all(self):
        from scaldp.reporting.thesis import render_all

        index, code = render_all.render(
            render_all.Inputs(
                campaigns=[],
                out=self.root / "toy",
                synthetic=True,
                only=frozenset({"F18"}),
            )
        )
        item = index["figures"][0]
        self.assertEqual(
            (item["state"], item["synthetic"], code), ("rendered", False, 0)
        )
        self.assertEqual(item["inputs"], [])
        rows = (self.root / "toy/generated/F18/F18-data.csv").read_text().splitlines()
        self.assertEqual(
            rows[0], "s,conditional_mean,mse_fit,mse_se,abs_z,gaussian_sigma"
        )

    def test_without_constants_the_id_says_how_to_get_them(self):
        from scaldp.reporting.thesis import render_all

        index, code = render_all.render(
            render_all.Inputs(
                campaigns=[],
                out=self.root / "none",
                synthetic=True,
                only=frozenset({"F15"}),
            )
        )
        item = index["figures"][0]
        self.assertEqual(item["state"], "placeholder")
        self.assertTrue(item["synthetic"])
        self.assertIn("--constants", item["real_reason"])
        self.assertEqual(code, 0)

    def test_renders_are_byte_identical(self):
        self.render("a", constants=self.constants)
        self.render("b", constants=self.constants)
        for name in [f"F{n}.{ext}" for n in (15, 16, 17, 18) for ext in ("png", "pdf")]:
            self.assertEqual(
                _sha(self.root / "a/by-id" / name), _sha(self.root / "b/by-id" / name)
            )


if __name__ == "__main__":
    unittest.main()
