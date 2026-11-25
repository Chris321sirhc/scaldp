"""N-arm figures, comparisons, raw-row ceilings and clip suggestions."""

import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures as fx
from scripts.brief.extract import (
    build_ceiling,
    build_experts,
    group_experts,
    group_ppo,
    group_students,
    load_stratified_records,
)
from scripts.brief.render import arm_styles, draft_tldr, render, main as render_main


class MultiArmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.path = fx.build_four_arm_data(cls.root)
        cls.data = json.loads(cls.path.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ramp_order_is_numeric_and_shared(self):
        styles = arm_styles(self.data)
        self.assertEqual(
            [a["key"] for a in styles], ["control", "kd0.005", "kd0.01", "kd0.02"]
        )
        self.assertEqual(styles[0]["color"], "var(--ct)")
        self.assertEqual(len({a["color"] for a in styles}), 4)
        shuffled = copy.deepcopy(self.data)
        shuffled["training"]["arms"] = dict(
            reversed(list(shuffled["training"]["arms"].items()))
        )
        self.assertEqual(arm_styles(shuffled), styles)

    def test_every_chart_has_all_four_arms(self):
        page = render(self.data, {})
        figures = re.findall(r"<svg\b.*?</svg>", page, re.DOTALL)
        charts = [
            f for f in figures if re.match(r'<svg[^>]*class="chart(?: wide)?"', f)
        ]
        self.assertEqual(len(charts), 9)  # return/family/fraction/CPE × ODE/SDE + eta
        for chart in charts:
            for key in ("control", "kd0.005", "kd0.01", "kd0.02"):
                self.assertIn(f'data-arm="{key}"', chart)
            self.assertNotIn('class="db"', chart)
        for key in ("kd0.005", "kd0.01", "kd0.02"):
            self.assertIn(f"ODE KD λ {key[2:]}", page)
            self.assertIn(f"SDE KD λ {key[2:]}", page)
        self.assertIn("expert:", page)

    def test_tldr_compares_each_arm_and_sampler_to_control(self):
        items = draft_tldr(self.data)
        self.assertEqual(len(items), 6)
        for lam, delta in (("0.005", "+0.5"), ("0.01", "+1.0"), ("0.02", "+2.0")):
            for sampler in ("ODE", "SDE"):
                item = next(x for x in items if f"KD λ {lam} ({sampler})" in x)
                self.assertIn(f"({delta})", item)
                self.assertIn("vs control", item)
        self.assertNotIn("no gain", " ".join(items))

    def test_ceiling_uses_raw_rows_while_rough_chart_stays_pooled(self):
        ex = self.data["experts"]
        self.assertIn("ode/rough/all", ex["cells"])
        self.assertNotIn("ode/rough/3", ex["cells"])
        for sampler in ("ode", "sde"):
            ceiling = ex["ceiling"][sampler]
            self.assertEqual(ceiling["alpha"]["expert"]["row"], 0)
            self.assertEqual(ceiling["rough"]["expert"]["row"], 3)
            self.assertEqual(ceiling["alpha"]["control"]["row"], 0)
            self.assertEqual(ceiling["alpha"]["kd0.005"]["row"], 0)
            self.assertEqual(ceiling["alpha"]["kd0.01"]["row"], 3)
            self.assertEqual(ceiling["alpha"]["kd0.02"]["row"], 3)

    def test_clip_suggestions_use_next_evaluated_row_and_deduplicate(self):
        tiles = self.data["experts"]["suggested_clips"]
        self.assertEqual(
            {(t["family"], t["row"]) for t in tiles},
            {("alpha", 0), ("alpha", 3), ("rough", 0), ("rough", 3)},
        )
        self.assertEqual(len(tiles), 4)
        alpha3 = next(t for t in tiles if t["family"] == "alpha" and t["row"] == 3)
        self.assertIn(
            {"sampler": "ode", "policy": "expert", "reason": "one past"},
            alpha3["reasons"],
        )
        self.assertEqual(alpha3["clip"], "alpha:3:<clip-dir>")
        self.assertTrue(all(t["row"] <= 3 for t in tiles))

    def test_spawn_and_fall_rule_cannot_create_a_false_ceiling(self):
        records = load_stratified_records(self.root / "eval")
        expert = next(r for r in records.values() if r["policy"] != "student")
        expert["routed_stratified_v2/row_0/episodes_detail"]["length"][:2] = [1, 2]
        expert["routed_stratified_v2/row_3/episodes_detail"]["fell"][:2] = [1, 1]
        expert["routed_stratified_v2/row_3/episodes_detail"]["command_progress"][:2] = [
            80,
            80,
        ]
        ceiling, _ = build_ceiling(
            group_students(records),
            group_experts(records),
            ["alpha", "rough"],
            [0, 3],
            0.5,
            0.2,
            2,
            1e-3,
        )
        self.assertIsNone(ceiling["ode"]["alpha"]["expert"]["row"])
        self.assertIsNone(ceiling["ode"]["alpha"]["expert"]["solving"]["0"])
        self.assertIs(ceiling["ode"]["alpha"]["expert"]["solving"]["3"], False)

    def test_render_cli_produces_four_arm_page(self):
        out = self.root / "rendered"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(render_main([str(self.path), "--out", str(out)]), 0)
        self.assertIn('data-arm="kd0.02"', (out / "index.html").read_text())


class PpoArmTests(unittest.TestCase):
    """The single-PPO arm: its own grouping and arm, never an expert (fix round, brief CQ)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.eval_dir = Path(cls.tmp.name) / "eval"
        cls.eval_dir.mkdir()
        fx.ppo_stratified(cls.eval_dir, seed=0, alpha_cpe=0.6)
        fx.ppo_stratified(cls.eval_dir, seed=1, alpha_cpe=0.4)
        fx.expert_stratified(cls.eval_dir, "unclipped", cpe=0.7)
        fx.student_stratified(
            cls.eval_dir,
            "student-0",
            sampler="ode",
            lam=0.0,
            seed=0,
            returns={0: {"alpha": 60, "beta": 30}, 3: {"alpha": 55, "beta": 28}},
        )
        cls.records = load_stratified_records(cls.eval_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_group_experts_never_folds_ppo_records(self):
        self.assertEqual(sorted(group_experts(self.records)), ["unclipped"])
        self.assertEqual(sorted(group_ppo(self.records)), ["s0", "s1"])
        self.assertEqual(sorted(group_students(self.records)), ["control"])

    def test_ppo_is_its_own_arm_with_seed_spread(self):
        data = build_experts(
            self.eval_dir, ["alpha", "beta"], {}, 0.5, 0.2, 2, 1e-3, {}, None
        )
        self.assertIn("ppo", data["arms"])
        self.assertEqual(data["arms"]["ppo"]["label"], "PPO (single policy)")
        cell = data["cells"]["ode/alpha/0"]
        self.assertIn("ppo", cell["arms"])
        spread = cell["arms"]["ppo"]["defined"]["cpe"]
        self.assertEqual(spread["per_seed"], [0.6, 0.4])
        self.assertAlmostEqual(spread["mean"], 0.5)
        self.assertNotIn("ppo", data["experts"])
        control = cell["arms"]["control"]["defined"]["cpe"]
        self.assertEqual(
            control["per_seed"], [0.6]
        )  # the student arm pools its own way

    def test_ppo_enters_the_ceiling(self):
        ceiling, _ = build_ceiling(
            group_students(self.records),
            group_experts(self.records),
            ["alpha"],
            [0, 3],
            0.5,
            0.2,
            2,
            1e-3,
            ppo=group_ppo(self.records),
        )
        self.assertEqual(ceiling["ode"]["alpha"]["ppo"]["row"], 3)
        without, _ = build_ceiling(
            group_students(self.records),
            group_experts(self.records),
            ["alpha"],
            [0, 3],
            0.5,
            0.2,
            2,
            1e-3,
        )
        self.assertNotIn("ppo", without["ode"]["alpha"])

    def test_arm_styles_orders_ppo_after_the_kd_ladder(self):
        styles = arm_styles(
            {
                "experts": {
                    "arms": {
                        "ppo": {"label": "PPO (single policy)"},
                        "kd0.01": {"label": "KD", "lambda": 0.01},
                        "control": {"label": "control", "lambda": 0.0},
                    }
                }
            }
        )
        self.assertEqual([a["key"] for a in styles], ["control", "kd0.01", "ppo"])
        ppo = next(a for a in styles if a["key"] == "ppo")
        self.assertFalse(ppo["control"])


if __name__ == "__main__":
    unittest.main()
