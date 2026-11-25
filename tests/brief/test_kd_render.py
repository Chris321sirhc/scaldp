"""Render tests for the kd_influence pieces: the table and the share-vs-λ chart."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures as fx  # noqa: E402
from scripts.brief.render import kd_influence_table, kd_share_lambda_chart  # noqa: E402


class KdRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        temp = Path(cls._tmp.name)
        fx.build_brief_data(temp)
        cls.data = json.loads((temp / "brief-data.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_table_measure_key_value_per_arm(self):
        html = kd_influence_table(self.data)
        self.assertIn("<code>guided_kd/grad/kd_share_postclip</code>", html)
        # kd arm: median 0.2 over rows 0.1/0.2/0.3, sd over seeds 0.1/0.2 = 0.1... per seed median 0.2 both
        self.assertIn('<td class="n">0.20 ± 0.00', html)
        self.assertIn("(pred 0.20 at λ 0.01)", html)
        # control column: kd rows are empty, eta row has the control value (n=1, no ±)
        self.assertIn("<code>eta_bound/eta_max</code>", html)
        self.assertIn('<td class="n">0.50</td>', html)
        # teacher-action distance rows: final per arm, ratio to control
        self.assertIn('<td class="n">0.025</td>', html)  # kd final, mean of 0.02/0.03
        self.assertIn('<td class="n">0.070</td>', html)  # control final
        self.assertIn(
            '<td class="n">0.29</td>', html
        )  # ratio, seed 0 only (control has one seed): 0.02/0.07
        # one column per arm, labelled
        self.assertIn("KD λ 0.01", html)
        self.assertIn("control λ 0", html)

    def test_chart_points_and_prediction_line(self):
        svg = kd_share_lambda_chart(self.data)
        self.assertIn('class="pt-kd"', svg)
        self.assertIn("k·λ prediction", svg)
        # the prediction line starts at the origin
        self.assertIn('class="thr"', svg)
        self.assertIn("<title>KD λ 0.01: 0.200 ± 0.000, predicted 0.200</title>", svg)

    def test_empty_without_kd_influence(self):
        data = json.loads(json.dumps(self.data))
        del data["training"]["kd_influence"]
        self.assertEqual(kd_influence_table(data), "")
        self.assertEqual(kd_share_lambda_chart(data), "")


if __name__ == "__main__":
    unittest.main()
