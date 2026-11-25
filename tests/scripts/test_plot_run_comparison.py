from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "plot_run_comparison.py"


class PlotRunComparisonTests(unittest.TestCase):
    def _module(self):
        spec = importlib.util.spec_from_file_location(
            "plot_run_comparison_under_test", SCRIPT
        )
        if spec is None or spec.loader is None:
            self.fail("could not load plot_run_comparison.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_unequal_series_are_loaded_in_transition_order_and_missing_metrics_are_skipped(
        self,
    ):
        module = self._module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "first-run"
            second = root / "second-run"
            first.mkdir()
            second.mkdir()

            (first / "evaluation_100.json").write_text(
                json.dumps({"transitions": 100, "return_mean": 10}), encoding="utf-8"
            )
            (first / "evaluation_20.json").write_text(
                json.dumps({"transitions": 20, "return_mean": 2}), encoding="utf-8"
            )
            (first / "evaluation_300.json").write_text(
                json.dumps({"transitions": 300, "fall_rate": 0.25}), encoding="utf-8"
            )
            (second / "evaluation_50.json").write_text(
                json.dumps({"transitions": 50, "return_mean": 5}), encoding="utf-8"
            )

            first_rows = module.load_series(first)
            second_rows = module.load_series(second)

            self.assertEqual([row["transitions"] for row in first_rows], [20, 100, 300])
            self.assertEqual([row["transitions"] for row in second_rows], [50])
            self.assertEqual(
                module.metric_points(first_rows, "return_mean"),
                ([0.00002, 0.0001], [2.0, 10.0]),
            )
            self.assertEqual(module.metric_points(second_rows, "fall_rate"), ([], []))

    def test_more_than_eight_runs_fail_and_palette_order_is_fixed(self):
        module = self._module()
        expected_palette = (
            "#2a78d6",
            "#eb6834",
            "#1baf7a",
            "#eda100",
            "#e87ba4",
            "#008300",
            "#4a3aa7",
            "#e34948",
        )

        self.assertEqual(module.PALETTE, expected_palette)
        self.assertEqual(module.validate_color_count(8), expected_palette)
        self.assertEqual(module.validate_color_count(3), expected_palette[:3])
        with self.assertRaisesRegex(ValueError, "at most 8"):
            module.validate_color_count(9)

    def test_label_uses_top_level_task_id_or_run_directory_name(self):
        module = self._module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            configured = root / "timestamped-run"
            fallback = root / "fallback-run"
            configured.mkdir()
            fallback.mkdir()
            (configured / "resolved_config.yaml").write_text(
                "task_id: Unitree-G1-Rough\nseed: 0\n", encoding="utf-8"
            )

            self.assertEqual(module.resolve_label(configured), "Unitree-G1-Rough")
            self.assertEqual(module.resolve_label(fallback), "fallback-run")


if __name__ == "__main__":
    unittest.main()
