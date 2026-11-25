"""Campaign training analyses F11/F12 and F10 on synthetic verified assets,
byte-stable PNG and SVG twins, and logged metric values."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx

FULL = all(importlib.util.find_spec(name) for name in ("numpy", "matplotlib", "yaml"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(FULL, "needs the analysis extra (numpy, matplotlib)")
class TrainingFigureTests(unittest.TestCase):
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
            fx.write_slurm_log(self.campaign, 21 + seed)
            fx.write_run(
                runs,
                fx.run_name(seed, 27 + seed),
                seed=seed,
                rows=fx.metrics_rows(kd=True),
                identity={"cell": "kd2", "kd_lambda": 0.01},
            )
            fx.write_slurm_log(self.campaign, 27 + seed)

    def render(self, name: str):
        from scaldp.reporting.thesis import render_all

        out = self.root / name
        index, code = render_all.render(
            render_all.Inputs(
                campaigns=[self.campaign], out=out, cut="all", config_root=fx.ROOT
            )
        )
        return out, {item["register_id"]: item for item in index["figures"]}, code

    def test_training_figures_render_with_svg_twins(self):
        _out, figures, _code = self.render("a")
        for register_id in ("F11", "F12"):
            item = figures[register_id]
            self.assertEqual(
                item["state"], "rendered", (register_id, item.get("reason"))
            )
            media = sorted(a["media"] for a in item["artifacts"])
            self.assertEqual(media, ["csv", "json", "png", "svg"], register_id)
            self.assertEqual(len(item["runs"]), 6)

    def test_rerun_is_byte_identical_for_png_and_svg(self):
        first, figures_a, _ = self.render("a")
        second, figures_b, _ = self.render("b")
        for register_id in ("F11", "F12"):
            for art_a, art_b in zip(
                figures_a[register_id]["artifacts"], figures_b[register_id]["artifacts"]
            ):
                if art_a["media"] in ("png", "svg"):
                    self.assertEqual(
                        _sha(first / art_a["relative_path"]),
                        _sha(second / art_b["relative_path"]),
                        art_a["relative_path"],
                    )

    def test_kd_cells_add_guided_kd_panels_zero_cells_do_not(self):
        out, figures, _ = self.render("a")
        table = next(a for a in figures["F11"]["artifacts"] if a["media"] == "csv")
        rows = list(csv.DictReader((out / table["relative_path"]).open()))
        kd = {row["group"] for row in rows if row["key"] == "trudi/guided_kd/loss"}
        self.assertEqual(kd, {"G-KD 0.01"})

    def test_reward_terms_keep_logged_values(self):
        out, figures, _ = self.render("a")
        table = next(a for a in figures["F12"]["artifacts"] if a["media"] == "csv")
        rows = list(csv.DictReader((out / table["relative_path"]).open()))
        last = [
            row
            for row in rows
            if row["key"] == "Episode_Reward/action_rate_l2"
            and row["label"] == "G-0 s0"
        ][-1]
        self.assertAlmostEqual(float(last["value"]), -0.06)


@unittest.skipUnless(FULL, "needs the analysis extra (numpy, matplotlib)")
class GridCurveTests(unittest.TestCase):
    def _cell(self, transitions, row, mean):
        return {
            "transitions": transitions,
            "condition": "mixed",
            "protocol": "mixed_grid_v1",
            "observation_profile": "depth",
            "declared_rows": [0, 3],
            "declared_row_weights": [0.5, 0.5],
            "row": row,
            "condition_fingerprint": "f" * 64,
            "metrics": {
                "task_return_v1": {
                    "unit": "native_reward",
                    "mean": mean,
                    "valid_count": 200,
                    "requested_count": 200,
                }
            },
        }

    def test_seed_iqm_points_and_refused_gap(self):
        from scaldp.analysis import registry
        from scaldp.analysis.analyses import managed_grid_curves
        from scaldp.analysis.analyses.base import AnalysisContext
        from scaldp.analysis.metrics import AdapterResult
        from scaldp.analysis.request import Options
        from scaldp.analysis.selector import RunRecord, SourceRef

        runs, prepared = [], {}
        for seed, (early, late) in enumerate(((1.0, 4.0), (2.0, 5.0), (3.0, None))):
            source = SourceRef(
                "grid", "managed_grid", "managed-grid", None, "m", {}, Path(".")
            )
            run = RunRecord(
                run_id=f"r{seed}",
                run_dir=Path("."),
                label=f"G-0 s{seed}",
                env_profile="go2_depth_velocity_v2",
                policy_profile="gaussian_reverse_base",
                state="terminal",
                task_id="t",
                sources=[source],
                raw={
                    "thesis_cell": {
                        "student": "gaussian",
                        "arm": "zero",
                        "lambda": 0.0,
                        "seed": seed,
                        "group": "G-0",
                        "label": f"G-0 s{seed}",
                    }
                },
            )
            result = AdapterResult(source_id="grid")
            result.typed_assets["managed_grid"] = {
                "cells": [
                    self._cell(15_000_000, 0, early),
                    self._cell(15_000_000, 3, early),
                    self._cell(150_000_000, 0, late),
                    self._cell(150_000_000, 3, late),
                ]
            }
            runs.append(run)
            prepared[run.run_id] = {"grid": result}
        ctx = AnalysisContext(
            spec=registry.get_spec("managed_grid_curves"),
            parameters={"condition": "mixed"},
            runs=runs,
            prepared=prepared,
            output_dir=Path("."),
            options=Options(),
            req_hash="h",
            generator={},
            helper_hashes={},
        )
        out = managed_grid_curves.run(ctx)
        rows = out.tables[0].csv_rows
        iqm = [
            r
            for r in rows
            if r["state"] == "seed_iqm" and r["metric"] == "task_return_v1"
        ]
        # Only 15M has all three seeds; seed-iqm/v1 of (1,2,3) weights 1/6,2/3,1/6 -> 2.0.
        self.assertEqual(
            [(r["transitions"], r["value"], r["n_seeds"]) for r in iqm],
            [(15_000_000, 2.0, 3)],
        )
        refused = [r for r in rows if r["state"] == "refused"]
        self.assertEqual(len(refused), 1)
        self.assertIn("null mean", refused[0]["reason"])
        self.assertEqual(sorted(f.ext for f in out.figures), ["png", "svg"])


if __name__ == "__main__":
    unittest.main()
