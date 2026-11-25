"""Print rules and observed-window semantics for the thesis tables."""

import csv
import re
from pathlib import Path
import tempfile
import unittest

from scaldp.reporting.thesis import table_layouts as tl, published_figures as pf
from tests.thesis_figures import fixtures as fx


class FormattingTests(unittest.TestCase):
    def test_exact_short_lambdas(self):
        self.assertEqual(
            [
                tl.decimal(x)
                for x in ("0.0", "0.005", "0.01", "0.02", "0.1", "1.0", "10.0")
            ],
            ["0", "0.005", "0.01", "0.02", "0.1", "1", "10"],
        )

    def test_ci_rounding_missing_and_signed_small_bound(self):
        self.assertEqual(
            tl.interval(dict(estimate="2.236", ci95_low="-0.00432", ci95_high="3.952")),
            "2.2 [-0.0043, 4.0]",
        )
        self.assertEqual(
            tl.interval(dict(estimate="0", ci95_low="", ci95_high="1")), tl.MISSING
        )
        self.assertEqual(tl.integer("3"), "3")

    def test_t1_has_choice_and_seed_bootstrap_caption(self):
        row = dict(
            student="trudi",
            arm="kd",
            **{"lambda": "0.005"},
            n="3",
            iqm="10.125",
            ci95_low="9.12",
            ci95_high="11.12",
            choice="DH",
        )
        text = tl.latex("T1", [row])
        self.assertIn("10.1 [9.1, 11.1]", text)
        self.assertIn("95\\% seed-bootstrap CI", text)
        self.assertIn("DH", text)
        self.assertNotIn("resizebox", text)
        self.assertIn("endhead", text)
        self.assertIn("em dash", text)

    def test_seed_count_columns_drop_only_for_uniform_counts(self):
        t1_rows = [
            dict(
                student="gaussian",
                arm="kd",
                **{"lambda": weight},
                n=str(count),
                iqm="10",
                ci95_low="9",
                ci95_high="11",
                choice=choice,
            )
            for weight, count, choice in (("0.005", 3, "DH"), ("0.01", 3, "D"))
        ]
        t1 = tl.latex("T1", t1_rows)
        self.assertNotIn(" n &", t1)
        self.assertIn("3 seeds per cell", t1)
        self.assertIn("Gaussian Teacher loss: $\\lambda=0.005$", t1)
        self.assertIn("headline weight fixed before scoring", t1)
        self.assertIn("single-terrain runs trained with", t1)
        self.assertIn("used for every headline result", t1)
        self.assertIn("highest seed-level IQM", t1)
        self.assertIn("supporting evidence only", t1)

        t1_rows[1]["n"] = "2"
        t1_varied = tl.latex("T1", t1_rows)
        self.assertIn(" n &", t1_varied)
        self.assertNotIn("3 seeds per cell", t1_varied)

        t3_rows = [
            dict(
                contrast="Example contrast",
                weights="T 0.005; G 0.005",
                estimate="1",
                ci95_low="0",
                ci95_high="2",
                n_per_arm="3/3",
            ),
            dict(
                contrast="Example interaction",
                weights="T 0.005; G 0.005",
                estimate="1",
                ci95_low="0",
                ci95_high="2",
                n_per_arm="3/3/3/3",
            ),
        ]
        t3 = tl.latex("T3", t3_rows)
        self.assertNotIn("n/arm", t3)
        self.assertIn("3 seeds per cell", t3)
        t3_rows[1]["n_per_arm"] = "3/3/2/3"
        t3_varied = tl.latex("T3", t3_rows)
        self.assertIn("n/arm", t3_varied)
        self.assertNotIn("3 seeds per cell", t3_varied)

        from scaldp.reporting.thesis.protocol_table import protocol_rows

        root = fx.ROOT
        t5_rows, _ = protocol_rows(
            root / "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env",
            root / "eval/configs/suites/go2-depth-final-v1.yaml",
            root,
        )
        t5 = tl.latex("T5", t5_rows)
        self.assertNotIn("Seeds", t5)
        self.assertIn("3 seeds per cell", t5)
        varied = [dict(row) for row in t5_rows]
        varied[0]["seeds"] = "0 1"
        t5_varied = tl.latex("T5", varied)
        self.assertIn("Seeds", t5_varied)
        self.assertNotIn("3 seeds per cell", t5_varied)

    def test_t2_threshold_caption_rounds_to_one_decimal(self):
        row = dict(
            student="gaussian",
            arm="kd",
            **{"lambda": "0.005"},
            seed="0",
            censored="False",
            crossing_transitions="10000000",
            censored_at="",
            first_observed_transitions="10000000",
            last_observed_transitions="20000000",
            best_threshold_fraction="1.1",
            comparability_note="",
            threshold="40.57500567160432",
            early_window_crossing="False",
            runtime_mismatch_crossing="False",
        )
        text = tl.latex("T2", [row])
        self.assertIn("threshold 40.6", text)
        self.assertNotIn("40.57500567160432", text)

    def test_t3_t4_t5_layout_contracts(self):
        contrast = dict(
            contrast="TruDi KD − AM",
            weights="KD 0.005; AM 0.1",
            estimate="2.24",
            ci95_low="-0.0001",
            ci95_high="3.25",
            n_per_arm="3/3",
        )
        t3 = tl.latex("T3", [contrast], notes="Direction depends on AM weight.")
        self.assertIn("four independent arms", t3)
        self.assertIn("Direction depends on Teacher reward weight", t3)
        self.assertIn("2.2 [-0.0001, 3.2]", t3)
        point = dict(
            student="trudi",
            question="H1a.2 single-terrain",
            family="waves",
            disagreement="0.12345",
            estimate="1",
            ci95_low="0",
            ci95_high="2",
            panel_id="pinned_panel",
        )
        t4 = tl.latex("T4", [point])
        self.assertIn("Single-terrain", t4)
        self.assertIn("0.12", t4)
        from scaldp.reporting.thesis.protocol_table import protocol_rows

        root = fx.ROOT
        rows, _ = protocol_rows(
            root / "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env",
            root / "eval/configs/suites/go2-depth-final-v1.yaml",
            root,
        )
        t5 = tl.latex("T5", rows)
        self.assertIn("150", t5)
        self.assertNotIn("150.0", t5)
        self.assertIn("Declared protocol", t5)
        for text in (t3, t4, t5):
            self.assertNotIn("resizebox", text)
            self.assertIn("longtable", text)

    def test_all_printed_tables_use_content_arm_names(self):
        rows = [
            dict(
                student="trudi",
                arm=arm,
                **{"lambda": "0.005"},
                seed="0",
                n="3",
                iqm="1",
                estimate="1",
                ci95_low="0",
                ci95_high="2",
                choice="DH",
                censored="False",
                crossing_transitions="10000000",
                censored_at="",
                first_observed_transitions="10000000",
                last_observed_transitions="20000000",
                best_threshold_fraction="1.1",
                comparability_note="",
                threshold="10",
                contrast="TruDi KD − AM",
                weights="KD 0.005; AM 0.1",
                n_per_arm="3/3",
                question="H1a.2",
                family="waves",
                disagreement="0.1",
                panel_id="panel",
                seeds="0 1 2",
                total_transitions="150000000",
                checkpoint_interval_transitions="15000000",
                grid_points="10",
                eval_protocol="mixed_grid_v1",
                eval_rows="0 3 6 9",
                episodes_per_row="200",
                horizon_steps="1000",
                row_weights="equal",
            )
            for arm in ("zero", "kd", "am")
        ]
        originals = [dict(row) for row in rows]
        symbols = r"$\lambda_{KD}$, $\lambda_{AM}$, $\lambda_KD$, $\lambda_AM$"
        notes = "Guided distillation uses KD; action matching uses AM."
        self.assertEqual(tl._print_arm_names(symbols), symbols)
        self.assertIn(symbols, tl._longtable([symbols], [[symbols]], symbols, [0.8]))
        for table_id in ("T1", "T2", "T3", "T4", "T5"):
            with self.subTest(table=table_id):
                text = tl.latex(table_id, rows, notes=notes)
                # Lambda subscripts remain mathematical notation, not arm names.
                prose = re.sub(r"\\lambda_(?:\{(?:KD|AM)\}|KD|AM)", "lambda", text)
                self.assertNotRegex(
                    prose,
                    r"(?i)\b(?:KD|AM|guided[ -]distillation|action[ -]matching)\b",
                )
                self.assertIn("Teacher loss", text)
                if table_id in ("T1", "T2", "T3", "T5"):
                    self.assertIn("Teacher reward", text)
                if table_id in ("T1", "T2", "T5"):
                    self.assertIn("Base", text)
        self.assertEqual(rows, originals)

    def test_by_id_keeps_csv_precision_and_uses_generated_tex(self):
        from scaldp.reporting.thesis.placeholders import export_by_id

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_text = (
                "estimate,ci95_low,ci95_high\n1.23456789,-0.00012345,4.56789012\n"
            )
            (root / "raw.csv").write_text(csv_text)
            (root / "print.tex").write_text("PRINT VIEW")
            entry = dict(
                register_id="T3",
                state="rendered",
                synthetic=False,
                artifacts=[
                    dict(relative_path=name, media=media, status="available")
                    for name, media in (("raw.csv", "csv"), ("print.tex", "tex"))
                ],
            )
            export_by_id(entry, root)
            self.assertEqual((root / "by-id/T3.csv").read_text(), csv_text)
            self.assertEqual((root / "by-id/T3.tex").read_text(), "PRINT VIEW")

    def test_t2_maximum_uses_all_checkpoints_and_keeps_censoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marks = [
                dict(
                    run_id="seed",
                    student="gaussian",
                    arm="kd",
                    **{"lambda": "0.005"},
                    seed="0",
                    fraction="0.8",
                    headline="True",
                    threshold="10",
                    censored="True",
                    censored_at="20000000",
                    crossing_transitions="",
                    first_observed_transitions="10000000",
                    early_window_crossing="True",
                    runtime_mismatch_crossing="True",
                    comparability_note="early window; runtime mismatch",
                )
            ]
            for name, rows in [
                ("headline-crossings.csv", marks),
                (
                    "curves.csv",
                    [
                        dict(run_id="seed", transitions=x, value=y)
                        for x, y in ((10000000, 9), (20000000, 3))
                    ],
                ),
            ]:
                with (root / name).open("w") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
            fx.rewrite_results_manifest(root, "full")
            rows, _ = tl.table_rows("T2", pf.PublishedResults(root))
            self.assertEqual(rows[0]["best_threshold_fraction"], 0.9)
            text = tl.latex("T2", rows)
            self.assertIn("$>20.0$", text)
            self.assertIn("10.0--20.0", text)
            self.assertIn("0.90", text)
            self.assertIn("ER", text)
            self.assertNotIn("resizebox", text)
            marks[0]["censored_at"] = "15000000"
            with (root / "headline-crossings.csv").open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(marks[0]))
                w.writeheader()
                w.writerows(marks)
            fx.rewrite_results_manifest(root, "full")
            with self.assertRaisesRegex(pf.CheckFailed, "censoring window"):
                tl.table_rows("T2", pf.PublishedResults(root))

    def test_synthetic_scope_publishes_table_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fx.write_results_scope(Path(tmp))
            results = pf.PublishedResults(root)
            for table_id, count in (("T1", 14), ("T3", 6), ("T4", 16)):
                with self.subTest(table=table_id):
                    table, _ = tl.table_rows(table_id, results)
                    self.assertEqual(len(table), count)
            rows, _ = tl.table_rows("T2", results)
            self.assertEqual(len(rows), 42)
            curves = results.rows("curves.csv")
            for row in rows:
                self.assertEqual(float(row["fraction"]), 0.8)
                own = [p for p in curves if p["run_id"] == row["run_id"]]
                self.assertEqual(
                    row["best_threshold_fraction"],
                    max(float(p["value"]) for p in own) / float(row["threshold"]),
                )
            self.assertEqual(sum(row["censored"] == "True" for row in rows), 1)
            self.assertTrue(results.verified("headline-crossings.csv").is_file())

    def test_render_csv_and_by_id_twin_are_byte_identical(self):
        from scaldp.reporting.thesis.placeholders import export_by_id

        with tempfile.TemporaryDirectory() as tmp:
            root = fx.write_results_scope(Path(tmp))
            out = root / "render"
            generated, tex = tl.render("T1", pf.PublishedResults(root), out)
            entry = dict(
                register_id="T1",
                state="rendered",
                synthetic=False,
                artifacts=[
                    dict(relative_path=path.name, media=media, status="available")
                    for path, media in ((generated, "csv"), (tex, "tex"))
                ],
            )
            export_by_id(entry, out)
            self.assertEqual(
                generated.read_bytes(), (out / "by-id/T1.csv").read_bytes()
            )

    def test_changed_published_bytes_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "headline-crossings.csv").write_text("run_id\nx\n")
            fx.rewrite_results_manifest(root, "full")
            (root / "headline-crossings.csv").write_text("run_id\ny\n")
            with self.assertRaises(pf.PublishedInputError):
                tl.table_rows("T2", pf.PublishedResults(root))
