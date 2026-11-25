"""Published exports retain declared headlines, sensitivity and observed windows."""
from __future__ import annotations

import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from tests.thesis_figures import fixtures as fx
from scaldp.reporting.thesis import published_figures as pf


class PublishedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def table(self, name, rows):
        with (self.root / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def results(self):
        fx.rewrite_results_manifest(self.root, "no-slopes")
        return pf.PublishedResults(self.root)

    def test_declared_headlines_not_automatic_selection_and_kd_minus_am(self):
        self.table("lambda-selection.csv", [
            dict(student=s, arm=a, condition="mixed-noslopes", metric=pf.RETURN,
                 selected_lambda="1", headline_lambda="0.005" if a == "kd" else "0.1")
            for s in pf.STUDENTS for a in ("am", "kd")
        ])
        self.table("headline-contrasts.csv", [
            dict(question="H1b selected weights", comparison=f"{s} KD − AM",
                 condition="mixed-noslopes", metric=pf.RETURN, status="available",
                 estimate=estimate, ci95_low=estimate-2, ci95_high=estimate+3,
                 a_run_ids=s+"-kd", b_run_ids=s+"-am")
            for s, estimate in (("gaussian", 4), ("trudi", 6))
        ])
        reason = "The direction depends on the AM weight."
        self.table("hypothesis-answers.csv", [
            dict(question="H1b selected weights", contrast=f"{s} KD − AM",
                 conditions="mixed-noslopes", metric=pf.RETURN,
                 weight_sensitive=s == "trudi",
                 weight_sensitive_reason=reason if s == "trudi" else "",
                 sweep_href="#sec-lambda" if s == "trudi" else "")
            for s in pf.STUDENTS
        ])
        got = pf._headline_contrasts(self.results(), "F7")
        self.assertEqual([(r["estimate"], r["ci95_low"], r["ci95_high"]) for r in got],
                         [(4.0, 2.0, 7.0), (6.0, 4.0, 9.0)])
        self.assertEqual([(r["a_lambda"], r["b_lambda"]) for r in got],
                         [("0.005", "0.1"), ("0.005", "0.1")])
        self.assertFalse(got[0]["weight_sensitive"])
        self.assertTrue(got[1]["weight_sensitive"])
        self.assertEqual(got[1]["weight_sensitive_reason"], reason)
        self.assertEqual(got[1]["sweep_href"], "#sec-lambda")

    def test_missing_declared_weight_does_not_use_automatic_selection(self):
        self.table("lambda-selection.csv", [
            dict(student="trudi", arm="am", condition="mixed-noslopes",
                 metric=pf.RETURN, selected_lambda="10", headline_lambda="")
        ])
        with self.assertRaisesRegex(pf.CheckFailed, "headline weight unavailable"):
            pf.headline_lambdas(self.results())

    def test_f1_uses_declared_weights_not_automatic_sweep_winners(self):
        scope = fx.write_results_scope(self.root / "scope", scope_id="full")
        with (scope / "lambda-selection.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row["arm"] == "am":
                row["selected_lambda"] = "10"
        with (scope / "lambda-selection.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        fx.rewrite_results_manifest(scope, "full")
        pf.final_return_figure(pf.PublishedResults(scope), self.root)
        with (self.root / "F1-data.csv").open() as stream:
            plotted = list(csv.DictReader(stream))
        self.assertEqual(
            {(r["student"], r["arm"], float(r["lambda"])) for r in plotted},
            {(s, a, lam) for s in pf.STUDENTS
             for a, lam in (("zero", 0.0), ("kd", 0.005), ("am", 0.1))})

    def test_f8_interaction_uses_declared_kd_weights_not_automatic(self):
        weights = {"trudi": "0.02", "gaussian": "0.01"}
        self.table("lambda-selection.csv", [
            dict(student=s, arm=a, condition="mixed-noslopes", metric=pf.RETURN,
                 selected_lambda="0.005", headline_lambda=weights[s] if a == "kd" else "0.1")
            for s in pf.STUDENTS for a in ("am", "kd")
        ])
        self.table("headline-contrasts.csv", [
            dict(question="H2 headline mixed", comparison="TruDi KD − Gaussian KD",
                 condition="mixed-noslopes", metric=pf.RETURN, status="available",
                 estimate=7, ci95_low=4, ci95_high=9, a_run_ids="t", b_run_ids="g")
        ])
        self.table("fixed-weight-interactions.csv", [
            dict(condition="mixed-noslopes", trudi_weight=t, gaussian_weight=g,
                 contrast="interaction", estimate=value, ci95_low=value-1, ci95_high=value+1)
            for t, g, value in (("0.02", "0.01", 5), ("0.005", "0.005", 99))
        ])
        got = pf._headline_contrasts(self.results(), "F8")
        self.assertEqual([r["estimate"] for r in got], [7.0, 5.0])
        self.assertEqual(got[1]["role"], "supporting interaction")
        self.assertEqual((got[1]["a_lambda"], got[1]["b_lambda"]), ("0.02", "0.01"))

    def test_crossing_refuses_censoring_before_last_observation(self):
        self.table("curves.csv", [dict(run_id="seed", transitions=x, value=y)
                                  for x, y in ((10, 1), (20, 2))])
        self.table("crossings.csv", [dict(run_id="seed", headline="True", threshold=3,
            censored="True", censored_at=10, crossing_transitions="")])
        with self.assertRaisesRegex(pf.CheckFailed, "censoring window differs"):
            pf.crossing_figures(self.results(), self.root)

    def test_crossing_refuses_interpolated_crossing(self):
        self.table("curves.csv", [dict(run_id="seed", transitions=x, value=y)
                                  for x, y in ((10, 1), (20, 3))])
        self.table("crossings.csv", [dict(run_id="seed", headline="True", threshold=2,
            censored="False", censored_at="", crossing_transitions=15)])
        with self.assertRaisesRegex(pf.CheckFailed, "crossing differs"):
            pf.crossing_figures(self.results(), self.root)

    def test_wall_clock_accumulates_iteration_timers_without_pooling_gpus(self):
        self.table("summaries.csv", [
            dict(student="gaussian", arm="kd", **{"lambda": "0.005"}, group="G-KD"),
            dict(student="gaussian", arm="zero", **{"lambda": "0"}, group="G-0"),
        ])
        self.table("compute.csv", [
            dict(run_id="a", student="gaussian", arm="kd", weight="0.005", seed=0,
                 gpu="GPU-A", component_seconds=9),
            dict(run_id="b", student="gaussian", arm="zero", weight="0", seed=1,
                 gpu="GPU-B", component_seconds=20),
        ])
        with gzip.open(self.root / "diagnostic-histories.csv.gz", "wt") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run_id", "transitions", "raw_key", "value"])
            for run, parts in (("a", ((1, 2), (2, 4))), ("b", ((3, 5), (5, 7)))):
                for step, (collection, learning) in enumerate(parts, 1):
                    writer.writerow([run, step, "Perf/collection_time", collection])
                    writer.writerow([run, step, "Perf/learning_time", learning])
        pf.wall_clock_figure(self.results(), self.root)
        with (self.root / "F3-data.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        observed = {(r["run_id"], int(float(r["transitions"]))): r for r in rows}
        for key, seconds, gpu in (
            (("a", 1), 3, "GPU-A"), (("a", 2), 9, "GPU-A"),
            (("b", 1), 8, "GPU-B"), (("b", 2), 20, "GPU-B"),
        ):
            self.assertAlmostEqual(float(observed[key]["value"]), seconds / 3600)
            self.assertEqual(observed[key]["gpu"], gpu)

    def _kd_weights(self):
        self.table("lambda-selection.csv", [
            dict(student=s, arm=a, condition="mixed-noslopes", metric=m,
                 selected_lambda="1", headline_lambda="0.005" if a == "kd" else "0.1")
            for s in pf.STUDENTS for a in ("am", "kd") for m in (pf.RETURN, pf.CPE)
        ])

    def test_f8_cpe_has_no_interaction_and_refuses_a_non_return_interaction(self):
        self._kd_weights()
        self.table("headline-contrasts.csv", [
            dict(question="H2 headline mixed", comparison="TruDi KD − Gaussian KD",
                 condition="mixed-noslopes", metric=m, status="available",
                 estimate=e, ci95_low=e - 1, ci95_high=e + 1, a_run_ids="t", b_run_ids="g")
            for m, e in ((pf.RETURN, 7), (pf.CPE, 0.2))
        ])
        interaction = dict(condition="mixed-noslopes", trudi_weight="0.005", gaussian_weight="0.005",
                           contrast="interaction", estimate=5, ci95_low=4, ci95_high=6,
                           source=f"seed-values.csv:student/arm;metric={pf.RETURN}")
        self.table("fixed-weight-interactions.csv", [interaction])
        got = pf._headline_contrasts(self.results(), "F8", pf.CPE)
        self.assertEqual([(r["estimate"], r["role"]) for r in got], [(0.2, "declared headline")])
        self.table("fixed-weight-interactions.csv", [
            interaction, {**interaction, "source": f"seed-values.csv:student/arm;metric={pf.CPE}"}])
        with self.assertRaisesRegex(pf.CheckFailed, "non-return row"):
            pf._headline_contrasts(self.results(), "F8", pf.CPE)

    def test_cpe_interaction_reads_its_own_table_at_declared_weights(self):
        self._kd_weights()
        row = dict(condition="mixed-noslopes", contrast="interaction", ci95_low=0.1, ci95_high=0.3)
        cpe = f"seed-values.csv:student/arm;metric={pf.CPE}"
        self.table("fixed-weight-interactions.csv", [
            {**row, "trudi_weight": "0.005", "gaussian_weight": "0.005", "estimate": 9,
             "source": f"seed-values.csv:student/arm;metric={pf.RETURN}"}])
        self.table("fixed-weight-interactions-cpe.csv", [
            {**row, "trudi_weight": "0.005", "gaussian_weight": "0.005", "estimate": 0.2, "source": cpe},
            {**row, "trudi_weight": "0.01", "gaussian_weight": "0.005", "estimate": 0.7, "source": cpe}])
        got = pf.declared_interaction(self.results(), pf.CPE)
        self.assertEqual((got["estimate"], got["source"]), (0.2, "fixed-weight-interactions-cpe.csv"))
        self.assertEqual(pf.declared_interaction(self.results())["estimate"], 9.0)
        self.table("fixed-weight-interactions-cpe.csv", [
            {**row, "trudi_weight": "0.005", "gaussian_weight": "0.005", "estimate": 0.2,
             "source": f"seed-values.csv:student/arm;metric={pf.RETURN}"}])
        with self.assertRaisesRegex(pf.CheckFailed, "another metric"):
            pf.declared_interaction(self.results(), pf.CPE)

    def test_cpe_twins_refuse_cpe_weights_other_than_the_return_headline(self):
        self.table("lambda-selection.csv", [
            dict(student=s, arm=a, condition="mixed-noslopes", metric=m, selected_lambda="1",
                 headline_lambda="0.01" if (m == pf.CPE and a == "kd") else "0.005" if a == "kd" else "0.1")
            for s in pf.STUDENTS for a in ("am", "kd") for m in (pf.RETURN, pf.CPE)
        ])
        for register_id in ("F27", "F28", "F29"):
            with self.assertRaisesRegex(pf.CheckFailed, "CPE declared weights differ"):
                pf.render(register_id, self.results(), self.root / register_id)

    def test_t8_reads_cpe_rows_and_cpe_selection_not_return(self):
        from scaldp.reporting.thesis import table_layouts

        cells = [("gaussian", "zero", "0.0"), ("trudi", "zero", "0.0")] + [
            (s, a, lam) for s in pf.STUDENTS for a, lam in (("kd", "0.005"), ("kd", "0.01"), ("am", "0.1"))]
        seeds, summaries = [], []
        for s, a, lam in cells:
            for m, base in ((pf.RETURN, 20.0), (pf.CPE, 0.5)):
                values = [base, base, base]
                seeds += [dict(student=s, arm=a, condition="mixed-noslopes", metric=m, seed=i,
                               value=v, **{"lambda": lam}) for i, v in enumerate(values)]
                summaries.append(dict(student=s, arm=a, condition="mixed-noslopes", metric=m,
                                      group=f"{s}-{a}-{lam}", n=3, seed0=base, seed1=base, seed2=base,
                                      iqm=base, ci95_low=base, ci95_high=base, **{"lambda": lam}))
        self.table("seed-values.csv", seeds)
        self.table("summaries.csv", summaries)
        self.table("lambda-selection.csv", [
            dict(student=s, arm=a, condition="mixed-noslopes", metric=m, selected_lambda=sel,
                 headline_lambda=lam, **{"lambda": lam_row})
            for s in pf.STUDENTS for m, sel in ((pf.RETURN, "0.01"), (pf.CPE, "0.005"))
            for a, lam, lam_row in (("kd", "0.005", "0.005"), ("kd", "0.005", "0.01"), ("am", "0.1", "0.1"))
        ])
        rows, _ = table_layouts.table_rows("T8", self.results())
        self.assertEqual({r["metric"] for r in rows}, {pf.CPE})
        choice = {(r["student"], r["arm"], float(r["lambda"])): r["choice"] for r in rows}
        self.assertEqual(choice[("trudi", "kd", 0.005)], "DH")
        self.assertEqual(choice[("trudi", "kd", 0.01)], "")
        tex = table_layouts.latex("T8", rows)
        self.assertIn("CPE IQM", tex)
        self.assertIn("0.500 [0.500, 0.500]", tex)

    def test_f5_cpe_points_keep_published_disagreement_and_refuse_ambiguous_contrasts(self):
        families, points, contrasts = ("stairs", "rough", "waves"), [], []
        for q in ("H1a.2", "H1a.2 single-terrain"):
            for s in pf.STUDENTS:
                for i, f in enumerate(families):
                    ids = dict(a_run_ids=f"{q}{s}{f}-a", b_run_ids=f"{q}{s}{f}-b")
                    points.append(dict(scope_id="no-slopes", question=q, student=s, family=f,
                                       disagreement=f"0.1{i}", estimate=10 + i, ci95_low=9 + i,
                                       ci95_high=11 + i, **ids, panel_id="p", panel_fingerprint="x"))
                    for m, e in ((pf.RETURN, 10 + i), (pf.CPE, 0.5 + i)):
                        contrasts.append(dict(question=q, condition=f, metric=m, status="available",
                                              estimate=e, ci95_low=e - 1, ci95_high=e + 1, **ids))
        self.table("h1a2-points.csv", points)
        self.table("headline-contrasts.csv", contrasts)
        got = pf.disagreement_points(self.results(), pf.CPE)
        self.assertEqual({(r["disagreement"], r["estimate"]) for r in got if r["student"] == "trudi"
                          and r["question"] == "H1a.2"}, {("0.10", "0.5"), ("0.11", "1.5"), ("0.12", "2.5")})
        self.table("headline-contrasts.csv", contrasts + [contrasts[1]])
        with self.assertRaisesRegex(pf.CheckFailed, "no unique available"):
            pf.disagreement_points(self.results(), pf.CPE)
