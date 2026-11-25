import pandas as pd

from scaldp.reporting.results.best_matrix import METRIC_KEYS, raw_iqm_picks, selected_rows


def test_matrix_filters_to_raw_headline_winner_for_each_metric_and_keeps_base():
    nr, cpe = METRIC_KEYS
    headline = "mixed-noslopes"
    # Deliberately make a different terrain favour the other weight. The
    # Gaussian AM CPE tie also checks stable selection of the smaller weight.
    sweeps = {
        ("gaussian", "kd"): ((0.005, 5, 8), (0.01, 6, 7)),
        ("trudi", "kd"): ((0.005, 9, 2), (0.01, 8, 3)),
        ("gaussian", "am"): ((10.0, 12, 6), (0.1, 7, 6)),
        ("trudi", "am"): ((0.1, 5, 3), (10.0, 7, 4)),
    }
    rows = []
    for (student, arm), candidates in sweeps.items():
        for weight, nr_iqm, cpe_iqm in candidates:
            for metric, score in ((nr, nr_iqm), (cpe, cpe_iqm)):
                rows.extend([(student, arm, weight, metric, headline, score),
                             (student, arm, weight, metric, "stairs", -score)])
    for student in ("gaussian", "trudi"):
        for metric in METRIC_KEYS:
            for condition in (headline, "stairs"):
                rows.extend([(student, "zero", 0.0, metric, condition, 0.0),
                             (student, "zero", 1.0, metric, condition, 100.0)])
    frame = pd.DataFrame(rows, columns=["student", "arm", "lambda", "metric", "condition", "iqm"])
    picks = raw_iqm_picks(frame, headline)
    expected = {
        ("gaussian", "kd", nr): 0.01, ("gaussian", "kd", cpe): 0.005,
        ("trudi", "kd", nr): 0.005, ("trudi", "kd", cpe): 0.01,
        ("gaussian", "am", nr): 10.0, ("gaussian", "am", cpe): 0.1,
        ("trudi", "am", nr): 10.0, ("trudi", "am", cpe): 10.0,
        **{(student, "zero", metric): 0.0
           for student in ("gaussian", "trudi") for metric in METRIC_KEYS},
    }
    keys = ["student", "arm", "metric", "condition"]
    expected_cells = {(student, arm, metric, condition, weight)
                      for (student, arm, metric), weight in expected.items()
                      for condition in (headline, "stairs")}
    for column in ("lambda", "weight"):
        selected = selected_rows(frame.rename(columns={"lambda": column}), picks, weight_column=column)
        assert len(selected) == len(expected_cells)
        assert set(selected[[*keys, column]].itertuples(index=False, name=None)) == expected_cells
