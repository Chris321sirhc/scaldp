"""A2 matrix, agreement and KD-minus-scratch table reductions."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from pathlib import Path

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_matrix_views import (
    _agreement,
    _kd_vs_base,
    _summary_views,
)
from scaldp.analysis.registry_results import CPE, NATIVE_RETURN
from scaldp.analysis.results.seed_values import summarize

ROOT = Path(__file__).resolve().parents[2]
SCOPE = SimpleNamespace(scope_id="scope", inputs_ablations=("none",), spawn_regimes=("default",))


def _seeds():
    rows = []
    for student in ("gaussian", "trudi"):
        for arm, lam, offset in (("zero", 0.0, 0.0), ("kd", 0.005, 1.0)):
            for metric, unit, scale in ((NATIVE_RETURN, "native_reward", 1.0), (CPE, "ratio", 0.1)):
                for seed, value in enumerate((1.0, 2.0, 3.0)):
                    rows.append({
                        "cohort": "student", "student": student, "arm": arm,
                        "lambda": lam, "inputs_ablation": "none", "spawn_regime": "default",
                        "seed": seed, "group": f"{student}/{arm}", "condition": "mixed",
                        "metric": metric, "value": value * scale + offset * scale,
                        "unit": unit, "status": "available", "scope_id": "scope",
                        "valid_observations": 4, "requested_observations": 4,
                    })
    return pd.DataFrame(rows)


def test_matrix_and_sweep_carry_matched_scratch_deltas_and_teacher_values():
    matrix, sweep = _summary_views(
        _seeds(),
        pd.DataFrame([
            {"condition": "mixed", "metric": NATIVE_RETURN, "value": 4.0},
            {"condition": "mixed", "metric": CPE, "value": 0.4},
        ]),
        SCOPE,
    )
    kd = matrix.loc[(matrix.student == "gaussian") & (matrix.arm == "kd")]
    assert kd.delta_vs_zero.tolist() == pytest.approx([1.0, 0.1])
    assert kd.teacher_value.tolist() == [4.0, 0.4]
    assert set(sweep.columns) == {
        "scope_id", "student", "arm", "condition", "metric", "lambda", "iqm",
        "ci95_low", "ci95_high", "delta_vs_zero",
    }


def test_agreement_emits_sign_and_spread_using_declared_class_rows():
    classes = [
        SimpleNamespace(nr="down", cpe="down", label="both down", agreement_class="against"),
        SimpleNamespace(nr="up", cpe="up", label="both up", agreement_class="supported"),
        SimpleNamespace(nr="any", cpe="any", label="one or both flat", agreement_class="flat"),
        SimpleNamespace(nr="up", cpe="down", label="NR up, CPE down", agreement_class="mixed"),
        SimpleNamespace(nr="down", cpe="up", label="NR down, CPE up", agreement_class="mixed"),
    ]
    result = _agreement(summarize(_seeds()), SCOPE, classes)
    assert len(result) == 4  # two students × two views
    kd = result.loc[result.arm == "kd"]
    assert set(kd.loc[kd.view == "sign", "nr_move"]) == {"up"}
    assert set(kd.loc[kd.view == "sign", "cpe_move"]) == {"up"}
    assert set(kd.loc[kd.view == "sign", "agreement_label"]) == {"both up"}
    assert set(kd.loc[kd.view == "spread", "agreement_class"]) == {"flat"}


def test_kd_vs_base_uses_unpaired_seed_bootstrap_and_interval_classes():
    result = _kd_vs_base(_seeds(), SCOPE)
    assert len(result) == 4
    assert result.estimate.tolist() == pytest.approx([1.0, 0.1, 1.0, 0.1])
    assert set(result.interval_class) == {"mixed"}
    assert set(result.scope_id) == {"scope"}


def test_printed_precision_fixture_covers_all_matrix_targets():
    fixture = json.loads((ROOT / "tests/results/fixtures/brief-matrix.json").read_text())
    assert len(fixture["native_return_matrix"]) == 16
    assert [len(table["rows"]) for table in fixture["brief_section_2"]["tables"]] == [7, 7]
    assert [len(table["rows"]) for table in fixture["brief_section_4"]["tables"]] == [16, 16, 13, 13]
    assert fixture["source"]["collection_sha256"]
    assert fixture["source"]["brief_sha256"]


def test_regression_fixture_reextracts_from_the_declared_baseline():
    baseline = os.environ.get("SCALDP_RESULTS_BASELINE")
    if not baseline:
        pytest.skip("exact brief matrix fixture needs SCALDP_RESULTS_BASELINE")
    from tests.results.fixtures.extract_brief_matrix import extract

    expected = json.loads((ROOT / "tests/results/fixtures/brief-matrix.json").read_text())
    actual = extract(
        Path(baseline) / "2026-10-27-results-collection",
        Path(baseline) / "2026-10-28-results-brief/index.html",
    )
    assert actual == expected


def test_full_a2_tables_match_every_printed_brief_value():
    from scaldp.analysis.analyses.results_matrix_views import run
    from scaldp.analysis.hashing import sha256_file
    from scaldp.analysis.results.regression import regression_paths
    from scaldp.analysis.results.schema import RUN_TABLE_KEY
    from scaldp.analysis.results.table import load_scoped_table

    paths = regression_paths()
    if paths is None:
        pytest.skip("A2 printed-value parity needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    table_path, _baseline = paths
    table = load_scoped_table(
        table_path, sha256_file(table_path)[0], ROOT / "configs/results/scopes/full.yaml"
    )
    ctx = SimpleNamespace(
        parameters={"metrics": [NATIVE_RETURN, CPE]},
        prepared={RUN_TABLE_KEY: table}, req_hash="a2-regression", generator={},
        helper_hashes={}, options=None,
    )
    artifacts = {item.artifact_id: pd.DataFrame(item.csv_rows) for item in run(ctx).tables}
    fixture = json.loads((ROOT / "tests/results/fixtures/brief-matrix.json").read_text())

    def text_rows(section, table_index):
        return [[cell.get("text", "") for cell in row]
                for row in fixture[section]["tables"][table_index]["rows"][1:]]

    def who(row):
        arm = "scratch" if row["arm"] == "zero" else row["arm"].upper()
        return f"{row['student']} · {arm} · λ {float(row['lambda'])}"

    for metric, table_index in ((NATIVE_RETURN, 0), (CPE, 1)):
        frame = artifacts["matrix-cells"].loc[lambda f: f.metric == metric]
        actual = {}
        for row in frame.to_dict("records"):
            label = who(row)
            actual[(label, row["condition"])] = (
                f"seeds {row['seed0']:.3f}, {row['seed1']:.3f}, {row['seed2']:.3f}"
                f"IQM {row['iqm']:.3f}Δ {row['delta_vs_zero']:+.3f}"
            )
        expected = text_rows("brief_section_4", table_index)
        for row in expected[:-1]:
            label = row[0]
            for condition, value in zip(("stairs", "slopes", "rough", "mixed", "waves"), row[1:]):
                assert actual[(label, condition)] == value
        teachers = frame.drop_duplicates(["condition", "teacher_value"])
        for condition, value in zip(("stairs", "slopes", "rough", "mixed", "waves"), expected[-1][1:]):
            teacher = float(teachers.loc[teachers.condition == condition, "teacher_value"].iloc[0])
            assert value == f"reference {teacher:.3f} (equal-row mean)"

    agreement = artifacts["agreement"]
    moves = {"up": "↑", "down": "↓", "flat": "·"}
    for view, table_index in (("sign", 2), ("spread", 3)):
        frame = agreement.loc[agreement.view == view]
        actual = {}
        for row in frame.to_dict("records"):
            label = f"{row['student']} · {row['arm'].upper()} · λ {float(row['lambda'])}"
            text = (f"{row['agreement_label']}NR Δ {row['nr_delta']:+.2f} {moves[row['nr_move']]}"
                    f"CPE Δ {row['cpe_delta']:+.3f} {moves[row['cpe_move']]}")
            actual[(label, row["condition"])] = text
        for row in text_rows("brief_section_4", table_index):
            for condition, value in zip(("stairs", "slopes", "rough", "mixed", "waves"), row[1:]):
                assert actual[(row[0], condition)] == value

    for metric, table_index, digits in ((NATIVE_RETURN, 0, 1), (CPE, 1, 3)):
        frame = artifacts["kd-vs-base"].loc[lambda f: f.metric == metric]
        fmt = f"{{:+.{digits}f}}"
        for row in text_rows("brief_section_2", table_index):
            label = row[0]
            parts = label.split()
            student, lam = parts[0], parts[-1]
            for condition, value in zip(("stairs", "slopes", "rough", "mixed", "waves"), row[1:]):
                actual = frame.loc[
                    (frame.student == student.lower())
                    & (frame["lambda"] == float(lam))
                    & (frame.condition == condition)
                ].iloc[0]
                expected = (fmt.format(actual.estimate)
                            + f"[{actual.ci95_low:.{digits}f}, {actual.ci95_high:.{digits}f}]")
                assert value == expected
