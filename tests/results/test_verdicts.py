"""A4 interval rules, scope isolation and exact historical verdict/status parity."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_verdicts import answer_rows, run, verdict
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.results.regression import assert_matches_csv, regression_paths
from scaldp.analysis.results.schema import (
    CPE,
    NATIVE_RETURN,
    RUN_TABLE_KEY,
    read_contrasts,
    read_hypotheses,
    read_status,
)
from scaldp.analysis.results.table import load_scoped_table

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "configs/results/hypotheses.yaml"
STATUS = ROOT / "configs/results/status.yaml"

from .conftest import declared_pending


def context(st):
    return SimpleNamespace(
        parameters={"hypotheses_file": str(BOOK), "status_file": str(STATUS)},
        prepared={RUN_TABLE_KEY: st},
        req_hash="r",
        generator={},
        helper_hashes={},
        options=None,
    )


@pytest.mark.parametrize(
    "intervals,expected",
    [
        ([(1, 2), (0.1, 3)], "supported"),
        ([(-3, -1), (-2, -0.1)], "against"),
        ([(-1, 1), (0, 2), (-2, 0)], "inconclusive"),
        ([(1, 2), (-1, 1)], "mixed"),
        ([(1, 2), (-2, -1)], "mixed"),
        ([], "not in scope"),
    ],
)
def test_interval_rule(intervals, expected):
    frame = pd.DataFrame(intervals, columns=["ci95_low", "ci95_high"])
    assert verdict(frame, read_hypotheses(BOOK)) == expected


@pytest.mark.parametrize(
    "interval", [(None, 2), (float("nan"), 2), (1, float("inf")), (2, 1)]
)
def test_unavailable_intervals_do_not_become_inconclusive(interval):
    with pytest.raises(ValueError):
        verdict(
            pd.DataFrame([interval], columns=["ci95_low", "ci95_high"]),
            read_hypotheses(BOOK),
        )


def test_entirely_excluded_question_is_not_in_scope(monkeypatch):
    from scaldp.analysis.results import synthetic
    from scaldp.analysis.results.schema import parse_scope
    from scaldp.analysis.analyses import results_verdicts

    scope = parse_scope(synthetic.synthetic_scope_data(), "0" * 64)
    book = read_hypotheses(BOOK)
    book = replace(book, questions=(book.questions[0],))
    scope = replace(scope, students=("trudi",), conditions=("waves",))
    # No Gaussian comparisons exist in this scope.
    monkeypatch.setattr(
        results_verdicts,
        "contrast_table",
        lambda *a, **k: pd.DataFrame(columns=["comparison", "condition"]),
    )
    rows = answer_rows(
        None,
        scope,
        book,
        read_contrasts(ROOT / "configs/results/contrasts.yaml").families,
        read_status(STATUS),
    )
    assert set(rows.verdict) == {"not in scope"}
    assert len(rows) == 2
    assert rows.declared.tolist() == [False, False]


def test_declared_status_attribution_and_answered_snapshot():
    status = read_status(STATUS)
    assert len(status.entries) == 9
    assert len([e for e in status.entries if e.result]) == 8
    questions = [e for e in status.entries if e.question]
    # H1a.2 moved from pending to answered on 2026-11-02 (H-R12).
    assert {e.question for e in questions} == {"forward-vs-older scan"}
    assert all(e.as_of and e.attributed_to and e.source for e in status.entries)
    assert {e['question'] for e in status.answered} == {
        "H1 headline mixed", "H1b selected weights", "H2 headline mixed",
        "H1a.1", "teacher-vs-student", "H1 sample efficiency", "H1a.2"}


@pytest.fixture(scope="module")
def real_results():
    paths = regression_paths()
    if paths is None:
        pytest.skip("needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    path, baseline = paths
    st = load_scoped_table(
        path, sha256_file(path)[0], ROOT / "configs/results/scopes/full.yaml"
    )
    output = run(context(st))
    return baseline / "2026-10-27-results-collection", output, st


@pytest.mark.results_regression
@pytest.mark.parametrize(
    "metric,target,count",
    [
        (NATIVE_RETURN, "hypothesis-answers", 34),
        (CPE, "hypothesis-answers-cpe", 25),
    ],
)
def test_exact_answers(real_results, metric, target, count):
    baseline, output, _ = real_results
    artifact = next(t for t in output.tables if t.artifact_id == "hypothesis-answers")
    actual = (
        pd.DataFrame(artifact.csv_rows)
        .drop(columns="declared")
        .replace({"": float("nan")})
    )
    expected = pd.read_csv(baseline / f"{target}.csv", float_precision="round_trip")
    expected['contrast'] = (
        expected['contrast']
        .str.replace('KD − scratch', 'loss − Base', regex=False)
        .str.replace('KD − AM', 'loss − reward', regex=False)
        .str.replace('T-KD − G-KD', 'loss: TruDi − Gaussian', regex=False)
    )
    # Chris's declared headline questions supersede the old pending snapshots.
    # Preserve exact regression protection on every unchanged scoped answer.
    def unchanged(frame):
        return frame.loc[frame.question.str.contains(" scoped /", regex=False)]
    actual = unchanged(actual.loc[actual.metric == metric])
    expected = unchanged(expected)
    columns = [c for c in expected.columns if c != "metric"]
    pd.testing.assert_frame_equal(
        actual[columns].sort_values(["question", "conditions"]).reset_index(drop=True),
        expected[columns].sort_values(["question", "conditions"]).reset_index(drop=True),
        check_dtype=False, check_exact=True)
    assert len(actual) == 25


@pytest.mark.results_regression
def test_exact_pending_and_record(real_results):
    _, output, st = real_results
    artifact = next(t for t in output.tables if t.artifact_id == "pending")
    actual = pd.DataFrame(artifact.csv_rows)
    columns = ["result", "dependency", "blocks", "status", "source"]
    remaining = actual.loc[actual.result.notna(), columns]
    expected = declared_pending(columns)
    pd.testing.assert_frame_equal(remaining.sort_values('result').reset_index(drop=True),
                                 expected.sort_values('result').reset_index(drop=True),
                                 check_dtype=False, check_exact=True)
    assert set(actual.status_id) == {entry.status_id for entry in read_status(STATUS).entries}
    assert output.metadata["hypotheses"]
    assert output.metadata["verdict_rule"]
    assert output.metadata["agreement_classes"]
    assert output.metadata["answered"]
    for table in output.tables:
        assert table.payload["provenance"]["inputs"][0]["sha256"] == st.table_sha256
        assert {v["role"] for v in table.payload["provenance"]["inputs"]} >= {
            "hypotheses",
            "declared-status",
            "contrast-families",
        }


@pytest.mark.results_regression
def test_no_slopes_scope(real_results):
    _, _, st = real_results
    from scaldp.analysis.results.scope import apply_scope

    scope = replace(
        st.scope,
        scope_id="without-slopes",
        conditions=tuple(c for c in st.scope.conditions if c != "slopes"),
    )
    frames = apply_scope(
        {"runs": st.runs, "evals": st.evals, "histories": st.histories}, scope
    )
    output = run(context(replace(st, **frames, scope=scope)))
    answers = pd.DataFrame(output.tables[0].csv_rows)
    derived = answers.loc[
        answers.question.str.contains(" scoped /", regex=False)
    ]
    assert set(derived.conditions) == set(scope.conditions)
    assert "slopes" not in set(derived.conditions)
    assert len(derived) == 40


@pytest.mark.results_regression
def test_brief_status_transcription(real_results):
    import ast

    baseline, output, _ = real_results
    source = baseline.parent / "2026-10-28-results-brief/build.py"
    names = {"OUTSTANDING", "ANSWERED", "LAMBDA_ONLY", "PENDING_ROWS"}
    values = {}
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    status = read_status(STATUS)
    questions = [entry for entry in status.entries if entry.question]
    assert {entry.question: entry.outstanding for entry in questions} == {
        k: v for k, v in values["OUTSTANDING"].items()
        if k in {"forward-vs-older scan"}}
    assert not any(entry.lambda_only for entry in questions)
    assert values["ANSWERED"] <= {entry["question"] for entry in status.answered}
    assert all(entry["as_of"] == "2026-11-02" for entry in status.answered)
    assert output.metadata["answered"] == list(status.answered)
