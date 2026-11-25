from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.results.extract_brief_elements import assert_brief_parity, extract_elements
from scaldp.reporting.results import Bundle, BundleError, ClaimBook
from scaldp.reporting.results.sections.clips import ClipsSection
from scaldp.reporting.results.sections.detail import DetailSection
from .test_render_core import ROOT, make_bundle


def _bundle(tmp_path: Path, clip_path=None, clip_sha256=None):
    crossings = pd.DataFrame([
        {"fraction": fraction, "threshold": 10.0 * fraction, "student": student,
         "arm": arm, "lambda": lam, "seed": seed, "censored": seed != 0,
         "censored_at": 100, "crossing_transitions": 50 if seed == 0 else None,
         "early_window_crossing": False}
        for fraction in (0.7, 0.9)
        for student, arm, lam in (("gaussian", "kd", 0.005), ("gaussian", "am", 0.1))
        for seed in range(3)
    ])
    sweep = pd.DataFrame([
        {"student": student, "arm": arm, "condition": condition, "metric": metric,
         "lambda": lam, "iqm": value, "ci95_low": value - 0.1, "ci95_high": value + 0.1}
        for student in ("gaussian", "trudi") for arm in ("kd", "am")
        for condition in ("mixed", "waves") for metric in ("task_return_v1",)
        for lam, value in ((0.005, 1.0), (0.01, 1.1), (0.02, 1.2))
    ])
    matrix = []
    for student in ("gaussian", "trudi"):
        for condition in ("mixed", "waves"):
            baseline = 10.0 if student == "gaussian" else 20.0
            matrix.append({"student": student, "arm": "zero", "lambda": 0.0,
                           "condition": condition, "metric": "task_return_v1",
                           "seed0": baseline - 1, "seed1": baseline, "seed2": baseline + 1,
                           "iqm": baseline, "delta_vs_zero": 0.0})
            for arm, weights in (("kd", (0.005, 0.01, 0.02)), ("am", (0.1, 1.0, 10.0))):
                for index, weight in enumerate(weights, 1):
                    value = baseline + index
                    matrix.append({"student": student, "arm": arm, "lambda": weight,
                                   "condition": condition, "metric": "task_return_v1",
                                   "seed0": value - 1, "seed1": value, "seed2": value + 1,
                                   "iqm": value, "delta_vs_zero": value - baseline})
    teacher = pd.DataFrame([
        {"condition": condition, "metric": "task_return_v1", "terrain_row": "equal-row mean",
         "value": 30.0}
        for condition in ("mixed", "waves")
    ])
    training = pd.DataFrame([
        {"student": student, "arm": arm, "lambda": lam, "key": "Train/mean_reward",
         "transitions": step, "value": value, "seed": seed, "run_id": f"{student}-{arm}-{seed}"}
        for student, arm, lam in (("gaussian", "kd", 0.005), ("trudi", "kd", 0.005))
        for seed, value in (("0", 20.0 if student == "gaussian" else 1.0),
                            ("1", 21.0 if student == "gaussian" else 2.0),
                            ("2", 22.0 if student == "gaussian" else 3.0))
        for step in (50, 100)
    ])
    pending = pd.DataFrame([
        {"question": "Q", "contrast": "A minus B", "result": None,
         "lambda_only": True, "outstanding": "waiting"}
    ])
    selection = pd.DataFrame([{
        "student": "gaussian", "arm": "kd", "run_id": "selected-run", "lambda": 0.005,
        "seed": 1, "task_return_v1_rank": 1, "cpe_rank": 2,
        "clip_path": clip_path, "clip_sha256": clip_sha256,
    }])
    return make_bundle(tmp_path / "bundle", {
        ("results_clip_selection", "clip-selection"): selection,
        ("results_verdicts", "pending"): pending,
        ("results_threshold_crossings", "crossings"): crossings,
        ("results_matrix_views", "matrix-cells"): pd.DataFrame(matrix),
        ("results_matrix_views", "sweep-tables"): sweep,
        ("results_teacher_reference", "teacher-reference"): teacher,
        ("results_telemetry", "training-series"): training,
    })


def test_null_clip_keeps_selection_and_marks_render_pending(tmp_path):
    bundle = _bundle(tmp_path)
    result = ClipsSection().render(bundle, None)
    assert "selected-run" in result
    assert "Gaussian loss" in result
    assert "render pending" in result
    assert "<video" not in result


def test_clip_is_hidden_when_file_hash_does_not_match(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"new clip")
    bundle = _bundle(tmp_path, str(path), "0" * 64)
    result = ClipsSection().render(bundle, None)
    assert "render pending" in result
    assert "<video" not in result


def test_clip_uses_only_selected_file_with_matching_hash(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"selected clip")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    bundle = _bundle(tmp_path, str(path), digest)
    result = ClipsSection().render(bundle, None)
    assert "<video" in result
    assert path.as_uri() in result
    assert "render pending" not in result


def test_detail_renders_four_claimed_blocks_and_training_svg(tmp_path):
    bundle = _bundle(tmp_path)
    from scaldp.reporting.results import ClaimBook
    claims = ClaimBook.load(Path(__file__).resolve().parents[2] / "configs/results/claims.yaml")
    result = DetailSection().render(bundle, claims)
    assert result.count("<details") == 10  # four blocks, four sweep groups, two training groups
    assert "Sensitivity to the teacher threshold" in result  # invalid synthetic claim falls back neutrally
    assert "Return across teacher weights" in result
    assert "Gaussian loss return barely moves with λ" not in result
    assert "role=\"img\"" in result


def test_pending_keeps_explicit_contrast_without_loading_answers(tmp_path):
    bundle = _bundle(tmp_path)
    result = DetailSection()._pending(bundle, SimpleNamespace(heading=lambda *args: "Pending"))
    assert "<td>A minus B</td>" in result


@pytest.mark.parametrize("include_column,explicit", [(False, None), (True, None), (True, ""), (True, float("nan"))])
def test_pending_looks_up_unique_question_contrast_across_metrics(tmp_path, include_column, explicit):
    pending = pd.DataFrame([{"question": "H1", "result": None,
                             "dependency": "dependency ID, not the contrast", "outstanding": "waiting"}])
    if include_column:
        pending["contrast"] = explicit
    answers = pd.DataFrame([
        {"question": "H1", "contrast": "loss − Base", "metric": metric}
        for metric in ("task_return_v1", "travel_v1/command_progress_efficiency")
    ] + [{"question": "H2", "contrast": "another contrast", "metric": "task_return_v1"}])
    bundle = make_bundle(tmp_path / "bundle", {
        ("results_verdicts", "pending"): pending,
        ("results_verdicts", "hypothesis-answers"): answers,
    })
    result = DetailSection()._pending(bundle, SimpleNamespace(heading=lambda *args: "Pending"))
    assert "<td>loss − Base</td>" in result
    assert "dependency ID" not in result
    assert "another contrast" not in result


@pytest.mark.parametrize("contrasts", [[], ["A", "B"], [None], [""]])
def test_pending_refuses_missing_or_ambiguous_contrast_matches(tmp_path, contrasts):
    pending = pd.DataFrame([{"question": "H1", "result": None, "dependency": "H-E159"}])
    answers = pd.DataFrame([{"question": "H1", "contrast": value} for value in contrasts],
                           columns=["question", "contrast"])
    bundle = make_bundle(tmp_path / "bundle", {
        ("results_verdicts", "pending"): pending,
        ("results_verdicts", "hypothesis-answers"): answers,
    })
    with pytest.raises(BundleError, match="pending question 'H1' needs one unique contrast"):
        DetailSection()._pending(bundle, SimpleNamespace(heading=lambda *args: "Pending"))


@pytest.mark.results_regression
def test_rn4_sections_match_brief_elements(tmp_path):
    run_table = os.environ.get("SCALDP_RUN_TABLE")
    reports_value = os.environ.get("SCALDP_RESULTS_BASELINE")
    if not run_table or not reports_value:
        pytest.skip("results regression needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    reports = Path(reports_value)
    brief = (reports / "2026-10-28-results-brief/index.html").read_text()
    source_fragment = brief[brief.index("<h2>5. Variant clips</h2>"):brief.index("</main>")]
    source_elements = extract_elements(source_fragment)
    fixture = json.loads((ROOT / "tests/results/fixtures/brief-elements.json").read_text())
    sweep_tables = [
        table for table in source_elements["tables"]
        if table["rows"] and table["rows"][0]
        and table["rows"][0][0]["text"] == "run_type"
        and any(cell["text"].startswith("λ ") for cell in table["rows"][0][1:])
    ]
    assert len(sweep_tables) == 20
    def repl_arm(m):
        student = 'TruDi' if m.group(1).lower() == 'trudi' else 'Gaussian'
        arm = 'loss' if m.group(2) == 'KD' else 'reward'
        return f'{student} · {arm} · λ={float(m.group(3)):g}'

    def adapt_heading(h):
        text = (h['text']
            .replace('Gaussian KD', 'Gaussian loss')
            .replace('; AM scores', '; reward scores')
            .replace('sweep · gaussian · KD', 'sweep · Gaussian · loss')
            .replace('sweep · trudi · KD', 'sweep · TruDi · loss')
            .replace('sweep · gaussian · AM', 'sweep · Gaussian · reward')
            .replace('sweep · trudi · AM', 'sweep · TruDi · reward')
        )
        text = re.sub(r'gaussian · scratch · λ 0\.0', 'Gaussian · Base', text)
        text = re.sub(r'trudi · scratch · λ 0\.0', 'TruDi · Base', text)
        text = re.sub(r'(gaussian|trudi) · (KD|AM) · λ ([\d.]+)', repl_arm, text)
        return {**h, 'text': text}

    def adapt_table(table):
        rows = []
        for row in table['rows']:
            new_row = []
            for cell in row:
                text = (cell.get('text', '')
                    .replace('scratch reference', 'Base reference')
                    .replace('KD sweep', 'loss sweep')
                    .replace('AM sweep', 'reward sweep')
                    .replace('Gaussian scratch', 'Gaussian · Base')
                    .replace('TruDi scratch', 'TruDi · Base')
                    .replace('gaussian · scratch · λ 0.0', 'Gaussian · Base')
                    .replace('trudi · scratch · λ 0.0', 'TruDi · Base')
                )
                text = re.sub(r'(Gaussian|TruDi|gaussian|trudi)[ ·]+(KD|AM)[ ·]+λ[ =]+([\d.]+)', repl_arm, text)
                new_row.append({**cell, 'text': text})
            rows.append(new_row)
        return {**table, 'rows': rows}

    expected = {"schema_version": fixture["schema_version"], "section_ids": [],
                "headings": [adapt_heading(h) for h in source_elements["headings"]],
                "tables": [adapt_table(t) for t in source_elements["tables"][:3] + sweep_tables],
                "media": source_elements["media"]}
    from collections import Counter
    for category in ("headings", "tables", "media"):
        source_counts = Counter(json.dumps(item, sort_keys=True, ensure_ascii=False)
                                for item in expected[category])
        if category == "headings":
            fixture_items = [adapt_heading(h) for h in fixture["headings"]]
        elif category == "tables":
            fixture_items = [adapt_table(t) for t in fixture["tables"]]
        else:
            fixture_items = fixture[category]
        fixture_counts = Counter(json.dumps(item, sort_keys=True, ensure_ascii=False)
                                 for item in fixture_items)
        assert not (source_counts - fixture_counts), f"RN4 baseline {category} absent from fixture"

    collection = reports / "2026-10-27-results-collection"
    clips_dir = reports / "2026-10-28-variant-clips"
    (tmp_path / "2026-10-28-variant-clips").symlink_to(clips_dir, target_is_directory=True)
    selected = json.loads((clips_dir / "selection.json").read_text())["selected"]
    clip_rows = []
    for row in selected:
        clip = clips_dir / f'{row["student"]}-{row["arm"]}.mp4'
        clip_rows.append({"student": row["student"], "arm": row["arm"], "run_id": row["run_id"],
                          "lambda": row["lambda"], "seed": row["training_seed"],
                          "transitions": row["transitions"], "task_return_v1": row["task_return_v1"],
                          "cpe": row["travel_v1/command_progress_efficiency"],
                          "task_return_v1_rank": row["task_return_v1_rank"],
                          "cpe_rank": row["travel_v1/command_progress_efficiency_rank"],
                          "clip_path": f'../2026-10-28-variant-clips/{row["student"]}-{row["arm"]}.mp4',
                          "clip_sha256": hashlib.sha256(clip.read_bytes()).hexdigest() if clip.is_file() else None})
    answers = pd.read_csv(collection / "hypothesis-answers.csv", float_precision="round_trip")
    build = (reports / "2026-10-28-results-brief/build.py").read_text()
    from tests.results.test_brief_parity import _source_literal
    answered = _source_literal(build, "ANSWERED")
    lambda_only = _source_literal(build, "LAMBDA_ONLY")
    outstanding = _source_literal(build, "OUTSTANDING")
    waits = answers.loc[answers.verdict.str.startswith("not answerable") & ~answers.question.isin(answered)]
    pending = pd.DataFrame([{"question": row.question, "contrast": row.contrast, "result": None,
                             "lambda_only": row.question in lambda_only,
                             "outstanding": outstanding[row.question]}
                            for row in waits.itertuples()])
    training = pd.read_csv(reports / "2026-10-27-results-render/training-series.csv", float_precision="round_trip")
    training = training.rename(columns={"weight": "lambda", "metric": "key"})
    from scaldp.analysis.request import AnalysisRequest, RunTableInput
    from scaldp.analysis.runner import build_analysis_bundle
    from scaldp.analysis.results.scope import load_scope
    run_table_path = Path(run_table)
    scope_path = ROOT / "configs/results/scopes/full.yaml"
    analysis_request = AnalysisRequest(
        analyses=["results_matrix_views", "results_teacher_reference"], selector=None,
        output_dir=tmp_path / "f0-merged-bundle",
        run_table=RunTableInput(
            run_table_path, hashlib.sha256(run_table_path.read_bytes()).hexdigest(), scope_path
        ),
    )
    result = build_analysis_bundle(analysis_request)
    assert result.exit_code == 0, result.bundle.get("warnings")
    f0_bundle = Bundle.load(result.output_dir, load_scope(scope_path))
    tables = {
        ("results_clip_selection", "clip-selection"): pd.DataFrame(clip_rows),
        ("results_verdicts", "pending"): pending,
        ("results_threshold_crossings", "crossings"): pd.read_csv(collection / "sample-efficiency/crossings.csv", float_precision="round_trip"),
        ("results_matrix_views", "sweep-tables"): f0_bundle.table("results_matrix_views", "sweep-tables"),
        ("results_matrix_views", "matrix-cells"): f0_bundle.table("results_matrix_views", "matrix-cells"),
        ("results_teacher_reference", "teacher-reference"): f0_bundle.table("results_teacher_reference", "teacher-reference"),
        ("results_telemetry", "training-series"): training,
    }
    bundle = make_bundle(tmp_path / "bundle", tables)
    from dataclasses import replace
    bundle = replace(bundle, scope=load_scope(scope_path))
    claims = ClaimBook.load(ROOT / "configs/results/claims.yaml")
    actual = ClipsSection().render(bundle, claims) + DetailSection().render(bundle, claims)
    assert_brief_parity(actual, expected)
