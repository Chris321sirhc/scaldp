"""RN1 parity harness; RN2–RN5 supply the eventual seven section implementations."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from scripts.results.extract_brief_elements import assert_brief_parity, extract_elements, main
from scaldp.analysis.results.schema import parse_scope
from scaldp.analysis.results.synthetic import synthetic_scope_data
from scaldp.reporting.results import ClaimBook, render_page
from .test_render_core import ROOT, make_bundle

FIXTURE = ROOT / 'tests/results/fixtures/brief-elements.json'

SAMPLE = '''<section id="sec-hypotheses"><h2>Results &amp; evidence</h2>
<table><thead><tr><th>condition</th><th>return</th><th>status</th></tr></thead>
<tbody><tr><td>waves</td><td>12.50<svg aria-hidden="true"><text>axis</text></svg></td>
<td class="vc-pending">job queued</td></tr></tbody></table>
<details><summary>More results</summary></details>
<video src="clips/policy.mp4" poster="preview.png"></video>
<svg role="img" aria-label="training"><title>Reward by transitions</title></svg></section>'''


def test_extracts_content_not_decorative_axes():
    result = extract_elements(SAMPLE)
    assert result['section_ids'] == ['sec-hypotheses']
    assert result['headings'] == [{'tag': 'h2', 'text': 'Results & evidence'}, {'tag': 'summary', 'text': 'More results'}]
    assert result['tables'][0]['rows'][1][1] == {'tag': 'td', 'text': '12.50'}
    assert result['tables'][0]['rows'][1][2]['tagged'] == 'declared-status'
    assert result['media'] == [
        {'tag': 'video', 'attribute': 'src', 'reference': 'clips/policy.mp4'},
        {'tag': 'video', 'attribute': 'poster', 'reference': 'preview.png'},
        {'tag': 'svg', 'aria_label': 'training', 'titles': ['Reward by transitions']},
    ]


@pytest.mark.parametrize('before,after,category', [
    ('sec-hypotheses', 'sec-other', 'section_ids'),
    ('Results &amp; evidence', 'Other heading', 'headings'),
    ('More results', 'Fewer results', 'headings'),
    ('<th>return</th>', '<th>score</th>', 'tables'),
    ('12.50', '12.51', 'tables'),
    ('clips/policy.mp4', 'clips/other.mp4', 'media'),
    ('Reward by transitions', 'Other curve', 'media'),
])
def test_parity_detects_mutation(before, after, category):
    with pytest.raises(AssertionError, match=category):
        assert_brief_parity(SAMPLE.replace(before, after), extract_elements(SAMPLE))


def test_declared_status_exempts_only_its_cell():
    assert_brief_parity(SAMPLE.replace('job queued', 'job finished'), extract_elements(SAMPLE))
    with pytest.raises(AssertionError, match='tables'):
        assert_brief_parity(SAMPLE.replace('job queued', 'job finished').replace('12.50', '13.50'), extract_elements(SAMPLE))


def test_multiplicity_and_extra_appendix():
    table = '<table><tr><th>A</th></tr><tr><td>1</td></tr></table>'
    with pytest.raises(AssertionError, match='tables'):
        assert_brief_parity(table, extract_elements(table + table))
    with pytest.raises(AssertionError, match='headings'):
        assert_brief_parity('<h2>A</h2>', extract_elements('<h2>A</h2><h2>A</h2>'))
    assert_brief_parity(SAMPLE + '<h2>Data appendix</h2>', extract_elements(SAMPLE))


def test_renderer_output_runs_through_harness(tmp_path):
    bundle = make_bundle(tmp_path / 'bundle')
    class Fragment:
        section_id = 'sec-hypotheses'
        def render(self, bundle, claims):
            return SAMPLE.split('>', 1)[1].rsplit('</section>', 1)[0]
    out = tmp_path / 'index.html'
    assert render_page(bundle, out, sections=[Fragment()], title='Results brief · 28 October 2026') == []
    assert_brief_parity(out.read_text(), extract_elements('<h1>Results brief · 28 October 2026</h1>' + SAMPLE))


def test_extraction_cli_is_deterministic(tmp_path):
    source, out = tmp_path / 'index.html', tmp_path / 'elements.json'
    source.write_text(SAMPLE)
    main([str(source), str(out)])
    first = out.read_bytes()
    main([str(source), str(out)])
    assert out.read_bytes() == first
    assert json.loads(first) == extract_elements(SAMPLE)


def test_baseline_fixture_covers_each_element_kind():
    data = json.loads(FIXTURE.read_text())
    # The original has four section elements but none has an id. Do not invent anchors.
    assert data['section_ids'] == []
    assert len(data['headings']) == 63
    assert len(data['tables']) == 45
    assert len(data['media']) == 122  # six videos and 116 labelled inline SVGs
    assert sum(len(row) for table in data['tables'] for row in table['rows']) == 1588
    assert sum(cell.get('tagged') == 'declared-status'
               for table in data['tables'] for row in table['rows'] for cell in row) > 0


@pytest.fixture
def baseline():
    reports = os.environ.get('SCALDP_RESULTS_BASELINE')
    if not os.environ.get('SCALDP_RUN_TABLE') or not reports:
        pytest.skip('results regression needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE')
    return Path(reports)


@pytest.mark.results_regression
def test_fixture_exactly_extracts_10_28_brief(baseline):
    source = (baseline / '2026-10-28-results-brief/index.html').read_text()
    expected = json.loads(FIXTURE.read_text())
    assert extract_elements(source) == expected
    assert_brief_parity(source, expected)


def _source_literal(source, name):
    """Read controller declarations without executing the hub's builder."""
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in statement.targets):
            return ast.literal_eval(statement.value)
    raise AssertionError(f'brief source has no {name}')


@pytest.mark.results_regression
def test_claim_thresholds_reproduce_10_28_headings(baseline, tmp_path):
    coll = baseline / '2026-10-27-results-collection'
    build = (baseline / '2026-10-28-results-brief/build.py').read_text()
    answers = pd.read_csv(coll / 'hypothesis-answers.csv', float_precision='round_trip')
    answered = _source_literal(build, 'ANSWERED')
    lambda_only = _source_literal(build, 'LAMBDA_ONLY')
    outstanding = _source_literal(build, 'OUTSTANDING')
    waits = answers.loc[answers.verdict.str.startswith('not answerable') & ~answers.question.isin(answered)]
    # Adapt source rows to A4's declared F0 columns, preserving question/result separation.
    pending = pd.DataFrame([{'question': r.question, 'result': None, 'status': 'not answerable / pending',
                             'lambda_only': r.question in lambda_only, 'outstanding': outstanding[r.question]}
                            for r in waits.itertuples()])
    legacy_pending = pd.read_csv(coll / 'pending.csv', float_precision='round_trip')
    legacy_pending['question'] = None
    legacy_pending['lambda_only'] = False
    pending = pd.concat([pending, legacy_pending], ignore_index=True)
    training = pd.read_csv(baseline / '2026-10-27-results-render/training-series.csv', float_precision='round_trip')
    # Keep mean rows so the declaration, rather than the fixture, selects seeds.
    training = training.rename(columns={'weight': 'lambda', 'metric': 'key'})
    tables = {
        ('results_threshold_crossings', 'crossings'): pd.read_csv(coll / 'sample-efficiency/crossings.csv', float_precision='round_trip'),
        ('results_matrix_views', 'sweep-tables'): pd.read_csv(coll / 'summaries.csv', float_precision='round_trip'),
        ('results_telemetry', 'training-series'): training,
        ('results_verdicts', 'pending'): pending,
    }
    bundle = make_bundle(tmp_path / 'bundle', tables)
    scope = parse_scope(synthetic_scope_data(conditions=['stairs', 'slopes', 'rough', 'mixed', 'waves']), '0' * 64)
    bundle = replace(bundle, scope=scope)
    claims = ClaimBook.load(ROOT / 'configs/results/claims.yaml')
    adapt = lambda t: t.replace('Gaussian KD', 'Gaussian loss').replace('; AM scores', '; reward scores')
    expected_headings = Counter(adapt(h['text']) for h in json.loads(FIXTURE.read_text())['headings'])
    for claim in claims.claims:
        result = claims.evaluate(bundle, claim.claim_id)
        assert result.passed, (claim.claim_id, result.values)
        assert expected_headings[result.heading] == 1
    assert claims.warnings() == []
    # A changed condition invalidates the Gaussian-AM universal claim.
    changed = replace(bundle, scope=replace(scope, conditions=('stairs', 'mixed-noslopes'),
                                           scope_id='no-slopes', headline_condition='mixed-noslopes'))
    assert not claims.evaluate(changed, 'sweep-heading').passed
    assert claims.heading(changed, 'sweep-heading') == 'Return across teacher weights'
