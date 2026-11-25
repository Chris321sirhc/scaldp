"""RN3 sections 3–4: artifact display, scoped ordering and gated real parity."""
from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re

import pandas as pd
import pytest

from scripts.results.extract_brief_elements import Document, assert_brief_parity, extract_elements, normalized
from scaldp.analysis import registry
from scaldp.analysis.analyses import RUNNERS
from scaldp.analysis.analyses.base import AnalysisOutput, TableArtifact, table_payload
from scaldp.analysis.request import AnalysisRequest, RunTableInput
from scaldp.analysis.results.scope import load_scope
from scaldp.analysis.results.synthetic import synthetic_frames, synthetic_scope_data, write_synthetic
from scaldp.analysis.runner import build_analysis_bundle
from scaldp.reporting.results import Bundle, BundleError, ClaimBook, render_page
from scaldp.reporting.results.sections.lambda_table import SECTION as LAMBDA
from scaldp.reporting.results.sections.matrix import CPE, METRICS, NR, SECTION as MATRIX

ROOT = Path(__file__).resolve().parents[2]
ANALYSES = ('results_matrix_views', 'results_lambda_selection', 'results_teacher_reference')


def synthetic_tables(conditions=('mixed', 'waves')):
    cells, selections, agreement, teachers = [], [], [], []
    for condition in conditions:
        for metric, _, _, _ in METRICS:
            teachers.append(dict(condition=condition, metric=metric, terrain_row='equal-row mean', value=4.25))
            for student in ('gaussian', 'trudi'):
                for arm, weights in (('zero', (0.,)), ('kd', (.005, .01, .02)), ('am', (.1, 1., 10.))):
                    for weight in weights:
                        cell = dict(student=student, arm=arm, condition=condition, metric=metric,
                                    seed0=1., seed1=2., seed2=3., iqm=2., ci95_low=1., ci95_high=3.,
                                    delta_vs_zero=0. if arm == 'zero' else -.125,
                                    teacher_value=4.25, unit='native_reward' if metric == NR else 'ratio',
                                    **{'lambda': weight})
                        cells.append(cell)
                        if arm != 'zero':
                            selections.append({**cell, 'best_lambda': weights[-1], 'selected_lambda': weights[0],
                                               'status': 'candidate', 'reason': 'overlaps best'})
                            if metric == NR:
                                for view in ('sign', 'spread'):
                                    agreement.append(dict(student=student, arm=arm, condition=condition,
                                                          view=view, nr_delta=-.125, cpe_delta=.234,
                                                          nr_move='down', cpe_move='flat' if view == 'spread' else 'up',
                                                          agreement_label='producer <label>',
                                                          agreement_class='flat' if view == 'spread' else 'mixed',
                                                          **{'lambda': weight}))
    return {('results_matrix_views', 'matrix-cells'): pd.DataFrame(cells),
            ('results_matrix_views', 'agreement'): pd.DataFrame(agreement),
            ('results_lambda_selection', 'lambda-selection'): pd.DataFrame(selections),
            ('results_teacher_reference', 'teacher-reference'): pd.DataFrame(teachers)}


def synthetic_bundle(tmp_path, monkeypatch, tables=None, scope=None):
    """Use the real F0 request, runner and artifact writer with test-only producers."""
    tables = synthetic_tables() if tables is None else tables
    data = synthetic_scope_data(conditions=['mixed', 'waves'], required_corrections={},
                                headline_condition='mixed') if scope is None else scope
    frames = synthetic_frames()
    if 'mixed-noslopes' in data['conditions']:
        frames['evals'].loc[frames['evals'].condition == 'mixed', 'condition'] = 'mixed-noslopes'
    path, sha, scope_path = write_synthetic(tmp_path / 'input', frames=frames, scope=data)
    for analysis in ANALYSES:
        artifacts = {artifact: frame for (owner, artifact), frame in tables.items() if owner == analysis}
        spec = registry.REGISTRY[analysis]
        monkeypatch.setitem(registry.REGISTRY, analysis,
                            replace(spec, outputs=tuple(a for a in spec.outputs if a.artifact_id in artifacts)))
        def run(ctx, name=analysis, frames=artifacts):
            output = AnalysisOutput(analysis=name)
            for artifact, frame in frames.items():
                rows = frame.assign(scope_id=data['scope_id']).to_dict('records')
                payload = table_payload(ctx=ctx, analysis=name, run_id=None, frames=[], metadata={'rows': rows})
                output.tables.append(TableArtifact(artifact, payload, rows))
            return output
        monkeypatch.setitem(RUNNERS, analysis, run)
    request = AnalysisRequest(analyses=list(ANALYSES), selector=None, output_dir=tmp_path / 'bundle',
                              run_table=RunTableInput(path, sha, scope_path))
    result = build_analysis_bundle(request)
    assert result.exit_code == 0, result.bundle.get('warnings')
    return Bundle.load(result.output_dir, load_scope(scope_path))


def render(bundle):
    return LAMBDA.render(bundle, ClaimBook(())) + MATRIX.render(bundle, ClaimBook(()))


def test_sections_render_through_f0_and_page(tmp_path, monkeypatch):
    bundle = synthetic_bundle(tmp_path, monkeypatch)
    out = tmp_path / 'index.html'
    assert render_page(bundle, out, sections=(LAMBDA, MATRIX), claims=ClaimBook(())) == []
    page = out.read_text()
    elements = extract_elements(page)
    assert elements['section_ids'] == ['sec-lambda', 'sec-matrix']
    assert len(elements['tables']) == 5
    assert 'producer &lt;label&gt;' in page
    assert '24 treatment cells: 24 disagree.' in page
    assert '24 treatment cells: 24 one or both flat.' in page
    assert 'NR Δ -0.12 ↓' in page and 'CPE Δ +0.234 ·' in page
    assert all(f'id="{prefix}-{view}"' in page for prefix, views in
               (('lm', ('nr', 'cpe', 'both')), ('mm', ('nr', 'cpe', 'sign', 'spread'))) for view in views)
    assert page.count('reference 4.250 (equal-row mean)') == 4
    assert '<span class="lv m-nr pick">' in page
    assert '<circle' in page and '<path' in page


def test_scope_order_labels_and_headline_are_used(tmp_path, monkeypatch):
    tables = synthetic_tables(('mixed-noslopes', 'stairs', 'waves'))
    data = synthetic_scope_data(conditions=['waves', 'mixed-noslopes', 'stairs'], required_corrections={},
                                headline_condition='mixed-noslopes',
                                condition_labels={'waves': 'Waves <last>', 'mixed-noslopes': 'Mixed without slopes'})
    bundle = synthetic_bundle(tmp_path, monkeypatch, tables, data)
    page = render(bundle)
    assert '3. λ candidates on Mixed without slopes (D7.3)' in page
    assert 'Routed teacher reference on Mixed without slopes' in page
    assert '<th>Waves &lt;last&gt;</th><th>Mixed without slopes</th><th>stairs</th>' in page
    assert '<th>slopes</th>' not in page
    assert '36 treatment cells' in page


def test_uses_selected_lambda_without_recomputing_best(tmp_path, monkeypatch):
    tables = synthetic_tables()
    frame = tables[('results_lambda_selection', 'lambda-selection')]
    frame.loc[frame.arm == 'kd', 'selected_lambda'] = .01
    page = render(synthetic_bundle(tmp_path, monkeypatch, tables))
    table = extract_elements(page)['tables'][0]
    assert table['rows'][1][-1]['text'] == 'λ 0.01 λ 0.01'


def test_refusal_is_visible_and_not_outlined(tmp_path, monkeypatch):
    tables = synthetic_tables()
    frame = tables[('results_lambda_selection', 'lambda-selection')]
    frame.loc[:, 'status'] = 'refused'
    frame.loc[:, 'selected_lambda'] = float('nan')
    frame.loc[:, 'reason'] = 'fewer than two seeds <2'
    page = LAMBDA.render(synthetic_bundle(tmp_path, monkeypatch, tables), ClaimBook(()))
    assert 'refused: fewer than two seeds &lt;2' in page
    assert 'm-nr pick' not in page


@pytest.mark.parametrize('fault', ('duplicate', 'missing_condition', 'nonfinite', 'missing_teacher', 'bad_move'))
def test_bad_matrix_artifacts_are_refused(tmp_path, monkeypatch, fault):
    tables = synthetic_tables()
    key = ('results_matrix_views', 'matrix-cells')
    frame = tables[key]
    if fault == 'duplicate':
        tables[key] = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    elif fault == 'missing_condition':
        tables[key] = frame.drop(index=0)
    elif fault == 'nonfinite':
        frame.loc[0, 'seed0'] = float('nan')
    elif fault == 'missing_teacher':
        key = ('results_teacher_reference', 'teacher-reference')
        tables[key] = tables[key].iloc[1:]
    else:
        tables[('results_matrix_views', 'agreement')].loc[0, 'nr_move'] = 'guess'
    bundle = synthetic_bundle(tmp_path, monkeypatch, tables)
    with pytest.raises(BundleError):
        MATRIX.render(bundle, ClaimBook(()))


def test_zero_range_has_finite_geometry(tmp_path, monkeypatch):
    tables = synthetic_tables()
    frame = tables[('results_matrix_views', 'matrix-cells')]
    frame.loc[:, ['seed0', 'seed1', 'seed2', 'iqm', 'delta_vs_zero']] = 0.
    page = MATRIX.render(synthetic_bundle(tmp_path, monkeypatch, tables), ClaimBook(()))
    assert 'cx="80.00"' in page
    assert 'nan' not in page and 'inf' not in page


def test_teacher_reference_note_links_the_scan_comparison(tmp_path, monkeypatch):
    page = MATRIX.render(synthetic_bundle(tmp_path, monkeypatch), ClaimBook(()))
    assert page.count('href="hub:') == 2
    assert 'href="hub:planning/reports/final-results-data/tiered/index.html#supp-scan-comparison"' in page
    assert 'href="hub:planning/reports/2026-10-28-scan-cohort/report.md"' in page


def tallies(source):
    return [normalized(node.text()).replace('KD/AM cells:', 'treatment cells:')
            for node in Document(source).root.walk()
            if node.tag == 'p' and ('KD/AM cells:' in node.text() or 'treatment cells:' in node.text())]


@pytest.mark.results_regression
def test_real_sections_3_4_match_brief(tmp_path):
    table = os.environ.get('SCALDP_RUN_TABLE')
    baseline = os.environ.get('SCALDP_RESULTS_BASELINE')
    if not table or not baseline:
        pytest.skip('results regression needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE')
    absent = [name for name in ANALYSES if find_spec(f'scaldp.analysis.analyses.{name}') is None]
    if absent:
        pytest.skip('producer analyses not landed: ' + ', '.join(absent))
    import hashlib
    path = Path(table)
    scope_path = ROOT / 'configs/results/scopes/full.yaml'
    request = AnalysisRequest(analyses=list(ANALYSES), selector=None, output_dir=tmp_path / 'real',
                              run_table=RunTableInput(path, hashlib.sha256(path.read_bytes()).hexdigest(), scope_path))
    result = build_analysis_bundle(request)
    assert result.exit_code == 0, result.bundle.get('warnings')
    bundle = Bundle.load(result.output_dir, load_scope(scope_path))
    page = render(bundle)
    fixture = json.loads((ROOT / 'tests/results/fixtures/brief-elements.json').read_text())

    def repl_arm(m):
        student = 'TruDi' if m.group(1).lower() == 'trudi' else 'Gaussian'
        arm = 'loss' if m.group(2) == 'KD' else 'reward'
        return f'{student} · {arm} · λ={float(m.group(3)):g}'

    def adapt_matrix_cell(text):
        text = (text
            .replace('scratch (λ 0)', 'Base (λ = 0)')
            .replace('Gaussian KD', 'Gaussian loss')
            .replace('Gaussian AM', 'Gaussian reward')
            .replace('TruDi KD', 'TruDi loss')
            .replace('TruDi AM', 'TruDi reward')
            .replace('scratch arm', 'Base arm')
        )
        text = re.sub(r'gaussian · scratch · λ 0\.0', 'Gaussian · Base', text)
        text = re.sub(r'trudi · scratch · λ 0\.0', 'TruDi · Base', text)
        text = re.sub(r'(gaussian|trudi) · (KD|AM) · λ ([\d.]+)', repl_arm, text)
        return text

    def adapt_table(table):
        return {'rows': [[{**cell, 'text': adapt_matrix_cell(cell.get('text', ''))} for cell in row] for row in table['rows']]}

    headings = [
        {**entry, 'text': adapt_matrix_cell(entry['text'])}
        for entry in fixture['headings']
        if entry['text'].startswith(('3. λ', '4. Comparison', 'Cell: seed dots'))
    ]
    tables = [adapt_table(t) for t in fixture['tables'][17:22]]
    expected = {**fixture, 'section_ids': [], 'media': [], 'tables': tables, 'headings': headings}
    assert len(expected['headings']) == 3
    assert_brief_parity(page, expected)
    source = (Path(baseline) / '2026-10-28-results-brief/index.html').read_text()
    assert tallies(page) == tallies(source)
