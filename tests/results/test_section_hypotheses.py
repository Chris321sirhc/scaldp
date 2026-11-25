"""RN2: synthetic artifact rendering and gated 10-28 element parity."""
from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
import json
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

from scripts.results.extract_brief_elements import assert_brief_parity
from scaldp.reporting.results import Bundle, BundleError, render_page
from scaldp.reporting.results.sections.hypotheses import SECTION as HYPOTHESES, NR, CPE, interval_class
from scaldp.reporting.results.sections.kd_vs_base import SECTION as KD
from .test_render_core import ROOT, make_bundle
from .test_brief_parity import _source_literal


def book(hypotheses=None):
    return {'hypotheses': hypotheses or [
        {'id': 'H1', 'wording': 'Does KD help?', 'test': 'loss minus Base', 'family': 'H1 scoped'},
        {'id': 'H1a', 'wording': 'Do experts matter?', 'test': 'pending comparison', 'family': None},
        {'id': 'H2', 'wording': 'Does diffusion help?', 'test': 'TruDi minus Gaussian', 'family': 'H2 scoped'},
    ], 'verdict_rule': {
        'classes': [{'id': 'supported', 'display': 'supported', 'legend': 'above'},
                    {'id': 'mixed', 'display': 'mixed', 'legend': 'mixed'},
                    {'id': 'inconclusive', 'display': 'mixed', 'legend': 'includes zero'},
                    {'id': 'against', 'display': 'against', 'legend': 'below'}],
        'not_answerable': {'display': 'pending', 'legend': 'needs data'},
        'not_in_scope': {'display': 'not in scope', 'legend': 'outside scope'}}}


def attach(bundle, metadata):
    entry = next(e for e in bundle.record['analyses'] if e['name'] == 'results_verdicts')
    entry['metadata'] = metadata
    return bundle


def tables():
    answers = [{'question': 'H1 scoped / gaussian', 'conditions': c, 'metric': m,
                'verdict': 'supported', 'direction': 'owner direction', 'effect_range': 'owner range',
                'declared': False} for c in ('mixed', 'waves') for m in (NR, CPE)]
    pairs = [{'hypothesis': 'H2 scoped', 'condition': 'mixed',
              'comparison': 'trudi/kd/0.005 minus gaussian/kd/0.005',
              'estimate': 2., 'ci95_low': -1., 'ci95_high': 3.}]
    return {
        ('results_verdicts', 'hypothesis-answers'): pd.DataFrame(answers),
        ('results_verdicts', 'pending'): pd.DataFrame([{'question': 'H1a.1', 'outstanding': 'waiting <job>',
                                                     'as_of': '2026-10-31', 'attributed_to': 'controller'}]),
        ('results_contrasts', 'contrasts'): pd.DataFrame(pairs),
        ('results_contrasts', 'quality-differences'): pd.DataFrame([{**r, 'metric': CPE} for r in pairs]),
        ('results_threshold_crossings', 'headline-crossings'): pd.DataFrame([
            {'student': 'gaussian', 'arm': 'kd', 'lambda': .005, 'seed': seed, 'fraction': .8,
             'threshold': 40., 'censored': seed == 1, 'censored_at': 150., 'crossing_transitions': 50.,
             'early_window_crossing': seed == 0, 'comparability_note': 'runtime <note>'} for seed in (0, 1)]),
        ('results_matrix_views', 'kd-vs-base'): pd.DataFrame([
            {'student': 'gaussian', 'lambda': .005, 'condition': c, 'metric': m,
             'estimate': 1.23456, 'ci95_low': -.3, 'ci95_high': 2.3, 'interval_class': 'against'}
            for c in ('mixed', 'waves') for m in (NR, CPE)])}


@pytest.fixture
def synthetic_bundle(tmp_path):
    return attach(make_bundle(tmp_path / 'bundle', tables()), book())


def render(bundle, tmp_path):
    path = tmp_path / 'index.html'
    assert render_page(bundle, path, sections=[HYPOTHESES, KD]) == []
    return path.read_text()


def test_synthetic_sections_render_owner_values_and_status(synthetic_bundle, tmp_path):
    output = render(synthetic_bundle, tmp_path)
    assert 'owner direction' in output and 'owner range' in output
    assert 'waiting &lt;job&gt;' in output and '2026-10-31 · controller' in output
    assert 'censored at 150' in output and '50</b>' in output
    assert '1 / 2' in output and 'runtime &lt;note&gt;' in output
    assert 'not in scope' in output  # H2 has no owner answer rows
    assert 'vc-against"><span class="vbig">+1.2' in output  # uses A2 class verbatim
    assert '+1.235' in output  # CPE precision
    assert 'body:has(#hm-cpe:checked) #sec-kd-vs-base .hv-nr' in output
    assert output.index('1. Hypotheses') < output.index('2. Teacher loss')


def test_hypothesis_out_of_scope(synthetic_bundle, tmp_path):
    synthetic_bundle = replace(synthetic_bundle, scope=replace(synthetic_bundle.scope, conditions=('unseen',)))
    output = render(synthetic_bundle, tmp_path)
    assert '<th>unseen</th>' in output
    assert '>not in scope</td>' in output
    assert 'owner range' not in output


def test_metadata_required_and_literal_blocks_accepted(synthetic_bundle):
    entry = synthetic_bundle.record['analyses'][0]
    meta = entry.pop('metadata')
    with pytest.raises(BundleError, match='hypotheses and verdict_rule'):
        HYPOTHESES.render(synthetic_bundle, None)
    entry.update(meta)
    assert 'Does KD help?' in HYPOTHESES.render(synthetic_bundle, None)


def test_escaping_and_declared_rows(tmp_path):
    data = tables()
    frame = data[('results_verdicts', 'hypothesis-answers')]
    frame.loc[0, ['declared', 'question', 'evidence']] = [True, '<script>declared</script>', '<unsafe>']
    meta = book()
    meta['hypotheses'][0]['wording'] = '<img onerror=bad>'
    bundle = attach(make_bundle(tmp_path / 'bundle', data), meta)
    output = render(bundle, tmp_path)
    assert '<script>declared</script>' not in output
    assert '&lt;img onerror=bad&gt;' in output
    assert 'data-parity="declared-status"' in output
    assert '&lt;unsafe&gt;' in output


@pytest.mark.parametrize('lo,hi,expected', [(0, 1, 'mixed'), (-1, 0, 'mixed'), (.1, 1, 'supported'), (-2, -1, 'against')])
def test_pair_colour_boundary(lo, hi, expected):
    assert interval_class({'ci95_low': lo, 'ci95_high': hi}) == expected


def test_headline_rows_name_themselves_through_the_display_label_owner(tmp_path):
    data = tables()
    data[('results_verdicts', 'headline-contrasts')] = pd.DataFrame([
        {'question': 'H1 headline mixed', 'condition': c, 'comparison': 'gaussian KD − scratch',
         'metric': m, 'estimate': 1., 'ci95_low': .5, 'ci95_high': 1.5,
         'a_run_ids': 'synthetic.a', 'b_run_ids': 'synthetic.b', 'status': 'available'}
        for c in ('mixed', 'waves') for m in (NR, CPE)])
    data[('results_verdicts', 'hypothesis-answers')] = pd.concat([
        data[('results_verdicts', 'hypothesis-answers')],
        pd.DataFrame([{'question': 'H1 headline mixed', 'conditions': 'mixed', 'metric': NR,
                       'verdict': 'supported', 'direction': '1 above / 0 below / 0 include zero',
                       'effect_range': '1.0 to 1.0', 'interval_summary': 'envelope [0.5, 1.5]',
                       'contrast': 'trudi KD − AM', 'declared': False,
                       'evidence': 'headline-contrasts.csv:question=H1 headline mixed;condition=mixed'}])],
        ignore_index=True)
    output = render(attach(make_bundle(tmp_path / 'bundle', data), book()), tmp_path)
    assert 'H1 headline mixed: TruDi: loss − reward' in output
    assert 'Gaussian: loss − Base' in output
    assert 'trudi KD − AM' not in output
    assert 'gaussian KD − scratch' not in output
    assert '/ mixed · CPE' in output


def test_duplicate_cells_refused(tmp_path):
    data = tables()
    frame = data[('results_matrix_views', 'kd-vs-base')]
    data[('results_matrix_views', 'kd-vs-base')] = pd.concat([frame, frame.iloc[:1]])
    bundle = make_bundle(tmp_path / 'bundle', data)
    with pytest.raises(BundleError, match='duplicate KD cell'):
        KD.render(bundle, None)


def test_synthetic_artifacts_through_f0_runner(tmp_path, monkeypatch):
    from scaldp.analysis import registry
    from scaldp.analysis.analyses import RUNNERS
    from scaldp.analysis.analyses.base import AnalysisOutput, TableArtifact, table_payload
    from scaldp.analysis.request import AnalysisRequest, RunTableInput
    from scaldp.analysis.results.synthetic import write_synthetic
    from scaldp.analysis.results.scope import load_scope
    from scaldp.analysis.runner import build_analysis_bundle
    data = tables()
    names = list(dict.fromkeys(name for name, _ in data))
    for name in names:
        artifacts = {artifact for analysis, artifact in data if analysis == name}
        spec = registry.REGISTRY[name]
        monkeypatch.setitem(registry.REGISTRY, name, replace(
            spec, outputs=tuple(a for a in spec.outputs if a.artifact_id in artifacts)))
        def run(ctx, name=name):
            output = AnalysisOutput(analysis=name)
            for (analysis, artifact), frame in data.items():
                if analysis != name:
                    continue
                rows = frame.assign(scope_id='synthetic').to_dict('records')
                payload = table_payload(ctx=ctx, analysis=name, run_id=None, frames=[],
                                        metadata={'rows': rows})
                output.tables.append(TableArtifact(artifact, payload, rows))
            return output
        monkeypatch.setitem(RUNNERS, name, run)
    path, sha, scope_path = write_synthetic(tmp_path / 'table')
    result = build_analysis_bundle(AnalysisRequest(
        analyses=names, selector=None, output_dir=tmp_path / 'runner',
        run_table=RunTableInput(path, sha, scope_path)))
    assert result.exit_code == 0, result.bundle
    # F0 currently drops AnalysisOutput.metadata: inject A4 declarations only.
    # Artifact writing, manifest admission, file hashes and reading use the real runner.
    bundle = attach(Bundle.load(result.output_dir, load_scope(scope_path)), book())
    assert 'Does KD help?' in render(bundle, tmp_path)


@pytest.fixture
def baseline():
    if not os.environ.get('SCALDP_RUN_TABLE') or not os.environ.get('SCALDP_RESULTS_BASELINE'):
        pytest.skip('results regression needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE')
    return Path(os.environ['SCALDP_RESULTS_BASELINE'])


import re


def _adapt_table(table):
    is_kd_arm = any(cell.get('text') == 'KD arm' for cell in table['rows'][0])
    is_crossings = any(cell.get('text') == 'arm' for cell in table['rows'][0])
    rows = []
    for row in table['rows']:
        new_row = []
        for cell in row:
            text = cell.get('text', '')
            if is_kd_arm:
                text = (text
                    .replace('KD arm', 'Loss arm')
                    .replace('Gaussian KD', 'Gaussian loss')
                    .replace('TruDi KD', 'TruDi loss')
                )
            elif is_crossings:
                text = (text
                    .replace('Gaussian scratch', 'Gaussian · Base')
                    .replace('TruDi scratch', 'TruDi · Base')
                    .replace('Gaussian KD λ 0.005', 'Gaussian · loss · λ=0.005')
                    .replace('Gaussian KD λ 0.01', 'Gaussian · loss · λ=0.01')
                    .replace('Gaussian KD λ 0.02', 'Gaussian · loss · λ=0.02')
                    .replace('Gaussian AM λ 0.1', 'Gaussian · reward · λ=0.1')
                    .replace('Gaussian AM λ 1', 'Gaussian · reward · λ=1')
                    .replace('Gaussian AM λ 10', 'Gaussian · reward · λ=10')
                    .replace('TruDi KD λ 0.005', 'TruDi · loss · λ=0.005')
                    .replace('TruDi KD λ 0.01', 'TruDi · loss · λ=0.01')
                    .replace('TruDi KD λ 0.02', 'TruDi · loss · λ=0.02')
                    .replace('TruDi AM λ 0.1', 'TruDi · reward · λ=0.1')
                    .replace('TruDi AM λ 1', 'TruDi · reward · λ=1')
                    .replace('TruDi AM λ 10', 'TruDi · reward · λ=10')
                )
            else:
                m = re.match(r'G KD λ ([\d.]+) − G AM λ ([\d.]+)', text)
                if m:
                    text = f'Gaussian: loss λ={m.group(1)} − reward λ={m.group(2)}'
                m = re.match(r'T KD λ ([\d.]+) − T AM λ ([\d.]+)', text)
                if m:
                    text = f'TruDi: loss λ={m.group(1)} − reward λ={m.group(2)}'
                m = re.match(r'T KD λ ([\d.]+) − G KD λ ([\d.]+)', text)
                if m:
                    text = f'loss: TruDi λ={m.group(1)} − Gaussian λ={m.group(2)}'
                text = (text
                    .replace('scratch s0', 'Base s0')
                    .replace('Gaussian scratch0 / 3', 'Gaussian · Base0 / 3')
                    .replace('TruDi scratch0 / 3', 'TruDi · Base0 / 3')
                    .replace('Gaussian KD λ 0.0053 / 3', 'Gaussian · loss · λ=0.0053 / 3')
                    .replace('Gaussian KD λ 0.013 / 3', 'Gaussian · loss · λ=0.013 / 3')
                    .replace('Gaussian KD λ 0.023 / 3', 'Gaussian · loss · λ=0.023 / 3')
                    .replace('Gaussian AM λ 0.10 / 3', 'Gaussian · reward · λ=0.10 / 3')
                    .replace('Gaussian AM λ 10 / 3', 'Gaussian · reward · λ=10 / 3')
                    .replace('Gaussian AM λ 100 / 3', 'Gaussian · reward · λ=100 / 3')
                    .replace('TruDi KD λ 0.0050 / 3', 'TruDi · loss · λ=0.0050 / 3')
                    .replace('TruDi KD λ 0.011 / 3', 'TruDi · loss · λ=0.011 / 3')
                    .replace('TruDi KD λ 0.020 / 3', 'TruDi · loss · λ=0.020 / 3')
                    .replace('TruDi AM λ 0.10 / 3', 'TruDi · reward · λ=0.10 / 3')
                    .replace('TruDi AM λ 10 / 3', 'TruDi · reward · λ=10 / 3')
                    .replace('TruDi AM λ 102 / 3', 'TruDi · reward · λ=102 / 3')
                )
            new_row.append({**cell, 'text': text})
        rows.append(new_row)
    return {**table, 'rows': rows}


def _adapt_heading(h):
    text = (h['text']
        .replace('2. KD − base RL (scratch arm)', '2. Teacher loss − Base (λ = 0)')
        .replace('training from scratch', 'training from the Base (λ = 0) control')
        .replace('when the expert signal enters as a loss on the policy (KD) than as a penalty in the reward (action matching, AM).',
                 'when the expert signal enters as a teacher loss on the policy than as a teacher reward penalty.')
    )
    return {**h, 'text': text}


def expected_sections():
    raw = json.loads((ROOT / 'tests/results/fixtures/brief-elements.json').read_text())
    return {
        'schema_version': raw['schema_version'],
        'section_ids': [],
        'headings': [_adapt_heading(h) for h in raw['headings'][1:14]],
        'tables': [_adapt_table(t) for t in raw['tables'][:17]],
        'media': [],
    }


def legacy_bundle(tmp_path, baseline):
    """Adapt frozen CSVs into §3.4 columns; never run the hub's builder."""
    coll = baseline / '2026-10-27-results-collection'
    build = (baseline / '2026-10-28-results-brief/build.py').read_text()
    def read(path):
        return pd.read_csv(coll / path, float_precision='round_trip')
    answers = pd.concat([read('hypothesis-answers.csv').assign(metric=NR),
                         read('hypothesis-answers-cpe.csv').assign(metric=CPE)], ignore_index=True)
    outstanding = _source_literal(build, 'OUTSTANDING')
    pending = pd.DataFrame([{'question': q, 'outstanding': text} for q, text in outstanding.items()])
    kd = []
    for metric, frame in ((NR, read('contrasts.csv')), (CPE, read('quality-differences.csv'))):
        for row in frame.to_dict('records'):
            if row['hypothesis'] != 'H1 scoped' or row.get('metric', NR) != metric:
                continue
            student, _, weight = row['comparison'].split(' minus ')[0].split('/')
            kd.append({**row, 'student': student, 'lambda': float(weight), 'metric': metric,
                       'interval_class': interval_class(row)})
    bundle = make_bundle(tmp_path / 'bundle', {
        ('results_verdicts', 'hypothesis-answers'): answers,
        ('results_verdicts', 'pending'): pending,
        ('results_contrasts', 'contrasts'): read('contrasts.csv'),
        ('results_contrasts', 'quality-differences'): read('quality-differences.csv'),
        ('results_matrix_views', 'kd-vs-base'): pd.DataFrame(kd),
        ('results_threshold_crossings', 'headline-crossings'): read('sample-efficiency/headline-crossings.csv')})
    hypotheses = yaml.safe_load((ROOT / 'configs/results/hypotheses.yaml').read_text())['hypotheses']
    verdicts = _source_literal(build, 'VERDICTS')
    meta = book(hypotheses)
    meta['verdict_rule']['classes'] = [dict(zip(('id', 'display', 'legend'), v)) for v in verdicts[:-1]]
    meta['verdict_rule']['not_answerable'] = dict(zip(('display', 'legend'), verdicts[-1][1:]))
    scope = replace(bundle.scope, conditions=('stairs', 'slopes', 'rough', 'mixed', 'waves'))
    return attach(replace(bundle, scope=scope), meta)


@pytest.mark.results_regression
def test_sections_match_frozen_brief_via_contract_artifacts(baseline, tmp_path):
    """Checks display parity now, independently of the not-yet-landed producers."""
    output = render(legacy_bundle(tmp_path, baseline), tmp_path)
    assert_brief_parity(output, expected_sections())


@pytest.mark.results_regression
def test_real_producer_bundle_parity(baseline, tmp_path):
    """Runs once A2/A3/A4/A7 and their prerequisite A1 have landed."""
    analyses = ('results_final_rows', 'results_matrix_views', 'results_contrasts',
                'results_verdicts', 'results_threshold_crossings')
    if any(find_spec('scaldp.analysis.analyses.' + name) is None for name in analyses):
        pytest.skip('RN2 real producer parity awaits A1/A2/A3/A4/A7')
    from scaldp.analysis.hashing import sha256_file
    from scaldp.analysis.request import AnalysisRequest, RunTableInput
    from scaldp.analysis.results.scope import load_scope
    from scaldp.analysis.runner import build_analysis_bundle
    scope_path = ROOT / 'configs/results/scopes/full.yaml'
    table = Path(os.environ['SCALDP_RUN_TABLE'])
    request = AnalysisRequest(analyses=list(analyses), selector=None, output_dir=tmp_path / 'real',
                              run_table=RunTableInput(table, sha256_file(table)[0], scope_path))
    result = build_analysis_bundle(request)
    assert result.exit_code == 0, result.bundle.get('warnings')
    bundle = Bundle.load(result.output_dir, load_scope(scope_path))
    output = render(bundle, tmp_path)
    # The declared headline rows supersede the old pending rows. Protect every
    # unchanged pair table, crossing detail and KD-vs-base table exactly.
    expected = expected_sections()
    expected['tables'] = [expected['tables'][i] for i in (1, 3, 7, 8, 9, 10, 13, 14, 15, 16)]
    assert_brief_parity(output, expected)
    answers = bundle.table('results_verdicts', 'hypothesis-answers')
    selected = answers.loc[answers.question.isin(('H1 headline mixed', 'H1b selected weights', 'H2 headline mixed', 'teacher-vs-student'))]
    assert not selected.verdict.str.startswith('not answerable').any()
    assert 'weight-sensitive' in output
    assert 'descriptive observed-grid ordering' in output
