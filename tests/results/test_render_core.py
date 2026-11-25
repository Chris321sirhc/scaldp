"""RN1 acceptance: F0 bundle access, closed predicates and neutral headings."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from scaldp.analysis.results.schema import parse_scope, read_yaml
from scaldp.analysis.results.synthetic import synthetic_scope_data
from scaldp.reporting.results import Bundle, BundleError, Claim, ClaimBook, ClaimCheck, ClaimError, SECTIONS, render_page
from scaldp.reporting.results.claims import evaluate_predicate

ROOT = Path(__file__).resolve().parents[2]


def make_bundle(root, tables=None):
    """Write F0's two-level manifest, not the abandoned RN1 draft format."""
    root.mkdir(parents=True, exist_ok=True)
    record = {'schema_version': 'analysis-bundle/v1', 'analyses': [], 'artifacts': []}
    for (analysis, artifact), frame in (tables or {}).items():
        entry = next((x for x in record['analyses'] if x['name'] == analysis), None)
        if entry is None:
            entry = {'name': analysis, 'status': 'available', 'artifacts': []}
            record['analyses'].append(entry)
        path = root / f'{analysis}-{artifact}.csv'
        frame.to_csv(path, index=False)
        entry['artifacts'].append({'artifact_id': artifact, 'media': 'csv', 'status': 'available'})
        record['artifacts'].append({'analysis': analysis, 'artifact_id': artifact, 'media': 'csv',
                                    'status': 'available', 'relative_path': path.name,
                                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / 'analyses.json').write_text(json.dumps(record))
    return Bundle.load(root, parse_scope(synthetic_scope_data(conditions=['mixed', 'waves'], headline_condition='mixed'), '0' * 64))


@pytest.fixture
def bundle(tmp_path):
    return make_bundle(tmp_path, {('results_matrix_views', 'sweep-tables'): pd.DataFrame([
        {'condition': c, 'lambda': weight, 'iqm': value, 'student': 'gaussian', 'arm': 'am'}
        for c in ('mixed', 'waves') for weight, value in ((1, 2), (10, 3))
    ])})


def test_real_f0_bundle_loads(tmp_path):
    from . import test_runner_run_table as fixture
    from scaldp.analysis.runner import build_analysis_bundle
    case = fixture.RunTableRunnerTests('test_probe_runs_through_the_bundle')
    case.setUp()
    try:
        request = case._request()
        result = build_analysis_bundle(request)
        assert result.exit_code == 0
        scope = parse_scope(read_yaml(request.run_table.scope), '0' * 64)
        loaded = Bundle.load(result.output_dir, scope)
        assert len(loaded.table(fixture.PROBE, 'probe')) == 11
    finally:
        case.doCleanups()


def test_round_trip_table(bundle):
    assert bundle.table('results_matrix_views', 'sweep-tables')['iqm'].tolist() == [2, 3, 2, 3]


@pytest.mark.parametrize('mutation', ['unlisted', 'analysis_status', 'artifact_status', 'file_status',
                                       'missing_file_record', 'duplicate', 'hash', 'traversal', 'absolute', 'symlink'])
def test_refuses_unlisted_or_invalid_file(bundle, tmp_path, mutation):
    entry = bundle.record['artifacts'][0]
    if mutation == 'unlisted':
        bundle.record['analyses'][0]['artifacts'].clear()
    elif mutation == 'analysis_status':
        bundle.record['analyses'][0]['status'] = 'error'
    elif mutation == 'artifact_status':
        bundle.record['analyses'][0]['artifacts'][0]['status'] = 'unavailable'
    elif mutation == 'file_status':
        entry['status'] = 'error'
    elif mutation == 'missing_file_record':
        bundle.record['artifacts'].clear()
    elif mutation == 'duplicate':
        bundle.record['artifacts'].append(dict(entry))
    elif mutation == 'hash':
        (bundle.root / entry['relative_path']).write_text('modified\n')
    elif mutation == 'traversal':
        entry['relative_path'] = '../outside.csv'
    elif mutation == 'absolute':
        entry['relative_path'] = '/tmp/outside.csv'
    elif mutation == 'symlink':
        outside = tmp_path.parent / f'{tmp_path.name}-outside.csv'
        outside.write_text('value\n1\n')
        (tmp_path / 'link.csv').symlink_to(outside)
        entry['relative_path'] = 'link.csv'
    with pytest.raises(BundleError):
        bundle.table('results_matrix_views', 'sweep-tables')


def test_figure_uses_manifest_media(bundle):
    path = bundle.root / 'plot.svg'
    path.write_text('<svg/>')
    bundle.record['analyses'][0]['artifacts'].append({'artifact_id': 'plot', 'media': 'svg', 'status': 'available'})
    bundle.record['artifacts'].append({'analysis': 'results_matrix_views', 'artifact_id': 'plot', 'media': 'svg',
                                     'status': 'available', 'relative_path': path.name,
                                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    assert bundle.figure('results_matrix_views', 'plot', '.svg') == path
    for ext in ('png', '../svg', 'csv'):
        with pytest.raises(BundleError):
            bundle.figure('results_matrix_views', 'plot', ext)


def test_wrong_scope_refused(tmp_path):
    b = make_bundle(tmp_path, {('a', 't'): pd.DataFrame({'scope_id': ['other'], 'value': [1]})})
    with pytest.raises(BundleError, match='scope_id'):
        b.table('a', 't')


@pytest.mark.parametrize('predicate,args,passed', [
    ('all_conditions_argmax', {'over': 'lambda', 'value': 'iqm', 'expect': 10}, True),
    ('all_conditions_argmax', {'over': 'lambda', 'value': 'iqm', 'expect': 1}, False),
    ('range_within', {'over': 'lambda', 'value': 'iqm', 'max_range': 1}, True),
    ('range_within', {'over': 'lambda', 'value': 'iqm', 'max_range': .99}, False),
    ('group_above_others', {'group': {'lambda': 10}, 'value': 'iqm', 'margin': .99}, True),
    ('group_above_others', {'group': {'lambda': 10}, 'value': 'iqm', 'margin': 1}, False),
    ('rows_count', {'count': 4}, True),
    ('rows_count', {'count': None}, True),
    ('rows_count', {'count': 3}, False),
])
def test_predicates(bundle, predicate, args, passed):
    assert evaluate_predicate(bundle, predicate, {'artifact': 'sweep-tables', **args})[0] is passed


def test_ranges_are_per_condition(bundle):
    frame = bundle.table('results_matrix_views', 'sweep-tables')
    frame.loc[frame.condition == 'waves', 'iqm'] += 100
    b = make_bundle(bundle.root / 'offset', {('results_matrix_views', 'sweep-tables'): frame})
    assert evaluate_predicate(b, 'range_within', {'artifact': 'sweep-tables', 'over': 'lambda',
                                               'value': 'iqm', 'max_range': 1})[0]


def test_list_selector_keeps_all_seeds_and_excludes_repeated_means(tmp_path):
    frame = pd.DataFrame({
        'seed': ['0', '1', '2', 'mean', 'mean'],
        'run_id': ['s0', 's1', 's2', 'arithmetic mean', 'arithmetic mean'],
        'value': [0., 1., 2., 100., 200.],
    })
    bundle = make_bundle(tmp_path, {('results_telemetry', 'training-series'): frame})
    args = {'artifact': 'training-series', 'over': 'run_id', 'value': 'value', 'max_range': 2,
            'where': {'seed': ['0', '1', '2']}}
    assert evaluate_predicate(bundle, 'range_within', args) == (True, {'max_range_seen': 2.})
    for expected, count in [(['0', '1', '2'], 3), ([], 0), ('1', 1)]:
        assert evaluate_predicate(bundle, 'rows_count', {
            'artifact': 'training-series', 'where': {'seed': expected}, 'count': count,
        }) == (True, {'n': count})


@pytest.mark.parametrize('fault', ['missing_over', 'duplicate_over', 'missing_condition', 'nan', 'missing_rows'])
def test_range_dimension_is_checked(bundle, fault):
    frame = bundle.table('results_matrix_views', 'sweep-tables')
    if fault == 'missing_over':
        frame = frame.drop(columns='lambda')
    elif fault == 'duplicate_over':
        frame = pd.concat([frame, frame.iloc[:1]])
    elif fault == 'missing_condition':
        frame = frame.drop(columns='condition')
    elif fault == 'nan':
        frame.loc[0, 'iqm'] = float('nan')
    else:
        frame = frame.loc[frame.condition != 'waves']
    b = make_bundle(bundle.root / fault, {('results_matrix_views', 'sweep-tables'): frame})
    args = {'artifact': 'sweep-tables', 'over': 'lambda', 'value': 'iqm', 'max_range': 1}
    if fault in {'missing_over', 'duplicate_over', 'missing_condition'}:
        with pytest.raises(ClaimError):
            evaluate_predicate(b, 'range_within', args)
    else:
        assert not evaluate_predicate(b, 'range_within', args)[0]


def test_crossing_predicates_use_f0_owner(tmp_path):
    frame = pd.DataFrame({'fraction': [.7, .9, .9], 'censored': [False, False, True],
                          'student': ['trudi', 'gaussian', 'trudi'], 'arm': ['am', 'kd', 'am']})
    b = make_bundle(tmp_path, {('results_threshold_crossings', 'crossings'): frame})
    assert evaluate_predicate(b, 'count_crossing', {'fraction': .9}) == (True, {'crossed': 1, 'total': 2})
    args = {'fraction': .9, 'group': {'student': 'gaussian', 'arm': 'kd'}, 'count': 1}
    assert evaluate_predicate(b, 'only_group_crosses', args)[0]
    args['count'] = 2
    assert not evaluate_predicate(b, 'only_group_crosses', args)[0]


def test_missing_censor_flag_is_not_a_crossing(tmp_path):
    b = make_bundle(tmp_path, {('results_threshold_crossings', 'crossings'):
                              pd.DataFrame({'fraction': [.9], 'censored': [None]})})
    with pytest.raises(ClaimError, match='boolean'):
        evaluate_predicate(b, 'count_crossing', {'fraction': .9})


def test_failed_claim_neutral_and_warning(bundle, tmp_path):
    claims = ClaimBook((Claim('test', 'Untrue <claim>', 'Reference <values>',
                              (ClaimCheck('rows_count', {'artifact': 'sweep-tables', 'count': 99}),)),))
    class Example:
        section_id = 'sec-hypotheses'
        def render(self, bundle, claims):
            import html
            return '<h2>' + html.escape(claims.heading(bundle, 'test')) + '</h2>'
    out = tmp_path / 'page.html'
    warnings = render_page(bundle, out, sections=[Example()], claims=claims)
    page = out.read_text()
    assert len(warnings) == 1
    assert 'Reference &lt;values&gt;' in page and 'Untrue' not in page
    assert 'claim-warnings' in page and 'claim test failed' in page
    assert 'Scope <code>synthetic</code>' in page
    assert 'getElementById("theme")' in page
    assert '#mm-cpe:checked' in page
    assert render_page(bundle, out, sections=[], claims=claims) == []


def test_section_cannot_open_unlisted_file(bundle, tmp_path):
    (bundle.root / 'secret.csv').write_text('value\n123\n')
    class Example:
        section_id = 'sec-detail'
        def render(self, bundle, claims):
            return bundle.table('results_matrix_views', 'secret').to_html()
    with pytest.raises(BundleError):
        render_page(bundle, tmp_path / 'page.html', sections=[Example()])


def test_bundle_claim_file_does_not_override_config(bundle, tmp_path):
    (bundle.root / 'claims.yaml').write_text('invalid: bundle override')
    assert render_page(bundle, tmp_path / 'page.html', sections=[]) == []


def test_claim_results_do_not_leak_across_scopes(bundle):
    claims = ClaimBook((Claim('count', '{n}', 'neutral', (ClaimCheck('rows_count',
                        {'artifact': 'sweep-tables', 'where': {'condition': 'waves'}, 'count': 2}),)),))
    assert claims.heading(bundle, 'count') == '2'
    other = make_bundle(bundle.root / 'other', {('results_matrix_views', 'sweep-tables'):
                                               pd.DataFrame({'condition': ['mixed']})})
    other = replace(other, scope=replace(other.scope, scope_id='no-waves'))
    assert claims.heading(other, 'count') == 'neutral'


def test_claims_closed_schema(tmp_path):
    path = tmp_path / 'claims.yaml'
    path.write_text('schema_version: results-claims/v1\nclaims:\n  - id: x\n    text: x\n    neutral: y\n    check: invented\n    args: {}\n')
    with pytest.raises(ClaimError):
        ClaimBook.load(path)
    with pytest.raises(ClaimError):
        evaluate_predicate(None, 'rows_count', {'artifact': 'pending', 'invented': 1})
    assert len(ClaimBook.load(ROOT / 'configs/results/claims.yaml').claims) == 4


def test_section_order():
    assert SECTIONS == ('hypotheses', 'kd_vs_base', 'lambda_table', 'matrix', 'clips', 'detail', 'appendix')


def test_sections_load_in_order_and_only_missing_modules_are_skipped(monkeypatch):
    from types import ModuleType
    from scaldp.reporting.results import sections
    modules = {}
    for name in SECTIONS:
        module = ModuleType(f'scaldp.reporting.results.sections.{name}')
        module.SECTION = object()
        modules[module.__name__] = module
    def load(name):
        if name not in modules:
            raise ModuleNotFoundError(name=name)
        return modules[name]
    monkeypatch.setattr(sections, 'import_module', load)
    assert list(sections.load_sections()) == [module.SECTION for module in modules.values()]
    modules.pop('scaldp.reporting.results.sections.appendix')
    assert len(list(sections.load_sections())) == 6
    del modules['scaldp.reporting.results.sections.hypotheses'].SECTION
    with pytest.raises(ValueError, match='must expose SECTION'):
        list(sections.load_sections())


def test_section_dependency_import_error_is_not_swallowed(monkeypatch):
    from scaldp.reporting.results import sections
    def broken(name):
        raise ModuleNotFoundError('missing section dependency', name='another_dependency')
    monkeypatch.setattr(sections, 'import_module', broken)
    with pytest.raises(ModuleNotFoundError, match='missing section dependency'):
        list(sections.load_sections())
