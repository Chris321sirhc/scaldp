"""Legacy assertions consume staged successors and refuse changed evidence."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.results.scope import load_scope
from scaldp.reporting.results.legacy_checks import evaluate, refuse_failed
from scaldp.reporting.results.publish import LEGACY_CHECK_NAMES


def write_csv(root, name, rows):
    with (root / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def state():
    return SimpleNamespace(scope=SimpleNamespace(
        legacy_checks={'counts': {'final run coverage': 1, 'all curve owner receipts pass': 1,
                                  'teacher rows keep their condition': 2},
                       'comparability_note_conditions': ['mixed']},
        headline_condition='mixed', rows=(0,), conditions=('mixed',), students=('trudi', 'gaussian'),
        required_corrections={}),
        runs=pd.DataFrame([dict(run_id='teacher', cohort='teacher-reference')]),
        evals=pd.DataFrame([dict(run_id='teacher', condition='mixed', terrain_row=0,
                                metric='task_return_v1', statistic='mean', value=12)]))


@pytest.mark.parametrize('bad', [False, True])
@pytest.mark.parametrize('family', ['counts', 'hashes', 'receipts', 'teacher', 'curves', 'catalogue', 'report'])
def test_family_accepts_evidence_and_detects_mutation(tmp_path, family, bad):
    st = state()
    source = tmp_path / 'summary.json'
    source.write_text('{}')
    digest = sha256_file(source)[0]
    owners = {}
    if family == 'counts':
        name = 'final run coverage'
        write_csv(tmp_path, 'row-metrics.csv', [dict(run_id='a'), dict(run_id='b' if bad else 'a')])
    elif family == 'hashes':
        name = 'all final summary hashes match'
        write_csv(tmp_path, 'row-metrics.csv', [dict(summary_path=str(source), summary_sha256=digest)])
        if bad:
            source.write_text('{"changed":true}')
    elif family == 'receipts':
        name = 'all curve owner receipts pass'
        write_csv(tmp_path, 'curve-rows.csv', [dict(student='gaussian', run_id='a', transitions=10,
                  terrain_row=0, source_sha256=digest)])
        write_csv(tmp_path, 'input-proof.csv', [dict(run_id='a', transitions=10, condition='mixed',
                  terrain_row=0, summary_sha256=digest, admission='refused' if bad else 'admitted')])
    elif family == 'teacher':
        name = 'teacher rows keep their condition'
        write_csv(tmp_path, 'teacher-reference.csv', [
            dict(metric='task_return_v1', condition='waves' if bad else 'mixed', terrain_row='0', value=12),
            dict(metric='task_return_v1', condition='mixed', terrain_row='equal-row mean', value=12)])
    elif family == 'curves':
        name = 'common-window fingerprints agree'
        write_csv(tmp_path, 'curve-rows.csv', [
            dict(student='gaussian', transitions=10, terrain_row=0, fingerprint='a'),
            dict(student='gaussian', transitions=10, terrain_row=0, fingerprint='b' if bad else 'a')])
        (tmp_path / 'curve-comparability.json').write_text(json.dumps({'data': {'common_window': [10]}}))
    elif family == 'catalogue':
        name = 'catalogue file F1'
        write_csv(tmp_path, 'catalogue-map.csv', [dict(id='F1', file='summaries.csv')])
        owners['summaries.csv'] = ('analysis', 'summaries')
        if not bad:
            (tmp_path / 'summaries.csv').write_text('value\n1\n')
    else:
        name = 'all sections complete'
        (tmp_path / 'index.html').write_text('<style>Collection in progress</style><h1>Results</h1>'
                                           + ('<p>Collection in progress</p>' if bad else '<table></table>'))
    checks, _, coverage = evaluate([name], tmp_path, owners, st, tmp_path)
    assert checks[name] is (not bad)
    assert coverage[name]['status'] == 'evaluated'
    if bad:
        with pytest.raises(ValueError, match=name):
            refuse_failed(checks, coverage)
    else:
        refuse_failed(checks, coverage)


def test_refusal_names_every_failure(tmp_path):
    st = state()
    names = ['final run coverage', 'all final summary hashes match']
    checks, _, coverage = evaluate(names, tmp_path, {}, st, tmp_path)
    with pytest.raises(ValueError) as error:
        refuse_failed(checks, coverage)
    assert all(name in str(error.value) for name in names)


def test_all_names_have_final_coverage_even_when_inputs_missing(tmp_path):
    st = state()
    # All configured count expectations are required, never inferred from observations.
    st.scope.legacy_checks['counts'] = load_scope(Path('configs/results/scopes/full.yaml')).legacy_checks['counts']
    checks, omitted, coverage = evaluate(LEGACY_CHECK_NAMES, tmp_path, {}, st, tmp_path)
    assert len(coverage) == 108
    assert {entry['status'] for entry in coverage.values()} == {'evaluated', 'not_applicable'}
    assert all(entry['reason'] for entry in omitted)
    assert coverage['campaign receipts recorded']['status'] == 'not_applicable'
    assert coverage['report tables and terse bullets only']['status'] == 'not_applicable'


def test_no_slopes_declares_counts_from_its_scope():
    scope = load_scope(Path('configs/results/scopes/no-slopes.yaml'))
    counts = scope.legacy_checks['counts']
    assert counts['raw rows complete'] == 42 * len(scope.conditions) * len(scope.rows) * 14
    assert counts['all final owner receipts pass'] == 42 * len(scope.conditions) * len(scope.rows)
    assert counts['all original contrasts'] == 33 * len(scope.conditions)
    assert counts['all row effects'] == counts['all original contrasts'] * len(scope.rows)
    assert counts['all metric effects'] == counts['all original contrasts'] * 14
    assert counts['teacher rows keep their condition'] == len(scope.conditions) * (len(scope.rows) + 1)


def test_comparable_runtime_baseline_can_be_pooled(tmp_path):
    write_csv(tmp_path, 'curve-rows.csv', [dict(student='gaussian', transitions=10, terrain_row=0, fingerprint='same')])
    write_csv(tmp_path, 'auc-summaries.csv', [dict(arm='zero', iqm='12')])
    checks, _, _ = evaluate(['no mixed-runtime baseline pooling'], tmp_path, {}, state(), tmp_path)
    assert checks['no mixed-runtime baseline pooling']
    write_csv(tmp_path, 'curve-rows.csv', [
        dict(student='gaussian', transitions=10, terrain_row=0, fingerprint='same'),
        dict(student='gaussian', transitions=10, terrain_row=0, fingerprint='different')])
    checks, _, _ = evaluate(['no mixed-runtime baseline pooling'], tmp_path, {}, state(), tmp_path)
    assert not checks['no mixed-runtime baseline pooling']


def test_missing_expected_count_refuses_without_inventing_a_value(tmp_path):
    st = state()
    st.scope.legacy_checks['counts'].clear()
    checks, _, coverage = evaluate(['final run coverage'], tmp_path, {}, st, tmp_path)
    with pytest.raises(ValueError, match='final run coverage'):
        refuse_failed(checks, coverage)


def test_publisher_refuses_failed_check_before_replacing_output(tmp_path, monkeypatch):
    from scaldp.reporting.results import publish as publisher
    from .conftest import write_publishable_synthetic
    import yaml

    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    data = yaml.safe_load(scope.read_text())
    data['legacy_checks'] = {'counts': {'final run coverage': 999}}
    scope.write_text(yaml.safe_dump(data))
    # Keep this integration test focused on refusal, independent of the inventory baseline.
    monkeypatch.setattr(publisher, 'available_analysis', lambda name: False)
    monkeypatch.setattr(publisher, '_legacy_checks', lambda *a: (
        {'final run coverage': False}, [], {'final run coverage': {
            'status': 'evaluated', 'observed': 0, 'expected': 999, 'result': False}}))
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='final run coverage'):
        publisher.publish(table, scope, out, sections=[])
    assert not out.exists()


def test_cli_emits_all_coverage_when_validation_refuses(tmp_path, monkeypatch, capsys):
    from scaldp.reporting.results import publish as publisher
    name = 'final run coverage'
    coverage = {name: {'status': 'evaluated', 'observed': 0, 'expected': 42, 'result': False}}

    def refused(*args, **kwargs):
        refuse_failed({name: False}, coverage)

    monkeypatch.setattr(publisher, 'publish', refused)
    with pytest.raises(SystemExit) as error:
        publisher.main(['--run-table', str(tmp_path / 'runs.pkl'), '--scope', str(tmp_path / 'scope.yaml'),
                        '--out', str(tmp_path / 'out')])
    assert error.value.code == 2
    lines = capsys.readouterr().err.splitlines()
    assert json.loads(lines[0])['legacy_check_coverage'] == coverage
    assert name in lines[1]


@pytest.mark.parametrize('evidence', ['hash_manifests', 'grids'])
@pytest.mark.parametrize('mutation', [None, 'uncorrected', 'foreign', 'changed-bytes'])
def test_harvest_checks_bind_content_and_correction_not_root(tmp_path, evidence, mutation):
    st = state()
    st.scope.required_corrections = {'mixed': 'correction'}
    campaign = tmp_path / 'campaign'
    campaign.mkdir()
    source = tmp_path / 'relocated' / 'summary.json'
    source.parent.mkdir()
    source.write_text('corrected summary')
    expected = sha256_file(source)[0]
    if evidence == 'hash_manifests':
        (campaign / 'hashes.json').write_text(json.dumps({'out/summary.json': expected}))
        pattern = 'campaign/hashes.json'
    else:
        canonical = campaign / '10' / 'out' / 'cell' / 'summary.json'
        canonical.parent.mkdir(parents=True)
        canonical.write_bytes(source.read_bytes())
        (campaign / 'grid.json').write_text(json.dumps({
            'spawn_rule': {'id': 'correction'},
            'checkpoints': [{'transitions': 10, 'conditions': ['mixed'], 'cells': ['cell']}],
        }))
        pattern = 'campaign/grid.json'
    st.scope.legacy_checks['campaign_provenance'] = {'mixed': {evidence: [pattern]}}
    if mutation in ('foreign', 'changed-bytes'):
        source.write_text('foreign summary')
        if mutation == 'foreign':
            expected = sha256_file(source)[0]
    st.runs['train_terrain'] = 'mixed'
    st.evals = pd.DataFrame([dict(
        run_id='teacher', transitions=10, terrain_row=0, condition='mixed',
        summary_path=str(source), summary_sha256=expected,
        correction=None if mutation == 'uncorrected' else 'correction',
    )])
    write_csv(tmp_path, 'row-metrics.csv', [dict(
        student='trudi', condition='mixed', summary_path=str(source), summary_sha256=expected,
    )])
    write_csv(tmp_path, 'curve-rows.csv', [dict(
        student='trudi', source=str(source), source_sha256=expected,
    )])
    names = ['trudi mixed/waves rows from campaign harvest', 'trudi curves from campaign harvest']
    checks, _, coverage = evaluate(names, tmp_path, {}, st, tmp_path)
    assert checks == {name: mutation is None for name in names}, coverage


@pytest.mark.parametrize(('conditions', 'rows', 'expected'), [
    (['waves'], [dict(hypothesis='H2 scoped', condition='mixed', comparability_note='')], True),
    (['mixed'], [dict(hypothesis='H2 scoped', condition='mixed', comparability_note='')], False),
    (['waves'], [dict(hypothesis='H2 scoped', condition='mixed', comparability_note='different builds')], False),
])
def test_comparability_notes_follow_declared_conditions(tmp_path, conditions, rows, expected):
    st = state()
    st.scope.required_corrections = {'mixed': 'correction'}
    st.scope.legacy_checks['comparability_note_conditions'] = conditions
    write_csv(tmp_path, 'contrasts.csv', rows)

    checks, _, _ = evaluate(
        ['cross-family corrected contrasts carry comparability note'],
        tmp_path, {}, st, tmp_path,
    )

    assert checks['cross-family corrected contrasts carry comparability note'] is expected


def test_legacy_contract_requires_comparability_note_conditions(tmp_path):
    st = state()
    del st.scope.legacy_checks['comparability_note_conditions']

    with pytest.raises(ValueError, match='must declare comparability_note_conditions'):
        evaluate([], tmp_path, {}, st, tmp_path)
