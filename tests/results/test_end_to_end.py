"""Synthetic publication runs now; full reproduction waits for its producers."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scaldp.analysis.results.regression import regression_paths
from scaldp.reporting.results.publish import DEFAULT_SUITE, ROOT, available_analysis, load_suite, publish
from scaldp.reporting.results.sections import SECTIONS

from .conftest import (
    COLLECTION_COHORTS, collection_rows, declared_pending, write_publishable_synthetic,
)


def test_synthetic_end_to_end(tmp_path):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    out = tmp_path / 'out'
    class TeacherSection:
        section_id = 'sec-p1-synthetic'

        def render(self, bundle, claims):
            rows = bundle.table('results_teacher_reference', 'teacher-reference')
            return f'<p>Teacher reference rows: {len(rows)}</p>'

    publish(table, scope, out, sections=[TeacherSection()])
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['scope_id'] == 'synthetic'
    document = (out / 'index.html').read_text()
    assert '<!DOCTYPE html>' in document
    assert 'id="sec-p1-synthetic"' in document
    assert 'Teacher reference rows: 18' in document
    teacher = pd.read_csv(out / 'teacher-reference.csv', float_precision='round_trip')
    assert len(teacher) == 18
    assert set(teacher.scope_id) == {'synthetic'}
    assert (out / 'bundle/analyses.json').is_file()
    contrasts = pd.read_csv(out / 'contrasts.csv', float_precision='round_trip')
    assert len(contrasts) == 48
    assert set(contrasts.scope_id) == {'synthetic'}


@pytest.mark.results_regression
def test_end_to_end(tmp_path):
    from importlib.util import find_spec
    from scaldp.reporting.results.publish import publish

    paths = regression_paths()
    if paths is None:
        pytest.skip('results regression needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE')
    missing = [name for name in load_suite(DEFAULT_SUITE) if not available_analysis(name)]
    missing += [name for name in SECTIONS if find_spec(f'scaldp.reporting.results.sections.{name}') is None]
    if missing:
        pytest.skip('waiting for implementations: ' + ', '.join(missing))
    out = tmp_path / 'full'
    fixture = json.loads((ROOT / 'tests/results/fixtures/brief-elements.json').read_text())
    title = next(row['text'] for row in fixture['headings'] if row['tag'] == 'h1')
    manifest = publish(paths[0], ROOT / 'configs/results/scopes/full.yaml', out, title=title)
    assert_publication_checks(manifest)
    # The publisher packages the same verified videos within the output folder.
    for media in fixture['media']:
        if media.get('tag') == 'video' and media.get('attribute') == 'src':
            media['reference'] = 'clips/' + Path(media['reference']).name
    document = (out / 'index.html').read_text()
    assert 'weight-sensitive' in document
    assert 'Declared headline weights' in document
    assert 'H1a.2' in document
    answers = pd.read_csv(out / 'hypothesis-answers.csv')
    headline = answers.loc[answers.question == 'H1 headline mixed']
    assert len(headline) == 2
    assert not headline.verdict.str.startswith('not answerable').any()
    flagged = answers.loc[answers.weight_sensitive.fillna(False).astype(bool)]
    assert set(flagged.question) == {'H1b selected weights'}
    assert flagged.contrast.str.startswith('trudi ').all()
    assert flagged.sweep_href.eq('#sec-lambda').all()
    assert_legacy_csvs(out, paths[1], manifest, pd.read_pickle(paths[0]))


def assert_publication_checks(manifest):
    """Require complete coverage and passing evaluated legacy assertions."""
    coverage = manifest['legacy_check_coverage']
    assert len(coverage) == 108
    assert all(value for name, value in manifest['checks'].items() if name not in coverage)
    for name, entry in coverage.items():
        if entry['status'] == 'evaluated':
            assert manifest['checks'][name] is True, name
        else:
            assert entry['status'] == 'not_applicable', name
            assert any(row['path'] == name and row['reason'] == entry['reason']
                       for row in manifest['not_reproduced']), name


def assert_legacy_csvs(out, baseline, manifest, frames):
    # Every legacy-named CSV participates, including student-split curves.
    for new_name, old_names in manifest['legacy_names'].items():
        if not new_name.endswith(('.csv', '.csv.gz')):
            continue
        actual = pd.read_csv(out / new_name, float_precision='round_trip').drop(columns=['scope_id'])
        for old_name in old_names:
            if not old_name.endswith(('.csv', '.csv.gz')):
                continue
            expected = collection_rows(baseline / old_name, frames["evals"])
            got = actual
            target = old_name.rsplit('/', 1)[-1]
            if new_name == 'hypothesis-answers.csv':
                metric = ('travel_v1/command_progress_efficiency'
                          if target == 'hypothesis-answers-cpe.csv' else 'task_return_v1')
                got = got.loc[got.metric.eq(metric)]
                expected['contrast'] = (
                    expected['contrast']
                    .str.replace('KD − scratch', 'loss − Base', regex=False)
                    .str.replace('KD − AM', 'loss − reward', regex=False)
                    .str.replace('T-KD − G-KD', 'loss: TruDi − Gaussian', regex=False)
                )
                # The 2026-11-02 declaration replaces pending headline snapshots.
                unchanged = lambda frame: frame.question.str.contains(' scoped /', regex=False) | frame.question.eq('H1 combined classes')
                got, expected = got.loc[unchanged(got)], expected.loc[unchanged(expected)]
            elif new_name == 'pending.csv':
                got = got.loc[got.result.notna()]
                expected = declared_pending(expected.columns)
            elif new_name == 'teacher-reference.csv':
                got = got.loc[got.metric.eq('task_return_v1')]
            elif new_name == 'run-inventory.csv':
                later_ids = frames["runs"].loc[
                    ~frames["runs"].cohort.isin(COLLECTION_COHORTS), "run_id"
                ]
                got = got.loc[~got.run_id.isin(later_ids)]
            elif target == 'pairwise-comparisons.csv':
                got = got.assign(holm_sensitivity_flag=got.holm_p_all_report_contrasts.map(
                    lambda p: 'passes 0.05' if p < 0.05 else 'does not pass 0.05'))
            if old_name.rsplit('/', 1)[-1].startswith(('gaussian-', 'trudi-')) and 'student' in got:
                student = old_name.rsplit('/', 1)[-1].split('-', 1)[0]
                got = got.loc[got.student.eq(student)]
                if 'student' not in expected:
                    got = got.drop(columns=['student'])
            ignored = {'source', 'summary_paths', 'source_line'}
            columns = [c for c in expected.columns if c not in ignored]
            keys = sorted(columns)
            pd.testing.assert_frame_equal(
                got[columns].sort_values(keys).reset_index(drop=True),
                expected[columns].sort_values(keys).reset_index(drop=True),
                check_exact=True, check_dtype=False)
