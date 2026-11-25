"""P1 local publisher contracts, tested through the actual F0 runner."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.results.synthetic import synthetic_frames, write_synthetic
from scaldp.reporting.results import publish as publisher

from .conftest import write_publishable_synthetic


def test_suite_matches_all_eleven_specs():
    from scaldp.analysis.registry import get_spec
    suite = publisher.load_suite(publisher.DEFAULT_SUITE)
    assert set(suite) == set(publisher.RESULTS_MODULES)
    for name, params in suite.items():
        assert params == get_spec(name).parameters


def test_copy_clip_media_keeps_verified_bytes_and_relative_references(tmp_path):
    source = tmp_path / 'source' / 'gaussian-kd.mp4'
    source.parent.mkdir()
    source.write_bytes(b'verified video bytes')
    rows = pd.DataFrame([
        {'clip_path': str(source), 'clip_sha256': sha256_file(source)[0]},
        {'clip_path': None, 'clip_sha256': None},
    ])
    bundle = SimpleNamespace(root=tmp_path, table=lambda *args: rows)
    out = tmp_path / 'output'
    references = publisher._copy_clip_media(bundle, out)
    assert references[source.as_uri()] == 'clips/gaussian-kd.mp4'
    assert (out / references[source.as_uri()]).read_bytes() == source.read_bytes()
    source.write_bytes(b'changed bytes')
    with pytest.raises(ValueError, match='clip hash mismatch'):
        publisher._copy_clip_media(bundle, tmp_path / 'changed-output')


def test_publish_rewrites_bundle_artifact_href_to_flat_export(tmp_path, monkeypatch):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    relative = 'results_example/tables/sample.csv'
    content = b'value\n1\n'
    artifact = dict(analysis='results_example', artifact_id='sample-table', media='csv',
                    status='available', relative_path=relative,
                    sha256=hashlib.sha256(content).hexdigest())
    available_analysis = publisher.available_analysis
    monkeypatch.setattr(publisher, 'available_analysis',
                        lambda name: name != 'results_clip_selection' and available_analysis(name))

    def build(request):
        source = request.output_dir / relative
        source.parent.mkdir(parents=True)
        source.write_bytes(content)
        return SimpleNamespace(exit_code=0, bundle=dict(
            schema_version='analysis-bundle/v1',
            analyses=[dict(name='results_example', status='available', artifacts=[artifact])],
            artifacts=[artifact], warnings=[]))

    monkeypatch.setattr(publisher, 'build_analysis_bundle', build)

    class Section:
        section_id = 'synthetic-link'

        def render(self, bundle, claims):
            return f'<a href="{relative}">table</a>'

    out = tmp_path / 'published'
    publisher.publish(table, scope, out, sections=[Section()])
    published = publisher.published_name('sample-table', 'csv')
    assert f'href="{published}"' in (out / 'index.html').read_text()
    assert (out / published).read_bytes() == content


def test_publish_refuses_unresolvable_local_page_reference(tmp_path, monkeypatch):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    available_analysis = publisher.available_analysis
    monkeypatch.setattr(publisher, 'available_analysis',
                        lambda name: name != 'results_clip_selection' and available_analysis(name))

    def build(request):
        request.output_dir.mkdir(parents=True)
        return SimpleNamespace(exit_code=0, bundle=dict(
            schema_version='analysis-bundle/v1', analyses=[], artifacts=[], warnings=[]))

    monkeypatch.setattr(publisher, 'build_analysis_bundle', build)

    class Section:
        section_id = 'broken-link'

        def render(self, bundle, claims):
            return '<a href="missing.csv">missing</a>'

    with pytest.raises(ValueError, match=r"unresolved local page references: href='missing\.csv'"):
        publisher.publish(table, scope, tmp_path / 'published', sections=[Section()])


def test_publish_rewrites_hub_links_and_warns_on_a_missing_target(tmp_path, monkeypatch):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    available_analysis = publisher.available_analysis
    monkeypatch.setattr(publisher, 'available_analysis',
                        lambda name: name != 'results_clip_selection' and available_analysis(name))

    def build(request):
        request.output_dir.mkdir(parents=True)
        return SimpleNamespace(exit_code=0, bundle=dict(
            schema_version='analysis-bundle/v1', analyses=[], artifacts=[], warnings=[]))

    monkeypatch.setattr(publisher, 'build_analysis_bundle', build)
    hub = tmp_path / 'hub'
    target = hub / 'planning/reports/2026-10-28-scan-cohort/report.md'
    target.parent.mkdir(parents=True)
    target.write_text('owner report')

    class Section:
        section_id = 'hub-links'

        def render(self, bundle, claims):
            return ('<a href="hub:planning/reports/2026-10-28-scan-cohort/report.md">owner report</a>'
                    '<a href="hub:planning/reports/final-results-data/tiered/index.html#supp-scan-comparison">panel</a>')

    out = tmp_path / 'published'
    manifest = publisher.publish(table, scope, out, sections=[Section()], hub_root=hub)
    page = (out / 'index.html').read_text()
    href = Path(os.path.relpath(target.resolve(), out.resolve())).as_posix()
    assert f'href="{href}"' in page
    assert 'href="hub:' not in page
    assert not [w for w in manifest['warnings'] if 'report.md' in w]
    assert any('external link target missing' in w and 'tiered' in w for w in manifest['warnings'])


def test_synthetic_publish_hashes_exports_and_records_absence(tmp_path, monkeypatch):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    monkeypatch.setattr(publisher, '_identity', lambda: ('a' * 40, True))
    out = tmp_path / 'published'
    manifest = publisher.publish(table, scope, out, sections=[])
    assert manifest == json.loads((out / 'manifest.json').read_text())
    assert manifest['schema_version'] == 'results-manifest/v1'
    assert manifest['scaldp_dirty'] is True
    assert manifest['scaldp_commit'] == 'a' * 40
    for key, path in [('run_table_sha256', table), ('scope_sha256', scope),
                      ('suite_sha256', publisher.DEFAULT_SUITE)]:
        assert manifest[key] == sha256_file(path)[0]
    expected = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
    assert {entry['path'] for entry in manifest['outputs']} == expected - {'manifest.json'}
    for entry in manifest['outputs']:
        assert entry['sha256'] == sha256_file(out / entry['path'])[0]
    assert (out / 'teacher-reference.csv').is_file()
    assert manifest['legacy_names']['teacher-reference.csv'] == [
        '2026-10-27-results-collection/teacher-reference.csv']
    absent = {a['name'] for a in manifest['analyses'] if a['status'] == 'absent'}
    assert absent == {name for name in publisher.RESULTS_MODULES if not publisher.available_analysis(name)}
    assert 'Reproduce' in (out / 'REPRODUCE.md').read_text()
    assert manifest['checks']['all analyses implemented'] == all(
        publisher.available_analysis(name) for name in publisher.RESULTS_MODULES)
    evidence = next(item for item in manifest['not_reproduced'] if item['path'].endswith('evidence/'))
    assert evidence['reason'] == publisher.EVIDENCE_REASON


def test_missing_noslopes_condition_fails_before_writing(tmp_path):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    data = yaml.safe_load(scope.read_text())
    data['conditions'] = ['mixed-noslopes']
    data['headline_condition'] = 'mixed-noslopes'
    data['required_corrections'] = {'mixed-noslopes': 'waves_surface_lift_v1'}
    scope.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='condition mixed-noslopes has no evals'):
        publisher.publish(table, scope, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_v1_table_refused(tmp_path):
    frames = synthetic_frames()
    for frame in frames.values():
        frame.attrs['schema_version'] = 'run-table/v1'
    table, _, scope = write_synthetic(tmp_path / 'inputs', frames=frames)
    from scaldp.analysis.errors import RequestError
    with pytest.raises(RequestError, match='run-table/v2'):
        publisher.publish(table, scope, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_nonempty_destination_refused(tmp_path):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'old.csv').write_text('old')
    with pytest.raises(ValueError, match='must be empty'):
        publisher.publish(table, scope, out, sections=[])
    assert (out / 'old.csv').read_text() == 'old'


def test_cli_build_table_chains_builder(tmp_path, monkeypatch):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    calls = []
    monkeypatch.setattr(publisher.subprocess, 'run', lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(publisher, 'publish', lambda *a, **kw: dict(scope_id='synthetic', checks={}, warnings=[]))
    assert publisher.main(['--run-table', str(table), '--scope', str(scope), '--out', str(tmp_path / 'out'),
                           '--build-table', '--table-arg=--repo-root', '--table-arg=/local/scaldp']) == 0
    assert calls == [[publisher.sys.executable, str(publisher.ROOT / 'scripts/build_run_table.py'),
                      '--output', str(table), '--repo-root', '/local/scaldp']]


def test_cli_error_has_named_diagnostic(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        publisher.main(['--run-table', str(tmp_path / 'missing.pkl'), '--scope',
                        str(tmp_path / 'missing.yaml'), '--out', str(tmp_path / 'out')])
    assert error.value.code == 2
    assert 'publish:' in capsys.readouterr().err


@pytest.mark.results_regression
def test_legacy_validation_coverage_is_explicit():
    """No legacy true boolean is copied without evaluating its assertion."""
    from scaldp.analysis.results.regression import regression_paths
    paths = regression_paths()
    if paths is None:
        pytest.skip('results regression needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE')
    legacy = json.loads((paths[1] / '2026-10-27-results-collection/validation.json').read_text())
    assert set(legacy['checks']) == set(publisher.LEGACY_CHECK_NAMES)
    assert len(legacy['checks']) == 108
    assert all(value is True for value in legacy['checks'].values())
    # The staged publisher evaluates these stable identities from successor artifacts.


def test_every_legacy_check_has_evidence_or_reason(tmp_path):
    from .test_legacy_checks import state
    st = state()
    st.scope.legacy_checks = publisher.load_scope(publisher.ROOT / 'configs/results/scopes/full.yaml').legacy_checks
    (tmp_path / 'teacher-reference.csv').write_text('metric,value\n')
    checks, omitted, mapping = publisher._legacy_checks(tmp_path, {'teacher-reference.csv': ('results_teacher_reference', 'teacher-reference')}, st, tmp_path)
    assert len(mapping) == 108
    assert checks['link teacher-reference.csv'] is True
    assert checks['link seed-values.csv'] is False
    assert checks['all final summary hashes match'] is False
    assert mapping['all final summary hashes match']['status'] == 'evaluated'
    for name, entry in mapping.items():
        if entry['status'] == 'not_applicable':
            assert any(item['path'] == name and item['reason'] for item in omitted)
        else:
            assert entry['check'] in checks


def test_republish_replaces_unchanged_publication(tmp_path):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    out = tmp_path / 'out'
    publisher.publish(table, scope, out, sections=[])
    publisher.publish(table, scope, out, sections=[])
    (out / 'teacher-reference.csv').write_text('user edit')
    with pytest.raises(ValueError, match='modified published files'):
        publisher.publish(table, scope, out, sections=[])
    assert (out / 'teacher-reference.csv').read_text() == 'user edit'


def test_failed_analysis_preserves_previous_publication(tmp_path, monkeypatch):
    from types import SimpleNamespace
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    out = tmp_path / 'out'
    publisher.publish(table, scope, out, sections=[])
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
    monkeypatch.setattr(publisher, 'build_analysis_bundle', lambda request: SimpleNamespace(
        exit_code=2, bundle={'warnings': ['producer failed']}))
    with pytest.raises(ValueError, match='producer failed'):
        publisher.publish(table, scope, out, sections=[])
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}


def test_no_implementations_does_not_fabricate_tables(tmp_path, monkeypatch):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    monkeypatch.setattr(publisher, 'available_analysis', lambda name: False)
    out = tmp_path / 'out'
    manifest = publisher.publish(table, scope, out, sections=[])
    assert len(manifest['analyses']) == 11
    assert all(entry['status'] == 'absent' for entry in manifest['analyses'])
    assert not list(out.glob('*.csv'))
    assert not manifest['checks']['all analyses implemented']


@pytest.mark.parametrize('existing', [False, True])
def test_cli_section_refusal_is_clear_and_preserves_publication(tmp_path, capsys, existing, monkeypatch):
    from scaldp.reporting.results.sections.hypotheses import SECTION
    available_analysis = publisher.available_analysis
    monkeypatch.setattr(publisher, 'available_analysis',
                        lambda name: name != 'results_verdicts' and available_analysis(name))
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    out = tmp_path / 'out'
    if existing:
        publisher.publish(table, scope, out, sections=[])
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
    with pytest.raises(SystemExit) as error:
        publisher.main(['--run-table', str(table), '--scope', str(scope), '--out', str(out)])
    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert f"publish: section {SECTION.section_id!r} refused its bundle:" in diagnostic
    assert 'RN2 needs one available results_verdicts record' in diagnostic
    assert 'Traceback' not in diagnostic
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
    assert out.exists() is existing


@pytest.mark.parametrize('override', [None, 'planning/reports/scope-clips'])
def test_scope_clips_directory_overrides_suite_default(tmp_path, monkeypatch, override):
    table, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    data = yaml.safe_load(scope.read_text())
    if override is not None:
        data['clips_dir'] = override
    else:
        data.pop('clips_dir', None)
    scope.write_text(yaml.safe_dump(data))
    hub = tmp_path / 'hub'
    default = publisher.load_suite(publisher.DEFAULT_SUITE)['results_clip_selection']['clips_dir']

    def build(request):
        assert request.parameters['results_clip_selection']['clips_dir'] == str(hub / (override or default))
        raise RuntimeError('parameters checked')

    monkeypatch.setattr(publisher, 'build_analysis_bundle', build)
    with pytest.raises(RuntimeError, match='parameters checked'):
        publisher.publish(table, scope, tmp_path / 'out', hub_root=hub, sections=[])


@pytest.mark.parametrize('value', [None, '', 42, ['folder']])
def test_scope_rejects_invalid_clips_directory(tmp_path, value):
    from scaldp.analysis.results.scope import load_scope
    from scaldp.analysis.results.schema import ScopeError
    _, _, scope = write_publishable_synthetic(tmp_path / 'inputs')
    data = yaml.safe_load(scope.read_text())
    data['clips_dir'] = value
    scope.write_text(yaml.safe_dump(data))
    with pytest.raises(ScopeError, match='clips_dir'):
        load_scope(scope)
