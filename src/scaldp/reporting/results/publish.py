"""Publish a scoped results bundle using only saved local evidence.

Run with ``python -m scaldp.reporting.results.publish --help``. The manifest
hashes every generated file except itself (a self-hash has no stable meaning).
"""
from __future__ import annotations

import argparse
import html
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from ...analysis.analyses import RUNNERS
from ...analysis.hashing import sha256_file
from ...analysis.errors import RequestError
from ...analysis.registry import REGISTRY, validate_parameters
from ...analysis.registry_results import RESULTS_MODULES
from ...analysis.request import AnalysisRequest, RunTableInput
from ...analysis.results.naming import LEGACY_NAMES, published_name
from ...analysis.results.schema import read_yaml
from ...analysis.results.scope import load_scope
from ...analysis.results.table import load_scoped_table
from ...analysis.runner import build_analysis_bundle
from .bundle import Bundle, BundleError
from .page import Section, render_page
from .sections import SECTIONS, load_sections

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SUITE = ROOT / 'configs/results/suite.yaml'
EVIDENCE_REASON = '10-27 build working record; content covered by `input-proof` and `checks`'

# Legacy validation names are stable coverage ids, never inherited true values.
LEGACY_CHECK_NAMES = (
    'final run coverage',
    'raw rows complete',
    'trudi mixed/waves rows from campaign harvest',
    'complete matrix',
    'no pending cells',
    'no blank available values',
    'all original contrasts',
    'trudi mixed waves contrasts present',
    'cross-family corrected contrasts carry comparability note',
    'all pairwise native returns',
    'all supporting interactions',
    'complete difficulty matrix',
    'difficulty matrix fully available',
    'original contrasts unchanged',
    'all final summary hashes match',
    'all final owner receipts pass',
    'campaign receipts recorded',
    'all curve owner receipts pass',
    'all curve summary hashes match',
    'all trudi curve owner receipts pass',
    'trudi curve grid',
    'all trudi curve summary hashes match',
    'trudi curves from campaign harvest',
    'teacher reference row exact',
    'teacher rows keep their condition',
    'teacher mixed equal-row mean reproduces reducer',
    'teacher reference outside student statistics',
    'common-window fingerprints agree',
    'mismatch explicitly segmented',
    'no mixed-runtime baseline pooling',
    'shared-window complete',
    'curve grid',
    'all row effects',
    'all metric effects',
    'summaries complete',
    'catalogue complete',
    'catalogue file F1',
    'catalogue file F2',
    'catalogue file F3',
    'catalogue file F4',
    'catalogue file F6',
    'catalogue file F7',
    'catalogue file F8',
    'catalogue file F9',
    'catalogue file F10',
    'catalogue file F11',
    'catalogue file F12',
    'catalogue file T1',
    'catalogue file T2',
    'catalogue file T3',
    'catalogue file T5',
    'catalogue file X1',
    'catalogue file X2',
    'catalogue file X3',
    'catalogue file X4',
    'catalogue file X5',
    'catalogue file X6',
    'catalogue file X7',
    'compute component completeness',
    'telemetry hashes',
    'diagnostic rows nonempty and sampled source values exact',
    'link ../../../scaldp/docs/reference/policy-family-registry.md',
    'link ../../../scaldp/docs/reference/logging-authority.md',
    'link ../2026-10-26-hypothesis-results/review.md',
    'link run-inventory.csv',
    'link historical-run-register.csv',
    'link ../../../scaldp/docs/continuous/run-overview.md',
    'link ../../../scaldp/docs/continuous/run-details.md',
    'link historical-critical-results.csv',
    'link historical-owner-values.csv',
    'link ../../research/2026-10-12-problem-statement-review.md#h1-kd-vs-scratch',
    'link combination-matrix.csv',
    'link row-metrics.csv',
    'link seed-values.csv',
    'link summaries.csv',
    'link teacher-reference.csv',
    'link reader-proof.json',
    'link difficulty-matrix.csv',
    'link ../2026-10-27-results-render/training-series.csv',
    'link pairwise-comparisons.csv',
    'link all-pairs-native-return.csv',
    'link fixed-weight-interactions.csv',
    'link difficulty-differences.csv',
    'link difficulty-effects.png',
    'link quality-differences.csv',
    'link gaussian-curves.csv',
    'link gaussian-curve-rows.csv',
    'link curve-reader-proof.json',
    'link gaussian-curves.png',
    'link trudi-curves.csv',
    'link trudi-curve-rows.csv',
    'link trudi-curve-reader-proof.json',
    'link trudi-curves.png',
    'link gaussian-auc.csv',
    'link gaussian-auc-summaries.csv',
    'link diagnostic-histories.csv.gz',
    'link telemetry-sources.json',
    'link statistics-settings.json',
    'link curve-comparability.json',
    'link gaussian-common-window-auc.csv',
    'link gaussian-common-window-auc-summaries.csv',
    'link compute.csv',
    'link selected-experts.csv',
    'link historical-result-tables.csv',
    'link historical-milestones.csv',
    'all sections complete',
    'no stale pending markers',
    'report tables and terse bullets only',
)


def _legacy_checks(root: Path, owners: dict, st, hub_root: Path):
    from .legacy_checks import evaluate

    return evaluate(LEGACY_CHECK_NAMES, root, owners, st, hub_root)


def available_analysis(name: str) -> bool:
    """Specs land before implementations; only dispatch implementations present now."""
    return name in RUNNERS or (
        name in RESULTS_MODULES
        and find_spec(f'scaldp.analysis.analyses.{RESULTS_MODULES[name]}') is not None
    )


def load_suite(path: Path) -> dict:
    data = read_yaml(path)
    if data.get('schema_version') != 'results-suite/v1':
        raise ValueError('expected results-suite/v1')
    analyses = data.get('analyses')
    if not isinstance(analyses, dict) or not analyses:
        raise ValueError('suite analyses must be a nonempty mapping')
    for name, parameters in analyses.items():
        if name not in RESULTS_MODULES or name not in REGISTRY:
            raise ValueError(f'unknown results analysis {name!r}')
        if not isinstance(parameters, dict):
            raise ValueError(f'{name}: parameters must be a mapping')
        validate_parameters(name, parameters)
    return analyses


def _identity() -> tuple[str, bool]:
    def git(*args):
        return subprocess.run(['git', '-C', str(ROOT), *args], check=True,
                              text=True, capture_output=True).stdout.strip()
    return git('rev-parse', 'HEAD'), bool(git('status', '--porcelain', '--untracked-files=normal'))


def _json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _copy_clip_media(bundle: Bundle, destination: Path) -> dict[str, str]:
    """Copy A9's hash-verified videos and map their sources to page-relative URLs."""
    references = {}
    for row in bundle.table('results_clip_selection', 'clip-selection').to_dict('records'):
        raw, expected = row.get('clip_path'), row.get('clip_sha256')
        if not isinstance(raw, str) or not raw or not isinstance(expected, str) or not expected:
            continue
        source = Path(raw)
        source = (source if source.is_absolute() else bundle.root / source).resolve(strict=True)
        if sha256_file(source)[0] != expected:
            raise ValueError(f'clip hash mismatch: {source}')
        relative = Path('clips') / source.name
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256_file(target)[0] != expected:
            raise ValueError(f'published clip name collision: {relative}')
        shutil.copyfile(source, target)
        references[source.as_uri()] = relative.as_posix()
        references[raw] = relative.as_posix()
    return references


def _rewrite_bundle_links(document: str, artifacts: list[dict]) -> str:
    """Point exact rendered artifact hrefs at their published destinations."""
    replacements = {}
    for artifact in artifacts:
        raw = artifact.get('relative_path')
        if not isinstance(raw, str) or not raw:
            continue
        relative = Path(raw)
        if relative.is_absolute() or '..' in relative.parts:
            continue
        bundle_path = relative.as_posix()
        if artifact.get('status') == 'available':
            target = published_name(artifact['artifact_id'], artifact['media'])
        else:
            target = f'bundle/{bundle_path}'
        replacements[html.escape(bundle_path, quote=True)] = html.escape(target, quote=True)

    for source, target in replacements.items():
        for attribute in ('href', 'src'):
            document = document.replace(f'{attribute}="{source}"',
                                        f'{attribute}="{target}"')
    return document


def rewrite_hub_links(document: str, hub_root: Path, link_base: Path) -> tuple[str, list[str], list[str]]:
    """Resolve `hub:` hrefs to page-relative links and record their targets.

    A section cannot know where its page will be published, so it names the hub
    target and the publisher computes the relative href from the publication
    directory. Returns the rewritten document, every rewritten href (external to
    the publication by design) and the hrefs whose target is missing (dangling at
    build time).
    """
    root, base = Path(hub_root).resolve(), Path(link_base).resolve()
    verified, missing = [], []

    def rewrite(match):
        target = (root / match.group(2)).resolve()
        href = Path(os.path.relpath(target, base)).as_posix() + (match.group(3) or "")
        verified.append(href)
        if not target.is_file():
            missing.append(href)
        return f'{match.group(1)}="{href}"'

    return re.sub(r'(href)="hub:([^"#?]+)(#[^"]*)?"', rewrite, document), verified, missing


def _validate_page_references(page: Path, staged_root: Path, verified: Iterable[str] = ()) -> None:
    """Refuse local href/src values that do not resolve inside the publication.

    ``verified`` names hrefs the caller already resolved through
    `rewrite_hub_links`; those point outside the publication by design.
    """
    class References(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.values = []

        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if name in ('href', 'src') and value is not None:
                    self.values.append((name, value))

        def handle_startendtag(self, tag, attrs):
            self.handle_starttag(tag, attrs)

    parser = References()
    parser.feed(page.read_text(encoding='utf-8'))
    root = staged_root.resolve()
    verified = set(verified)
    offenders = []
    for name, value in parser.values:
        parsed = urlsplit(value)
        if parsed.scheme.lower() in ('http', 'https') or value.startswith('#') or value in verified:
            continue
        target = (page.parent / unquote(parsed.path)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            offenders.append(f'{name}={value!r}')
    if offenders:
        raise ValueError('unresolved local page references: ' + ', '.join(offenders[:10]))


def _check_destination(out: Path) -> None:
    if not out.exists():
        return
    if not out.is_dir():
        raise ValueError(f'publish destination must be a directory: {out}')
    files = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
    if not files:
        return
    try:
        previous = json.loads((out / 'manifest.json').read_text())
        if previous['schema_version'] != 'results-manifest/v1':
            raise ValueError('unknown previous manifest')
        declared = {entry['path']: entry['sha256'] for entry in previous['outputs']}
        if files != set(declared) | {'manifest.json'}:
            raise ValueError('unowned files')
        for relative, digest in declared.items():
            path = (out / relative).resolve()
            if not path.is_relative_to(out) or sha256_file(path)[0] != digest:
                raise ValueError('modified published files')
        if any(p.is_symlink() for p in out.rglob('*')):
            raise ValueError('symlinks in output')
    except (KeyError, TypeError, OSError, ValueError) as error:
        raise ValueError(f'publish destination must be empty or an unchanged publication: {out}: {error}') from error


class _PublishSection:
    """Name the failing section while preserving its bundle refusal."""

    def __init__(self, section: Section):
        self.section = section
        self.section_id = section.section_id

    def render(self, bundle, claims):
        try:
            return self.section.render(bundle, claims)
        except BundleError as error:
            raise ValueError(f'section {self.section_id!r} refused its bundle: {error}') from error


def publish(run_table: Path, scope: Path, out: Path, *, suite: Path = DEFAULT_SUITE,
            hub_root: Path | None = None, sections: Iterable[Section] | None = None,
            title: str = 'Results brief') -> dict:
    """Run F0, export declared artifacts, render RN sections, write provenance.

    Rebuild only an empty folder or an unchanged previous publication. Stage
    the next build before replacing it, so analysis or section failures preserve
    the page. ``sections`` selects explicit renderers for synthetic bundles; the
    CLI always uses every installed section.
    """
    if Path(out).is_symlink():
        raise ValueError('publish destination must not be a symlink')
    run_table, scope, suite, out = map(lambda p: Path(p).resolve(), (run_table, scope, suite, out))
    parameters = load_suite(suite)
    scope_obj = load_scope(scope)
    table_sha = sha256_file(run_table)[0]
    # F0 verifies the hash before unpickling and refuses every v1 frame.
    # Give the named condition failure required by the publish interface.
    try:
        scoped_table = load_scoped_table(run_table, table_sha, scope)
    except ValueError as error:
        if 'mixed-noslopes' in str(error) and 'no eval' in str(error):
            raise ValueError('condition mixed-noslopes has no evals') from error
        raise
    _check_destination(out)
    commit, dirty = _identity()
    present = [name for name in parameters if available_analysis(name)]
    absent = [dict(name=name, status='absent', reason='declared, not implemented')
              for name in parameters if name not in present]
    resolved = {name: dict(parameters[name]) for name in present}
    if 'results_clip_selection' in resolved:
        clips = Path(scope_obj.clips_dir or resolved['results_clip_selection']['clips_dir'])
        resolved['results_clip_selection']['clips_dir'] = str(
            clips if clips.is_absolute() else (hub_root or ROOT.parent) / clips)
    # Declaration files and owner docs are repository-relative, independent of cwd.
    for values in resolved.values():
        for key in ('contrasts_file', 'hypotheses_file', 'status_file', 'selection_file',
                    'disagreement_file', 'owner_root'):
            if key in values:
                values[key] = str((ROOT / values[key]).resolve())
    if 'results_verdicts' in resolved:
        # The declared disagreement panel path is hub-relative, like clips_dir.
        resolved['results_verdicts']['hub_root'] = str((hub_root or ROOT.parent).resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='results-publish-', dir=out.parent) as temp:
        staging = Path(temp)
        bundle_root = staging / 'bundle'
        if present:
            result = build_analysis_bundle(AnalysisRequest(
                analyses=present, selector=None, output_dir=bundle_root,
                parameters=resolved, run_table=RunTableInput(run_table, table_sha, scope)))
            if result.exit_code:
                raise ValueError(f'analysis bundle failed (exit {result.exit_code}): '
                                 + '; '.join(result.bundle.get('warnings', [])))
            record = result.bundle
        else:
            bundle_root.mkdir()
            record = dict(schema_version='analysis-bundle/v1', analyses=[], artifacts=[], warnings=[])
        record['analyses'].extend(absent)
        _json(bundle_root / 'analyses.json', record)
        bundle = Bundle.load(bundle_root, scope_obj)
        exports = staging / 'exports'
        exports.mkdir()
        owners = {}
        for artifact in record.get('artifacts', []):
            if artifact.get('status') != 'available':
                continue
            relative = Path(artifact['relative_path'])
            source = (bundle_root / relative).resolve()
            if not source.is_relative_to(bundle_root.resolve()) or not source.is_file():
                raise ValueError(f'unsafe or missing artifact: {relative}')
            if sha256_file(source)[0] != artifact['sha256']:
                raise ValueError(f'artifact hash mismatch: {relative}')
            name = published_name(artifact['artifact_id'], artifact['media'])
            if name in owners:
                raise ValueError(f'published artifact name collision: {name}')
            owners[name] = (artifact['analysis'], artifact['artifact_id'])
            shutil.copyfile(source, exports / name)
        missing_sections = [name for name in SECTIONS if find_spec(
            f'scaldp.reporting.results.sections.{name}') is None]
        warnings = list(record.get('warnings', []))
        warnings.extend(f"{item['name']}: absent (declared, not implemented)" for item in absent)
        warnings.extend(f'section {name}: absent' for name in missing_sections)
        selected_sections = load_sections() if sections is None else sections
        warnings.extend(render_page(bundle, exports / 'index.html',
                                    sections=[_PublishSection(section) for section in selected_sections],
                                    title=title))
        if 'results_clip_selection' in present:
            references = _copy_clip_media(bundle, exports)
            page = exports / 'index.html'
            document = page.read_text(encoding='utf-8')
            for source, relative in references.items():
                document = document.replace(f'src="{html.escape(source, quote=True)}"',
                                            f'src="{html.escape(relative, quote=True)}"')
                owners[relative] = ('results_clip_selection', 'clip-selection')
            page.write_text(document, encoding='utf-8')
        page = exports / 'index.html'
        document = _rewrite_bundle_links(
            page.read_text(encoding='utf-8'), record.get('artifacts', []))
        document, linked, missing = rewrite_hub_links(document, hub_root or ROOT.parent, out)
        warnings.extend(f'external link target missing: {href}' for href in missing)
        page.write_text(document, encoding='utf-8')
        # Preserve the runner bundle and its hashed, provenance-bearing source files.
        bundle_root.rename(exports / 'bundle')
        _validate_page_references(page, exports, linked)
        command = [sys.executable, '-m', 'scaldp.reporting.results.publish',
                   '--run-table', str(run_table), '--scope', str(scope), '--suite', str(suite),
                   '--out', str(out)]
        if hub_root:
            command += ['--hub-root', str(hub_root.resolve())]
        if title != 'Results brief':
            command += ['--title', title]
        (exports / 'REPRODUCE.md').write_text(
            '# Reproduce this results folder\n\n'
            f'Scaldp commit: `{commit}`. Dirty checkout: `{dirty}`.\n\n'
            'Use the locked analysis environment and the trusted local run-table pickle. '
            'The manifest records hashes of the exact input bytes. '
            'The CLI can replace an unchanged prior publication.\n\n'
            '```sh\n' + shlex.join(command) + '\n```\n\n'
            'For a cold start, add `--build-table`; pass additional builder arguments '
            'as repeated `--table-arg=VALUE` flags. See `docs/reference/run-table.md`.\n',
            encoding='utf-8')
        outputs = []
        for path in sorted(p for p in exports.rglob('*') if p.is_file()):
            relative = path.relative_to(exports).as_posix()
            analysis, artifact = owners.get(relative, (None, None))
            outputs.append(dict(path=relative, sha256=sha256_file(path)[0],
                                analysis=analysis, artifact=artifact))
        checks = {'run-table/v2': True, 'output hashes recorded': True,
                  'all analyses implemented': not absent,
                  'all sections implemented': not missing_sections,
                  'required runner artifacts available': True}
        legacy_checks, legacy_omitted, coverage = _legacy_checks(exports, owners, scoped_table, hub_root or ROOT.parent)
        checks.update(legacy_checks)
        from .legacy_checks import refuse_failed

        refuse_failed(legacy_checks, coverage)
        manifest = dict(schema_version='results-manifest/v1', scope_id=scope_obj.scope_id,
                        scope_sha256=sha256_file(scope)[0], suite_sha256=sha256_file(suite)[0],
                        run_table_sha256=table_sha, run_table_schema='run-table/v2',
                        scaldp_commit=commit, scaldp_dirty=dirty,
                        generated_at=datetime.now(timezone.utc).isoformat(), outputs=outputs,
                        legacy_names={name: list(LEGACY_NAMES[name]) for name in owners if name in LEGACY_NAMES},
                        checks=checks, legacy_check_coverage=coverage, analyses=record['analyses'], warnings=warnings,
                        not_reproduced=[dict(path='2026-10-27-results-collection/evidence/', reason=EVIDENCE_REASON),
                                        dict(path='2026-10-27-results-collection/validation.json',
                                             reason='Validation is evaluated in manifest.json legacy_check_coverage.')] + legacy_omitted)
        _json(exports / 'manifest.json', manifest)
        _check_destination(out)
        if out.exists():
            out.rename(staging / 'previous')
        try:
            exports.rename(out)
        except OSError:
            if (staging / 'previous').exists():
                (staging / 'previous').rename(out)
            raise
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-table', required=True, type=Path)
    parser.add_argument('--scope', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--hub-root', type=Path, default=ROOT.parent)
    parser.add_argument('--title', default='Results brief')
    parser.add_argument('--build-table', action='store_true')
    parser.add_argument('--table-arg', action='append', default=[])
    args = parser.parse_args(argv)
    try:
        if args.build_table:
            subprocess.run([sys.executable, str(ROOT / 'scripts/build_run_table.py'),
                            '--output', str(args.run_table), *args.table_arg], check=True)
        manifest = publish(args.run_table, args.scope, args.out, suite=args.suite,
                           hub_root=args.hub_root, title=args.title)
    except (OSError, ValueError, RequestError, subprocess.CalledProcessError) as error:
        if hasattr(error, 'legacy_check_coverage'):
            print(json.dumps({'legacy_check_coverage': error.legacy_check_coverage}), file=sys.stderr)
        parser.exit(2, f'publish: {error}\n')
    print(json.dumps({'scope_id': manifest['scope_id'], 'out': str(args.out),
                      'checks': manifest['checks'], 'warnings': manifest['warnings']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
