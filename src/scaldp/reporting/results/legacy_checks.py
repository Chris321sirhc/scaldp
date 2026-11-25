"""Evaluate the old validator's assertions against staged publication evidence."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
from html.parser import HTMLParser
import json
from pathlib import Path

from ...analysis.hashing import sha256_file
from ...analysis.results.naming import COLLECTION, LEGACY_NAMES
from ...analysis.results.schema import NATIVE_RETURN
from ...analysis.results.table import corrected_evals


class VisibleText(HTMLParser):
    """Exclude executable and style text from legacy report-content checks."""
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ('style', 'script'):
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in ('style', 'script'):
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def evaluate(names, root: Path, owners: dict, st, hub_root: Path):
    """Return booleans, explicit omissions and observed/expected coverage.

    A scope without a legacy contract can render synthetic or new campaigns;
    it makes no claim to satisfy the dated collection's validation contract.
    Declared contracts evaluate every applicable name, including missing inputs.
    """
    contract = st.scope.legacy_checks
    if contract and 'comparability_note_conditions' not in contract:
        raise ValueError(
            'scope legacy_checks must declare comparability_note_conditions'
        )
    reverse = {old: new for new, olds in LEGACY_NAMES.items() for old in olds}
    checks, omitted, coverage = {}, [], {}
    cache, hashes = {}, {}

    def skip(name, reason):
        omitted.append(dict(path=name, reason=reason))
        coverage[name] = dict(status='not_applicable', reason=reason)

    def check(name, fn, expected=True):
        try:
            observed = fn()
            passed = observed == expected
            entry = dict(status='evaluated', check=name, observed=observed, expected=expected)
        except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
            passed = False
            entry = dict(status='evaluated', check=name, expected=expected, error=str(error))
        checks[name] = bool(passed)
        entry['result'] = bool(passed)
        coverage[name] = entry

    def target(old):
        return reverse[f'{COLLECTION}/{old}']

    def rows(old):
        path = target(old)
        if path not in cache:
            with (root / path).open(newline='', encoding='utf-8') as stream:
                cache[path] = list(csv.DictReader(stream))
        data = cache[path]
        if old.startswith('gaussian-') and old in ('gaussian-curve-rows.csv', 'gaussian-curves.csv'):
            return [r for r in data if r['student'] == 'gaussian']
        if old in ('trudi-curve-rows.csv', 'trudi-curves.csv'):
            return [r for r in data if r['student'] == 'trudi']
        return data

    def digest(path):
        if path not in hashes:
            hashes[path] = sha256_file(Path(path))[0]
        return hashes[path]

    def hashes_match(old, path_key, hash_key):
        data = rows(old)
        for r in data:
            observed = digest(r[path_key])
            if observed != r[hash_key]:
                raise ValueError(f'{r[path_key]}: observed sha256={observed}, expected={r[hash_key]}')
        return bool(data)

    def count(name, fn):
        try:
            expected = contract['counts'][name]
        except KeyError:
            checks[name] = False
            coverage[name] = dict(status='evaluated', check=name, result=False,
                                  error='scope legacy_checks.counts lacks this expectation')
            return
        check(name, fn, expected)

    def proof_for(data, final=False):
        proof = rows('reader-proof.json')
        index = defaultdict(list)
        for r in proof:
            key = (r['run_id'], r['transitions'], r['condition'], r['terrain_row'])
            index[key].append(r)
        selected = {}
        for r in data:
            condition = r['condition'] if final else st.scope.headline_condition
            key = (r['run_id'], r['transitions'], condition, r['terrain_row'])
            matches = [p for p in index[key] if p['admission'] == 'admitted'
                       and p['summary_sha256'] == r['summary_sha256' if final else 'source_sha256']]
            if len(matches) != 1:
                raise ValueError(f'{key}: expected one matching admitted owner receipt, observed {len(matches)}')
            selected[key] = matches[0]
        return len(selected)

    def original_contrasts():
        with (hub_root / contract['original_contrasts']).open(newline='') as stream:
            old = [r for r in csv.DictReader(stream) if r['condition'] in st.scope.conditions]
        new = {(r['hypothesis'], r['condition'], r['comparison']): r for r in rows('pairwise-comparisons.csv')}
        for r in old:
            key = (r['hypothesis'], r['condition'], r['comparison'])
            for field, expected in r.items():
                observed = new[key][field]
                if observed != expected:
                    raise ValueError(f'{key}/{field}: observed={observed!r}, expected={expected!r}')
        return bool(old)

    def native_teacher():
        return [r for r in rows('teacher-reference.csv') if r['metric'] == NATIVE_RETURN]

    def teacher_cells():
        if contract.get('teacher_reference'):
            ref = json.loads((hub_root / contract['teacher_reference']).read_text())
            return {(r['condition'], int(r['row'])): r['metrics'][NATIVE_RETURN]['mean']
                    for r in ref['cells'] if r['condition'] in st.scope.conditions}
        teacher_ids = set(st.runs.loc[st.runs.cohort == 'teacher-reference', 'run_id'])
        ev = corrected_evals(st)
        cells = ev.loc[ev.run_id.isin(teacher_ids) & (ev.metric == NATIVE_RETURN) & (ev.statistic == 'mean')]
        result = {}
        for r in cells.to_dict('records'):
            key = (r['condition'], int(r['terrain_row']))
            if key in result:
                raise ValueError(f'duplicate teacher cell {key}')
            result[key] = float(r['value'])
        return result

    def teacher_reference():
        if contract.get('teacher_reference'):
            return json.loads((hub_root / contract['teacher_reference']).read_text())['reference_return']
        cells = teacher_cells()
        return sum(cells[(st.scope.headline_condition, k)] for k in st.scope.rows) / len(st.scope.rows)

    def teacher_rows():
        data, cells = native_teacher(), teacher_cells()
        expected = contract['counts']['teacher rows keep their condition']
        if len(data) != expected:
            raise ValueError(f'native teacher rows: observed={len(data)}, expected={expected}')
        return (all(abs(float(r['value']) - cells[(r['condition'], int(r['terrain_row']))]) < 1e-12
                        for r in data if r['terrain_row'] != 'equal-row mean')
                and {(r['condition'], int(r['terrain_row'])) for r in data if r['terrain_row'] != 'equal-row mean'}
                == {(c, k) for c in st.scope.conditions for k in st.scope.rows})

    def fingerprints():
        fp = defaultdict(set)
        for r in rows('gaussian-curve-rows.csv'):
            fp[(int(r['transitions']), int(r['terrain_row']))].add(r['fingerprint'])
        return fp

    def info():
        return json.loads((root / target('curve-comparability.json')).read_text())['data']

    def catalogue_file(name):
        rid = name.removeprefix('catalogue file ')
        row = next(r for r in rows('catalogue-map.csv') if r['id'] == rid)
        path = target(row['file'])
        return path in owners and (root / path).is_file()

    def sampled_diagnostics():
        lines, total = {}, 0
        with gzip.open(root / target('diagnostic-histories.csv.gz'), 'rt') as stream:
            for total, r in enumerate(csv.DictReader(stream), 1):
                if total % 1000:
                    continue
                if r['source'] not in lines:
                    lines[r['source']] = Path(r['source']).read_text().splitlines()
                raw = json.loads(lines[r['source']][int(r['source_line']) - 1])
                if float(r['value']) != raw[r['raw_key']]:
                    return False
        return total > 0

    def report_text():
        parser = VisibleText()
        parser.feed((root / 'index.html').read_text())
        return ' '.join(parser.parts)

    campaign_hashes, corrected_sources = {}, None

    def campaign_summary(r, condition, path_key, hash_key):
        nonlocal corrected_sources
        required = st.scope.required_corrections[condition]
        if corrected_sources is None:
            ev = corrected_evals(st)
            corrected_sources = {
                (p, h, c) for p, h, c, correction in ev[
                    ['summary_path', 'summary_sha256', 'condition', 'correction']
                ].itertuples(index=False, name=None)
                if correction == st.scope.required_corrections.get(c)
            }
        if condition not in campaign_hashes:
            evidence = contract['campaign_provenance'][condition]
            allowed = set()
            for pattern in evidence.get('hash_manifests', []):
                manifests = sorted(hub_root.glob(pattern))
                if not manifests:
                    raise ValueError(f'no campaign hash manifests match {pattern}')
                for manifest in manifests:
                    allowed.update(value for path, value in json.loads(manifest.read_text()).items()
                                   if path.endswith('/summary.json'))
            for pattern in evidence.get('grids', []):
                grids = sorted(hub_root.glob(pattern))
                if not grids:
                    raise ValueError(f'no campaign grids match {pattern}')
                for path in grids:
                    grid = json.loads(path.read_text())
                    if grid['spawn_rule']['id'] != required:
                        raise ValueError(f'{path}: campaign correction differs from {required}')
                    for checkpoint in grid['checkpoints']:
                        if condition not in checkpoint['conditions']:
                            continue
                        for cell in checkpoint['cells']:
                            summary = path.parent / str(checkpoint['transitions']) / 'out' / cell / 'summary.json'
                            allowed.add(digest(str(summary)))
            if not allowed:
                raise ValueError(f'{condition}: campaign evidence contains no summaries')
            campaign_hashes[condition] = allowed
        path, expected = r[path_key], r[hash_key]
        observed = digest(path)
        if (observed != expected or observed not in campaign_hashes[condition]
                or (path, expected, condition) not in corrected_sources):
            raise ValueError(f'{path}: summary lacks matching {condition}/{required} campaign provenance')
        return True

    def no_baseline_pooling():
        zero = next(r for r in rows('gaussian-auc-summaries.csv') if r['arm'] == 'zero')
        mixed = any(len(v) > 1 for v in fingerprints().values())
        return not mixed or zero['iqm'] == ''

    funcs = {
        'trudi mixed/waves rows from campaign harvest': lambda: all(campaign_summary(r, r['condition'], 'summary_path', 'summary_sha256') for r in rows('row-metrics.csv') if r['student'] == 'trudi' and r['condition'] in st.scope.required_corrections),
        'no pending cells': lambda: all(r['status'] == 'available' for r in rows('combination-matrix.csv')),
        'no blank available values': lambda: all(r['value'] != '' for r in rows('combination-matrix.csv') if r['status'] == 'available'),
        'cross-family corrected contrasts carry comparability note': lambda: all(bool(r['comparability_note']) == (r['hypothesis'] == 'H2 scoped' and r['condition'] in contract['comparability_note_conditions']) for r in rows('pairwise-comparisons.csv')),
        'difficulty matrix fully available': lambda: all(r['status'] == 'available' and r['value'] != '' for r in rows('difficulty-matrix.csv')),
        'original contrasts unchanged': original_contrasts,
        'all final summary hashes match': lambda: hashes_match('row-metrics.csv', 'summary_path', 'summary_sha256'),
        'all curve summary hashes match': lambda: hashes_match('gaussian-curve-rows.csv', 'source', 'source_sha256'),
        'all trudi curve summary hashes match': lambda: hashes_match('trudi-curve-rows.csv', 'source', 'source_sha256'),
        'trudi curves from campaign harvest': lambda: all(campaign_summary(r, st.scope.headline_condition, 'source', 'source_sha256') for r in rows('trudi-curve-rows.csv')),
        'teacher reference row exact': lambda: any(abs(float(r['value']) - teacher_reference()) < 1e-12 and r['terrain_row'] == 'equal-row mean' for r in native_teacher()),
        'teacher rows keep their condition': teacher_rows,
        'teacher mixed equal-row mean reproduces reducer': lambda: abs(sum(teacher_cells()[(st.scope.headline_condition, k)] for k in st.scope.rows) / len(st.scope.rows) - teacher_reference()) < 1e-9,
        'teacher reference outside student statistics': lambda: not any(r.get('student') for r in rows('teacher-reference.csv')) and all(r['student'] in st.scope.students for r in rows('seed-values.csv')),
        'common-window fingerprints agree': lambda: all(len(v) == 1 for (t, _), v in fingerprints().items() if t in info()['common_window']),
        'no mixed-runtime baseline pooling': no_baseline_pooling,
        'compute component completeness': lambda: all(r['updates'] == r['collection_count'] == r['learning_count'] for r in rows('compute.csv')),
        'telemetry hashes': lambda: hashes_match('telemetry-sources.json', 'source_path', 'source_sha256'),
        'diagnostic rows nonempty and sampled source values exact': sampled_diagnostics,
        'all sections complete': lambda: 'Collection in progress' not in report_text(),
        'no stale pending markers': lambda: 'H-E181' not in report_text(),
    }
    counts = {
        'final run coverage': lambda: len({r['run_id'] for r in rows('row-metrics.csv')}),
        'raw rows complete': lambda: len(rows('row-metrics.csv')),
        'complete matrix': lambda: len(rows('combination-matrix.csv')),
        'all original contrasts': lambda: len(rows('pairwise-comparisons.csv')),
        'trudi mixed waves contrasts present': lambda: len([r for r in rows('pairwise-comparisons.csv') if r['condition'] in st.scope.required_corrections and r['comparison'].startswith('trudi/')]),
        'all pairwise native returns': lambda: len(rows('all-pairs-native-return.csv')),
        'all supporting interactions': lambda: len(rows('fixed-weight-interactions.csv')),
        'complete difficulty matrix': lambda: len(rows('difficulty-matrix.csv')),
        'all final owner receipts pass': lambda: proof_for(rows('row-metrics.csv'), final=True),
        'all curve owner receipts pass': lambda: proof_for(rows('gaussian-curve-rows.csv')),
        'all trudi curve owner receipts pass': lambda: proof_for(rows('trudi-curve-rows.csv')),
        'trudi curve grid': lambda: [len(rows('trudi-curve-rows.csv')), len(rows('trudi-curves.csv'))],
        'mismatch explicitly segmented': lambda: [sum(len(v) > 1 for v in fingerprints().values()), len(info()['common_window'])],
        'shared-window complete': lambda: len(rows('gaussian-common-window-auc.csv')),
        'curve grid': lambda: [len(rows('gaussian-curve-rows.csv')), len(rows('gaussian-curves.csv')), len(rows('gaussian-auc.csv'))],
        'all row effects': lambda: len(rows('difficulty-differences.csv')),
        'all metric effects': lambda: len(rows('quality-differences.csv')),
        'summaries complete': lambda: len(rows('summaries.csv')),
        'catalogue complete': lambda: len(rows('catalogue-map.csv')),
    }
    for name in names:
        if not contract:
            skip(name, 'Scope declares no dated legacy validation contract.')
        elif name.startswith('link '):
            path = reverse.get(f'{COLLECTION}/{name[5:]}')
            if path is None:
                skip(name, 'Legacy navigation has no published artifact counterpart in LEGACY_NAMES.')
            else:
                check(name, lambda path=path: path in owners and (root / path).is_file())
                coverage[name]['target'] = path
        elif name == 'campaign receipts recorded':
            skip(name, 'Legacy corrected-campaign source_id receipts have no counterpart in input-proof; summary provenance is checked separately.')
        elif name == 'report tables and terse bullets only':
            skip(name, 'Markdown line-prefix grammar has no counterpart in the HTML renderer with controls, paragraphs and media.')
        elif name.startswith('catalogue file '):
            check(name, lambda name=name: catalogue_file(name))
        elif name in counts:
            count(name, counts[name])
        else:
            check(name, funcs[name])
    return checks, omitted, coverage


def refuse_failed(checks, coverage):
    failures = {name: coverage[name] for name, value in checks.items() if not value}
    if failures:
        error = ValueError('legacy checks failed: ' + json.dumps(failures, sort_keys=True))
        error.legacy_check_coverage = coverage
        error.legacy_checks = checks
        raise error
