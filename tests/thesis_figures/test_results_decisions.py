"""F4/F9/F5 refuse incomplete evidence and preserve the published decimals."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from scaldp.reporting.thesis import published_figures as pf
from scaldp.reporting.thesis.figures_plan import by_id


def _scope(tmp_path):
    root = tmp_path / 'scope'
    root.mkdir()
    contrasts, points, teachers = [], [], []
    for student in pf.STUDENTS:
        for arm in pf.ARMS:
            for i, family in enumerate(pf.FAMILIES):
                contrasts.append(dict(question='H1a.1', comparison=f'{student} {arm}: four-terrain − single-terrain',
                                      condition=family, metric=pf.RETURN, estimate=str(i+1), ci95_low=str(i),
                                      ci95_high=str(i+2), status='available', a_run_ids=student+'a', b_run_ids=student+'b'))
        for question in ('H1a.2', 'H1a.2 single-terrain'):
            for i, family in enumerate(pf.FAMILIES):
                r=dict(question=question, comparison=student, condition=family, metric=pf.RETURN,
                       estimate=str(i+1), ci95_low=str(i), ci95_high=str(i+2), status='available',
                       a_run_ids=student+'a', b_run_ids=student+'b')
                contrasts.append(r)
                points.append(dict(question=question, student=student, family=family, disagreement=str((i+1)/10),
                                   estimate=r['estimate'], ci95_low=r['ci95_low'], ci95_high=r['ci95_high'],
                                   a_run_ids=r['a_run_ids'], b_run_ids=r['b_run_ids'], panel_id='p', panel_fingerprint='f'*64))
    for family in pf.CONDITIONS:
        for row in ('0','3','6','9','equal-row mean'):
            teachers.append(dict(role='routed_teacher_reference', condition=family, terrain_row=row,
                                 metric=pf.RETURN, value='10.123456789', trial_se='0.5' if row=='equal-row mean' else '1.0'))
    for name, rows in [('headline-contrasts',contrasts),('h1a2-points',points),('teacher-reference',teachers)]:
        with (root/(name+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    _manifest(root)
    return root


def _manifest(root):
    (root/'manifest.json').write_text(json.dumps(dict(schema_version=pf.MANIFEST_SCHEMA,scope_id='full',
        checks={'complete':True},outputs=[dict(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                       for p in sorted(root.glob('*.csv'))])))


def test_registered_venues():
    for fid in ('F4','F9','F5'):
        assert by_id(fid).kind=='published' and by_id(fid).venue=='main'


@pytest.mark.parametrize('fid', ['F4','F9','F5'])
def test_csv_values_survive_render_and_bytes_repeat(tmp_path, fid):
    scope = _scope(tmp_path)
    a, b = tmp_path/'a', tmp_path/'b'
    files = pf.render(fid, pf.PublishedResults(scope), a)
    other = pf.render(fid, pf.PublishedResults(scope), b)
    assert all(x.read_bytes()==y.read_bytes() for x,y in zip(files,other))
    saved=list(csv.DictReader((a/(fid+'-data.csv')).open()))
    source={'F4':'headline-contrasts','F9':'teacher-reference','F5':'h1a2-points'}[fid]
    expected=list(csv.DictReader((scope/(source+'.csv')).open()))
    if fid=='F4': expected=[r for r in expected if r['question']=='H1a.1']
    assert saved==expected


@pytest.mark.parametrize('name,check', [('headline-contrasts',pf.check_h1a1),('h1a2-points',pf.check_disagreement_points),
                                       ('teacher-reference',pf.check_teacher_reference)])
def test_missing_plot_cell_fails_even_with_valid_manifest(tmp_path,name,check):
    scope=_scope(tmp_path)
    p=scope/(name+'.csv'); lines=p.read_text().splitlines(); p.write_text('\n'.join([lines[0], *lines[2:]])+'\n')
    _manifest(scope)
    assert not check(pf.PublishedResults(scope))['passed']


def test_point_gain_must_match_its_contrast(tmp_path):
    scope=_scope(tmp_path)
    p=scope/'h1a2-points.csv'
    rows=list(csv.DictReader(p.open())); rows[0]['estimate']='1.5'
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    _manifest(scope)
    assert not pf.check_disagreement_points(pf.PublishedResults(scope))['passed']
