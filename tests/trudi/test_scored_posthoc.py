"""Admission regression: stale/unlifted scored worlds must never produce clips."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('scored_posthoc', Path(__file__).parents[2]/'scripts/scored_posthoc.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def saved_world(tmp_path, *, spawn=True):
    from scaldp.eval.protocols.spawn import SPAWN_RULE
    data = {'cell': {'condition': {'id': 'mixed'}},
            'provenance': {'terrain_exposure': {'spawn_rule': SPAWN_RULE if spawn else None}}}
    raw = json.dumps(data).encode()
    (tmp_path/'resolved.json').write_bytes(raw)
    (tmp_path/'status.json').write_text(json.dumps({'state':'complete', 'input_hashes':{'resolved_sha256':hashlib.sha256(raw).hexdigest()}}))
    return data


def test_requires_hash_bound_corrected_world(tmp_path):
    expected = saved_world(tmp_path)
    assert module.read_scored(tmp_path) == expected
    (tmp_path/'resolved.json').write_text('{}')
    with pytest.raises(ValueError, match='changed scored world'):
        module.read_scored(tmp_path)


def test_refuses_unlifted_world(tmp_path):
    saved_world(tmp_path, spawn=False)
    with pytest.raises(ValueError, match='corrected mixed'):
        module.read_scored(tmp_path)


def test_accepts_hash_bound_noslopes_world(tmp_path):
    data = saved_world(tmp_path)
    data['cell']['condition']['id'] = 'mixed-noslopes'
    raw = json.dumps(data).encode()
    (tmp_path/'resolved.json').write_bytes(raw)
    (tmp_path/'status.json').write_text(json.dumps({'state':'complete', 'input_hashes':{'resolved_sha256':hashlib.sha256(raw).hexdigest()}}))
    assert module.read_scored(tmp_path) == data


def test_explicit_columns_cover_saved_world_and_default_keeps_first_per_family():
    starts = {'terrain_column': [0, 1, 2, 0], 'family': ['stairs', 'stairs', 'waves', 'stairs']}
    assert module.scored_tiles(starts, ['stairs', 'waves']) == [('stairs', 0), ('waves', 2)]
    assert module.scored_tiles(starts, ['stairs', 'waves'], [0, 1, 2]) == [('stairs', 0), ('stairs', 1), ('waves', 2)]
    for columns in ([3], [0, 0]):
        with pytest.raises(ValueError, match='distinct saved'):
            module.scored_tiles(starts, ['stairs', 'waves'], columns)
    with pytest.raises(ValueError, match='outside requested'):
        module.scored_tiles(starts, ['stairs'], [2])
