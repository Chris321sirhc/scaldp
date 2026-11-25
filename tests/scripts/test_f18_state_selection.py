"""The selection rule must ignore action values and reject completed/invalid routes."""
from scripts.eval_f18_state_matched import select_ids


def test_selects_lowest_active_valid_id_without_slopes():
    result = select_ids({5, 4, 3, 1, 0}, [0, 0, 1, 2, 2, 3],
                        [False, True, True, True, True, True],
                        ('stairs', 'slopes', 'rough', 'waves'))
    assert result == {'stairs': 1, 'rough': 3, 'waves': 5}


def test_missing_stratum_is_not_replaced():
    assert select_ids({0}, [1, 0], [True, True], ('stairs', 'slopes')) == {
        'stairs': None, 'rough': None, 'waves': None}


def test_suite_selects_checkpoint_teacher_source_and_keeps_f13_world():
    import json
    from pathlib import Path
    from scaldp.eval.spec import load_suite

    root = Path(__file__).resolve().parents[2]
    import json, hashlib
    spec = json.loads((root / 'eval/configs/f18-state-matched/spec.json').read_text())
    suite_path = root / 'eval/configs/f18-state-matched' / spec['suite']['path']
    assert hashlib.sha256(suite_path.read_bytes()).hexdigest() == spec['suite']['sha256']
    suite = load_suite(suite_path)
    assert suite.conditions['mixed'].observation_profiles['depth']['diagnostic_teacher'] == 'fwdscan_actor'
    old = json.loads((root / 'eval/configs/action-probe/production-suite.json').read_text())
    new = json.loads(suite_path.read_text())
    new['id'] = old['id']
    new['conditions']['mixed']['observation_profiles']['depth']['diagnostic_teacher'] = 'scan_actor'
    assert new == old  # No terrain, actor/camera, seed, row or rollout change.


def test_teacher_guard_rejects_wrong_source_even_at_same_width():
    from types import SimpleNamespace
    import pytest
    from scripts.eval_f18_state_matched import validate_teacher_observation

    expected = {'sensor': 'forward_terrain_scan'}
    scan = SimpleNamespace(shape=(20, 388))
    validate_teacher_observation(expected, scan, expected, 20)
    with pytest.raises(ValueError, match='facts mismatch'):
        validate_teacher_observation({'sensor': 'terrain_scan'}, scan, expected, 20)
    with pytest.raises(ValueError, match='expected .*388'):
        validate_teacher_observation(expected, SimpleNamespace(shape=(20, 234)), expected, 20)


def test_real_f18_provider_matches_admitted_forward_definition():
    from dataclasses import replace
    from pathlib import Path
    from scaldp.eval.spec import load_suite
    from scaldp.eval.interfaces import EvalCell, FileRef, PolicyRef
    from scaldp.eval.protocols.mixed import build_mixed_config
    from scaldp.envs.scan_teacher import ScanTeacherObservation
    from scaldp.observations.contracts import facts
    from scripts.eval_f18_state_matched import admitted_forward_signature

    root = Path(__file__).resolve().parents[2]
    import json, hashlib
    spec = json.loads((root / 'eval/configs/f18-state-matched/spec.json').read_text())
    suite_path = root / 'eval/configs/f18-state-matched' / spec['suite']['path']
    assert hashlib.sha256(suite_path.read_bytes()).hexdigest() == spec['suite']['sha256']
    suite = load_suite(suite_path)
    condition = suite.conditions['mixed']
    ref = PolicyRef('gaussian-kd-s0', 'go2_depth_gaussian', 'depth',
                    FileRef(Path('unused'), ''), 'ode', {})
    cell = EvalCell('f18', spec['id'], suite.id, ref, condition, 0, condition.episodes, 1.0)
    cfg = build_mixed_config(cell)  # CPU recipe only: no simulation or GPU.
    provider = ScanTeacherObservation(cfg)
    assert provider._observation_dim == 388
    assert facts(provider._signature) == facts(admitted_forward_signature())
    # The original F13 diagnostic really constructs the wrong 234-value provider.
    original = replace(cell.condition, observation_profiles={
        **cell.condition.observation_profiles,
        'depth': {**cell.condition.observation_profiles['depth'], 'diagnostic_teacher': 'scan_actor'},
    })
    wrong = ScanTeacherObservation(build_mixed_config(replace(cell, condition=original)))
    assert wrong._observation_dim == 234
    assert facts(wrong._signature) != facts(provider._signature)
