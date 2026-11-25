"""The F18 target pool must keep the registered world, steps and admission rule."""
import hashlib
import json
from pathlib import Path

from scripts.eval_f18_target_distribution import pool_members, sample_steps

ROOT = Path(__file__).resolve().parents[2]


def test_sampling_steps_are_registered_and_contain_reference_steps():
    production = sample_steps(False)
    assert production == tuple(range(10, 991, 10)) and len(production) == 99
    assert {50, 150} <= set(production) and 0 not in production
    assert sample_steps(True) == tuple(range(10, 151, 10))


def test_pool_admits_only_active_valid_non_slopes_states():
    families = ('stairs', 'slopes', 'rough', 'waves')
    labels = [0, 1, 2, 3, 0, 3]
    valid = [True, True, True, True, False, True]
    assert pool_members({5, 4, 3, 2, 1}, labels, valid, families) == [
        (2, 'rough'), (3, 'waves'), (5, 'waves')]


def test_world_and_checkpoints_are_the_f18_ones_with_only_ids_changed():
    old_dir, new_dir = ROOT / 'eval/configs/f18-state-matched', ROOT / 'eval/configs/f18-target-distribution'
    new_spec = json.loads((new_dir / 'spec.json').read_text())
    suite_bytes = (new_dir / new_spec['suite']['path']).read_bytes()
    assert hashlib.sha256(suite_bytes).hexdigest() == new_spec['suite']['sha256']
    old_spec = json.loads((old_dir / 'spec.json').read_text())
    old_suite = json.loads((old_dir / 'suite.json').read_text())
    new_suite = json.loads(suite_bytes)
    assert new_suite['id'] == new_spec['id'] == 'f18-target-distribution-v1'
    for old, new in ((old_spec, new_spec), (old_suite, new_suite)):
        new = {**new, 'id': old['id']}
        if 'suite' in new:
            new['suite'] = old['suite']
        assert new == old  # No terrain, row, seed, checkpoint or rollout change.


def test_blind_world_is_the_f18_target_world_with_only_ids_and_students_changed():
    base_dir, blind_dir = ROOT / 'eval/configs/f18-target-distribution', ROOT / 'eval/configs/f18-blind'
    blind_spec = json.loads((blind_dir / 'spec.json').read_text())
    suite_bytes = (blind_dir / blind_spec['suite']['path']).read_bytes()
    assert hashlib.sha256(suite_bytes).hexdigest() == blind_spec['suite']['sha256']
    base_spec = json.loads((base_dir / 'spec.json').read_text())
    base_suite = json.loads((base_dir / 'suite.json').read_text())
    assert {**json.loads(suite_bytes), 'id': base_suite['id']} == base_suite  # No terrain, row or seed change.
    assert blind_spec['runtime'] == base_spec['runtime']
    for policy, loader in (('gaussian-kd-blind-s1', 'go2_depth_gaussian'), ('trudi-kd-blind-s1', 'go2_depth_trudi')):
        ref = blind_spec['policies'][policy]
        assert ref['loader'] == loader and ref['sampling'] == 'ode'
        assert ref['provenance']['training_seed'] == 1 and ref['provenance']['transitions'] == 150208512
        assert 'ablation-blind' in ref['checkpoint']['path']
