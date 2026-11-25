"""Rule F18M-1 search: exact PR #115 neighbourhoods, screen equivalence, selection, alignment (synthetic arrays)."""
import hashlib
import json

import numpy as np
import pytest

from scaldp.reporting.thesis import multimodal_search as ms
from scaldp.reporting.thesis.target_distribution import (K, features, neighbourhood, squared_distances,
                                                         target_screen)


@pytest.mark.parametrize('prefix', [130, 1024, 5000])
def test_prefix_walk_equals_pr115_neighbourhood_with_ties_and_caps(prefix):
    rng = np.random.default_rng(3)
    n = 3000
    rows = rng.choice([0, 3], n)
    envs = rng.integers(0, 40, n)  # few trajectories: the cap binds and forces the fallback for small prefixes
    d2 = rng.integers(0, 50, n).astype(float)  # heavy ties
    traj = ms.trajectories(rows, envs)
    for i in range(0, n, 397):
        expected = neighbourhood(d2, rows, envs, int(rows[i]), int(envs[i]))
        got = ms.look_alike_rows(d2, traj, traj[i], prefix=prefix)
        np.testing.assert_array_equal(got, expected)


def test_screen_pool_matches_pr115_rule_on_a_small_pool():
    rng = np.random.default_rng(4)
    n = 400
    rows = np.repeat([0, 3], n // 2)
    envs = np.tile(np.repeat(np.arange(20), 10), 2)
    actor = rng.normal(size=(n, 47))
    camera = rng.normal(size=(n, 1, 58, 87)).astype(np.float16)
    family = rng.integers(0, 3, n).astype(np.int8)
    targets = rng.uniform(-1, 1, size=(n, 12))
    out = ms.screen_pool(features(actor, camera), rows, envs, family, targets, chunk=64)
    d2 = squared_distances(features(actor[:5], camera[:5]), actor, camera)
    for i in range(5):
        np.testing.assert_array_equal(out['index'][i], neighbourhood(d2[i], rows, envs, rows[i], envs[i]))
        np.testing.assert_allclose(out['distance'][i], np.sqrt(d2[i][out['index'][i]]), rtol=1e-9)
        assert list(out['passes'][i]) == [target_screen(targets[out['index'][i], j])['pass'] for j in range(12)]
    assert out['screened'].all()


def test_fast_screen_equals_target_screen():
    rng = np.random.default_rng(5)
    two = np.tile([-.5, -.5, .5, .5], K // 4) + np.linspace(-.02, .02, K)
    lopsided = np.r_[np.full(10, -.6), np.zeros(K - 10)] + rng.normal(0, .03, K)  # fails a half/side mass
    for values in (two, lopsided, np.linspace(-.1, .1, K), rng.uniform(-1, 1, K)):
        assert ms.fast_target_pass(values) == target_screen(values)['pass']


def test_scores_use_only_passing_joints():
    passes = np.array([[False, True, True], [False, False, False]])
    share = np.array([[.9, .2, .4], [.99, .99, .99]])
    score, joint = ms.scores(passes, share)
    assert score[0] == .4 and joint[0] == 2 and score[1] == -np.inf


def test_selection_is_greedy_and_diverse():
    rows = np.zeros(6, int)
    envs = np.array([0, 0, 1, 2, 3, 4])
    score = np.array([.9, .8, .7, .6, -np.inf, .6])
    index = np.array([[5, 9], [9, 9], [0, 9], [9, 9], [9, 9], [9, 9]])
    # 1: same trajectory as 0; 2: holds 0 in its set; 5 lies in 0's set; 3 survives; 4 never passes
    assert ms.select_cases(score, index, rows, envs, n=6) == [0, 3]
    assert ms.select_cases(score, index, rows, envs, n=1) == [0]
    assert ms.select_cases(np.full(6, -np.inf), index, rows, envs) == []


def test_peak_alignment_labels():
    target = np.tile([-.5, .5], K // 2) + np.linspace(-.02, .02, K)
    rng = np.random.default_rng(6)
    both = np.clip(np.tile([-.45, .55], 256) + rng.normal(0, .03, 512), -1, 1)
    one = np.clip(-.5 + rng.normal(0, .03, 512), -1, 1)
    elsewhere = np.clip(.95 + rng.normal(0, .01, 512), -1, 1)
    assert ms.peak_alignment(target, both, 0.0)['alignment'] == 'aligned'
    assert ms.peak_alignment(target, one, -.5)['alignment'] == 'partial'
    result = ms.peak_alignment(target, elsewhere, 0.0)
    assert result['alignment'] == 'not aligned' and not result['gaussian_at_a_target_peak']


def test_side_composition_counts_experts_per_side():
    values = np.r_[np.full(64, -.5), np.full(64, .5)] + np.linspace(-.02, .02, K)
    family = np.r_[np.zeros(60, int), np.ones(4, int), np.full(64, 2)]
    pair = ms.side_composition(values, family)['pair']
    assert pair['left'] == {'stairs': 60, 'rough': 4, 'waves': 0}
    assert pair['right'] == {'stairs': 0, 'rough': 0, 'waves': 64}


def _harvest(tmp_path, receipt):
    np.savez(tmp_path / 'pool.npz', row=np.zeros(1))
    np.savez(tmp_path / 'references.npz', obs0_diffusion_b=np.zeros(12), obs0_diffusion_c=np.ones(12))
    (tmp_path / 'receipt.json').write_text(json.dumps(receipt))
    lines = [f"{hashlib.sha256((tmp_path / n).read_bytes()).hexdigest()}  {n}"
             for n in ('pool.npz', 'references.npz', 'receipt.json')]
    (tmp_path / 'harvest.sha256').write_text('\n'.join(lines) + '\n')


def test_harvest_refuses_tampering_smoke_and_uncovered_files(tmp_path):
    _harvest(tmp_path, {'smoke': False})
    assert ms.verify_pool_harvest(tmp_path) == {'smoke': False}
    np.testing.assert_array_equal(ms.action_box(tmp_path)[1], np.ones(12))
    _harvest(tmp_path, {'smoke': True})
    with pytest.raises(ValueError, match='smoke'):
        ms.verify_pool_harvest(tmp_path)
    _harvest(tmp_path, {'smoke': False})
    np.savez(tmp_path / 'pool.npz', row=np.ones(1))
    with pytest.raises(ValueError, match='hash mismatch'):
        ms.verify_pool_harvest(tmp_path)
    _harvest(tmp_path, {'smoke': False})
    (tmp_path / 'harvest.sha256').write_text((tmp_path / 'harvest.sha256').read_text().splitlines()[0] + '\n')
    with pytest.raises(ValueError, match='references.npz'):
        ms.verify_pool_harvest(tmp_path)


def test_action_box_must_be_identical_across_references(tmp_path):
    np.savez(tmp_path / 'references.npz', obs0_diffusion_b=np.zeros(12), obs0_diffusion_c=np.ones(12),
             obs1_diffusion_b=np.zeros(12), obs1_diffusion_c=np.full(12, 2.0))
    with pytest.raises(ValueError, match='differs'):
        ms.action_box(tmp_path)


def test_harvest_accepts_nested_manifest_paths_and_refuses_traversal(tmp_path):
    root = tmp_path / 'harvest'
    root.mkdir()
    _harvest(root, {'smoke': False})
    nested = root / 'row-7/wandb/offline-run-x/files'
    nested.mkdir(parents=True)
    (nested / 'requirements.txt').write_text('numpy\n')
    digest_nested = hashlib.sha256((nested / 'requirements.txt').read_bytes()).hexdigest()
    entry = f"{digest_nested}  ./row-7/wandb/offline-run-x/files/requirements.txt"
    manifest = (root / 'harvest.sha256').read_text()
    (root / 'harvest.sha256').write_text(manifest + entry + '\n')
    assert ms.verify_pool_harvest(root) == {'smoke': False}
    (nested / 'requirements.txt').write_text('tampered\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        ms.verify_pool_harvest(root)
    outside = tmp_path / 'outside.txt'
    outside.write_text('x')
    digest = hashlib.sha256(b'x').hexdigest()
    for bad in ('../outside.txt', str(outside), 'row-7/../../outside.txt'):
        (root / 'harvest.sha256').write_text(manifest + f'{digest}  {bad}\n')
        with pytest.raises(ValueError, match='unexpected harvest path'):
            ms.verify_pool_harvest(root)
    (root / 'escape').symlink_to(tmp_path)
    (root / 'harvest.sha256').write_text(manifest + f'{digest}  escape/outside.txt\n')
    with pytest.raises(ValueError, match='unexpected harvest path'):
        ms.verify_pool_harvest(root)


def test_feature_space_is_block_mean_with_z_scored_latent_and_drops_constant_dims():
    rng = np.random.default_rng(7)
    proprio = rng.normal(size=(50, 47))
    latent = np.c_[rng.normal(3.0, 10.0, size=(50, 4)), np.full(50, 2.0)]
    x, meta = ms.feature_space(proprio, latent)
    assert meta == {'latent_dims_kept': 4, 'latent_dims_dropped': 1}
    z = (latent[:, :4] - latent[:, :4].mean(0)) / latent[:, :4].std(0)
    expected = ((proprio - proprio[0]) ** 2).mean(1) + ((z - z[0]) ** 2).mean(1)
    np.testing.assert_allclose(((x - x[0]) ** 2).sum(1), expected, rtol=1e-12, atol=1e-12)


def test_overlap_counts_shared_members():
    a = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    b = np.array([[4, 3, 9, 10], [5, 6, 7, 8]])
    np.testing.assert_allclose(ms.overlap(a, b), [.5, 1.0])


def _pool_harvest(root, groups, camera_seed):
    rng = np.random.default_rng(8)
    n = 320
    pool = {'actor': rng.normal(size=(n, 47)).astype(np.float32),
            'camera': np.random.default_rng(camera_seed).uniform(-.5, .5, (n, 1, 58, 87)).astype(np.float16),
            'teacher_action': rng.uniform(-1, 1, (n, 12)).astype(np.float32),
            'family': rng.integers(0, 3, n).astype(np.int8), 'row': np.repeat([0, 3], n // 2).astype(np.int16),
            'step': np.tile(np.arange(10, 170, 10), n // 16).astype(np.int16),
            'env_id': np.tile(np.repeat(np.arange(20), 8), 2).astype(np.int32)}
    pool['actor_input'] = pool['actor'] * 2.0
    root.mkdir()
    np.savez(root / 'pool.npz', **pool)
    np.savez(root / 'references.npz', obs0_diffusion_b=np.zeros(12), obs0_diffusion_c=np.ones(12))
    (root / 'receipt.json').write_text(json.dumps({'smoke': False, 'student_input_groups': groups}))
    lines = [f"{hashlib.sha256((root / n).read_bytes()).hexdigest()}  {n}"
             for n in ('pool.npz', 'references.npz', 'receipt.json')]
    (root / 'harvest.sha256').write_text('\n'.join(lines) + '\n')
    return pool


def test_blind_receipt_searches_the_actor_input_alone(tmp_path):
    pool = _pool_harvest(tmp_path / 'a', ['actor'], camera_seed=1)
    _pool_harvest(tmp_path / 'b', ['actor'], camera_seed=2)
    summary, a = ms.search(tmp_path / 'a', tmp_path / 'out-a', probe_seed=None)
    _, b = ms.search(tmp_path / 'b', tmp_path / 'out-b', probe_seed=None)
    assert summary['space'] == {'space': 'blind-input'}
    np.testing.assert_array_equal(a['index'], b['index'])  # the camera the blind student never reads is ignored
    rows, envs = pool['row'].astype(int), pool['env_id'].astype(int)
    d2 = squared_distances(features(pool['actor_input'][:3], None), pool['actor_input'], None)
    for i in range(3):
        np.testing.assert_array_equal(a['index'][i], neighbourhood(d2[i], rows, envs, rows[i], envs[i]))
    _pool_harvest(tmp_path / 'c', ['actor', 'camera'], camera_seed=2)
    depth_summary, c = ms.search(tmp_path / 'c', tmp_path / 'out-c', probe_seed=None)
    assert depth_summary['space'] == {'space': 'input'} and not np.array_equal(a['index'], c['index'])
