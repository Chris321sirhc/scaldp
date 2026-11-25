"""Registered neighbourhood rule, target screen and harvest refusal (synthetic arrays only)."""
import hashlib

import numpy as np
import pytest

from scaldp.reporting.thesis.target_distribution import (
    K, between_share, features, neighbourhood, squared_distances, target_screen, verify_harvest)


def test_distance_is_block_mean_squared_difference():
    rng = np.random.default_rng(1)
    actor, camera = rng.normal(size=(5, 47)), rng.normal(size=(5, 1, 58, 87)).astype(np.float16)
    d2 = squared_distances(features(actor[:1], camera[:1]), actor, camera, chunk=2)
    cam = camera.astype(np.float64).reshape(5, -1)
    expected = ((actor - actor[0]) ** 2).mean(1) + ((cam - cam[0]) ** 2).mean(1)
    np.testing.assert_allclose(d2[0], expected, rtol=1e-9, atol=1e-9)


def test_neighbourhood_excludes_own_trajectory_and_caps_others():
    n = 400
    rows = np.zeros(n, int)
    envs = np.repeat(np.arange(40), 10)  # 40 trajectories of 10 states each
    d2 = np.arange(n, dtype=float)  # nearest states all sit in env 0, then env 1, ...
    idx = neighbourhood(d2, rows, envs, 0, 0)
    assert len(idx) == K and not np.any(envs[idx] == 0)
    counts = np.bincount(envs[idx])
    assert counts.max() == 8 and len(np.unique(envs[idx])) == K // 8
    assert list(idx[:8]) == list(range(10, 18))  # nearest first, cap drops each trajectory's last 2


def test_neighbourhood_ties_break_by_pool_index_and_refuses_short_pools():
    envs = np.arange(300)
    idx = neighbourhood(np.zeros(300), np.zeros(300, int), envs, 0, 5)
    assert list(idx) == [i for i in range(300) if i != 5][:K]
    with pytest.raises(ValueError, match='fewer than'):
        neighbourhood(np.zeros(100), np.zeros(100, int), np.arange(100), 0, 0)


def test_target_screen_flags_two_routed_modes_and_not_one():
    two = np.tile([-.5, -.5, .5, .5], K // 4)  # both rank-parity halves hold both modes
    assert target_screen(two + np.linspace(-.02, .02, K))['pass']
    assert not target_screen(np.linspace(-.1, .1, K))['pass']
    with pytest.raises(ValueError):
        target_screen(np.zeros(K - 1))


def test_target_screen_counts_values_outside_the_box():
    values = np.linspace(-1.2, 0.0, K)
    assert target_screen(values)['outside_box'] == int(np.sum(values < -1.0))


def test_between_expert_share():
    groups = np.repeat([0, 1], 64)
    separated = np.where(groups[:, None] == 0, -1.0, 1.0) * np.ones((K, 2))
    per, trace = between_share(separated, groups)
    np.testing.assert_allclose(per, 1.0)
    assert trace == pytest.approx(1.0)
    mixed = np.tile([[0.0], [1.0]], (64, 1))  # each group holds both values equally
    per, trace = between_share(mixed, groups[np.r_[0:128:2, 1:128:2]])
    assert per[0] == pytest.approx(0.0) and trace == pytest.approx(0.0)


NAMES = ('inputs.json', 'receipt.json', 'pool.npz', 'references.npz')


def _harvest(path, manifest_names, tamper=False):
    path.mkdir()
    for name in NAMES:
        (path / name).write_bytes(name.encode())
    lines = [f"{hashlib.sha256(name.encode()).hexdigest()}  {name}" for name in manifest_names]
    (path / 'harvest.sha256').write_text('\n'.join(lines) + '\n')
    if tamper:
        (path / 'pool.npz').write_bytes(b'changed after the remote manifest')
    return path


def test_harvest_refuses_tampering_and_partial_manifests(tmp_path):
    with pytest.raises(ValueError, match='hash mismatch: pool.npz'):
        verify_harvest(_harvest(tmp_path / 'tampered', NAMES, tamper=True), tmp_path)
    with pytest.raises(ValueError, match='does not cover'):
        verify_harvest(_harvest(tmp_path / 'partial', NAMES[:3]), tmp_path)
