"""The registered screen must survive both halves and reject unsupported evidence."""
from pathlib import Path
import shutil
import numpy as np
import pytest
from scaldp.reporting.thesis.state_matched import joint_screen, screen_matrix, verify_archive, verify_inputs, sha256

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'docs/reports/2026-11-16-f18-state-matched'


def test_repeated_two_modes_pass_all_six_checks():
    rng = np.random.default_rng(20)
    half = np.r_[rng.normal(-.55,.035,128), rng.normal(.55,.035,128)]
    result = joint_screen(np.tile(half,2))
    assert result['pass'] and len(result['replicates']) == 6
    assert all(v['pass'] for v in result['replicates'])


def test_one_mode_fails_and_split_disagreement_cannot_pass():
    rng = np.random.default_rng(21)
    single = np.clip(rng.normal(0,.08,512),-.9,.9)
    assert not joint_screen(single)['pass']
    mixed = np.r_[rng.normal(-.55,.035,128),rng.normal(.55,.035,128),single[:256]]
    result = joint_screen(mixed)
    assert not result['pass']
    assert all(not v['pass'] for v in result['replicates'] if v['subset']=='second_half')


def test_boundary_peaks_are_not_interior_modes():
    assert not joint_screen(np.tile([-1.,1.],256))['pass']
    with pytest.raises(ValueError):
        joint_screen(np.ones(32))


def test_harvest_integrity_and_fixed_display_identity():
    r = verify_inputs(ARCHIVE)
    assert len(r['records']) == 24 and r['records'][0]['env_id']==0
    assert r['records'][0]['joint_order'][0] == 'FL_hip_joint'
    assert sha256(ROOT/'docs/reports/2026-11-16-deck-figures-v2/methods/by-id/F18.png') == 'abebfb570b59a742b79196ecf8e4b0ba797fb2785809147ecb15b9c8197bda5f'


def test_changed_harvest_is_rejected(tmp_path):
    archive = tmp_path/'archive'
    shutil.copytree(ARCHIVE/'raw',archive/'raw')
    (archive/'raw/samples.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='harvest hash mismatch'):
        verify_inputs(archive)


def test_all_joints_selection_is_the_registered_screen():
    passes = screen_matrix(ARCHIVE, verify_archive(ARCHIVE))
    assert passes.shape == (24, 12) and passes.sum() == 24 and passes.any(axis=1).sum() == 14
    assert not passes[0].any()


def test_all_joints_refuses_changed_archive_file(tmp_path):
    archive = tmp_path/'archive'
    shutil.copytree(ARCHIVE, archive)
    screen = archive/'joint-screen.csv'
    screen.write_text(screen.read_text().replace('FL_hip_joint,0', 'FL_hip_joint,1', 1))
    with pytest.raises(ValueError, match='archive hash mismatch: joint-screen.csv'):
        verify_archive(archive)
