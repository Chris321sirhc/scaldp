"""F18 single panels (slides 8a/8b): pinned outputs, the toy's illustrative case, raw refusal."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from scaldp.reporting.thesis.method_figures import TOY, toy_lookalike_target
from scaldp.reporting.thesis.state_matched import sha256
from scaldp.reporting.thesis.target_distribution import verify_archived_raw

ROOT = Path(__file__).resolve().parents[2]
PANELS = ROOT / 'docs/reports/2026-11-17-f18-single-panels'
ARCHIVE = ROOT / 'docs/reports/2026-11-17-f18-target-distribution'
# The frame-matched toy panel, pinned apart from the composite toy F18.png (abebfb57..., test_state_matched).
TOY_PANEL_SHA256 = '3e212e0db5901a2bcfcefa8b4720765aee6987e58d9ec61b614b520d56f5e621'


def test_pinned_panels_match_their_hash_record():
    record = json.loads((PANELS / 'panel-hashes.json').read_text())
    assert record['outputs']['F18-8a-toy.png'] == TOY_PANEL_SHA256
    for name, digest in record['outputs'].items():
        assert sha256(PANELS / name) == digest, name
    assert record['toy_generator']['toy'] == TOY


def test_toy_lookalike_set_routes_two_separated_modes():
    t = toy_lookalike_target()
    low, high = t['action'][t['mode'] < 0], t['action'][t['mode'] > 0]
    assert len(low) + len(high) == 128 and len(low) and len(high)
    assert low.max() < t['gaussian_mean'] < high.min()  # the Gaussian action sits in the gap
    draws = t['diffusion']
    assert np.mean(draws < t['gaussian_mean']) == pytest.approx(.5, abs=.1)  # draws cover both modes
    assert np.mean(np.abs(draws - t['gaussian_mean']) < .25) < .05


def test_tampered_archived_raw_is_refused(tmp_path):
    archive = tmp_path / 'archive'
    shutil.copytree(ARCHIVE / 'raw', archive / 'raw')
    shutil.copy(ARCHIVE / 'artifact-hashes.json', archive)
    verify_archived_raw(archive)
    (archive / 'raw/receipt.json').write_text('{}')
    with pytest.raises(ValueError, match='harvest hash mismatch: receipt.json'):
        verify_archived_raw(archive)


def test_shared_ylim_panels_reproduce_their_record(tmp_path):
    """The *-sharedy panels: one density axis, 0 to the larger autoscaled top, reproducible from the archive."""
    from scaldp.reporting.thesis import placeholders
    from scaldp.reporting.thesis.target_distribution import render_single_panels

    record = json.loads((PANELS / 'panel-hashes-sharedy.json').read_text())
    # A prior placeholder render must not leave its Matplotlib style active.
    with placeholders.watermarking():
        placeholders.placeholder_figure('F18', 'F18 placeholder', 'No campaign', tmp_path / 'placeholder.png')
    outputs, _, top = render_single_panels(ARCHIVE, tmp_path, shared_ylim=True)
    assert outputs == record['outputs']
    assert top == pytest.approx(record['shared_ylim']['top'])
    for name, digest in outputs.items():
        assert sha256(PANELS / name) == digest, name
    assert not (tmp_path / '8b-data.csv').exists()
