"""Real CPU world resolution; RGB/actor doubles test labels and disk contracts, not physics."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scaldp.eval.interfaces import EvalCell, FileRef, PolicyDescription, PolicyRef, RuntimePins
from scaldp.eval.protocols.mixed import build_mixed_config
from scaldp.eval.protocols.native import actor_observation_signature, describe_config
from scaldp.eval.protocols.spawn import SPAWN_RULE
from scaldp.eval.resolve import EXPECTED_PIN, resolve_cell
from scaldp.eval.results import _safe
from scaldp.eval.spec import load_suite

ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location('illustration_renderer', ROOT / 'scripts/scored_posthoc.py')
renderer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(renderer)


@pytest.fixture
def source(tmp_path):
    condition = load_suite(ROOT / 'eval/configs/suites/go2-terrain-transfer-v1.yaml').conditions['mixed']
    policy = PolicyRef('student', 'go2_depth_ppo', 'depth', FileRef(tmp_path / 'model_final.pt', '0' * 64),
                       'deterministic_mean', {'training_task_id': 'Unitree-Go2-Stairs-G1Cmd-Depth',
                                              'source': {'path': str(tmp_path / 'producer.json')}})
    cell = EvalCell('fixture--r0--seed0', 'fixture', 'fixture', policy, condition, 0, condition.episodes, 0.25)
    _, observation, action = describe_config(build_mixed_config(cell), cell)
    description = PolicyDescription('student', 'go2', policy.provenance['training_task_id'], 'depth',
        actor_observation_signature(observation), action, 50, (), {}, {}, 'deterministic_mean', {})
    trial = resolve_cell(cell, description, RuntimePins('f' * 40, EXPECTED_PIN, 'sha256:' + '0' * 64))
    directory = tmp_path / 'out/fixture--r0--seed0'
    directory.mkdir(parents=True)
    raw = json.dumps(_safe(trial)).encode()
    (directory / 'resolved.json').write_bytes(raw)
    (directory / 'status.json').write_text(json.dumps({
        'state': 'complete', 'input_hashes': {'resolved_sha256': hashlib.sha256(raw).hexdigest()}}))
    return directory, trial, raw


class EnvDouble:
    """Stands in for the native env base class; records construction and drawing."""

    def __init__(self, cfg, **kwargs):
        self.cfg, self.kwargs = cfg, kwargs

    def update_visualizers(self, visualizer):
        visualizer.append('native')


def render_contract(monkeypatch, source, *, row=0, explicit_none=False, teacher=None, burn_label=True,
                    env_types=None):
    """Exercise the renderer end to end with real resolver and no simulator/model allocation."""
    import scaldp.eval.adapters as adapters
    import scaldp.eval.protocols.mixed as mixed
    import scaldp.envs.instrumentation as instrumentation
    import scaldp.media.video as video
    import scaldp.playback.visuals as visuals
    from scaldp.envs.scan_teacher import ScanTeacherObservation
    import imageio.v2 as imageio

    directory, trial, _ = source
    labels, starts, configs = [], [], []

    class NativeDouble:
        def __init__(self, cfg, task_id, expected, **kwargs):
            self.num_envs, self.task_id, self.task_spec = 1, task_id, None
            terrain = SimpleNamespace(terrain_origins=np.zeros((10, 20, 3)))
            self.env = SimpleNamespace(cfg=cfg, scene=SimpleNamespace(terrain=terrain),
                render=lambda: np.zeros((540, 960, 3), dtype=np.uint8), close=lambda: None)

    class RGBRuntime(mixed.MixedRuntime):
        def __init__(self, cfg, *args, batch_starts, **kwargs):
            # Run the real grid and spawn-rule admission, replacing only native physics.
            super().__init__(cfg, *args, batch_starts=batch_starts, **kwargs)
            configs.append(cfg)
            if env_types is not None:
                env_types.append(kwargs['env_type'])
            if teacher is not None:
                self.scan_teacher = ScanTeacherObservation(cfg)

        def diagnostic_teacher_observation(self):
            return self.scan_teacher.observation()

        def reset(self, seed):
            starts.append(self.starts)
            if teacher is not None:
                import torch
                self.scan_teacher.refresh(
                    {'teacher_scan': torch.full((1, 388), float(self.starts['terrain_column'][0]))},
                    {}, batch_size=1, device=torch.device('cpu'),
                )
            return object()

        def snapshot(self):
            return SimpleNamespace(values={'start_terrain_row': self.starts['terrain_row'],
                                          'start_terrain_column': self.starts['terrain_column']})

        def actor_inputs(self, capabilities):
            return {}

        def step(self, action):
            if teacher is not None:
                # The action handed to physics must come from this tile's expert.
                np.testing.assert_array_equal(action, self.starts['terrain_column'])
            return SimpleNamespace(terminated=[False], truncated=[False], observations=object())

        def close(self):
            pass

    class Writer:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def append_data(self, rgb):
            assert rgb.shape == (540, 960, 3)
            assert rgb[0, 0, 0] == int(burn_label)

    def label(rgb, lines):
        labels.append(lines)
        rgb[0, 0, 0] = 1
        return rgb

    monkeypatch.setattr(adapters, 'describe_policy', lambda policy: trial.policy)
    monkeypatch.setattr(adapters, 'load_actor', lambda *args: SimpleNamespace(
        reset=lambda ids: None, act=lambda observation, context: None, close=lambda: None))
    monkeypatch.setattr(mixed, 'NativeRuntime', NativeDouble)
    monkeypatch.setattr(mixed, 'MixedRuntime', RGBRuntime)
    monkeypatch.setattr(instrumentation, 'make_e3_snapshot_env_class', lambda cls: EnvDouble)
    monkeypatch.setattr(visuals, 'draw_viser_frustum', lambda env, visualizer: visualizer.append('frustum'))
    monkeypatch.setattr(video, '_patch_large_renderer', lambda: None)
    monkeypatch.setattr(video, '_burn_deployment_label', label)
    monkeypatch.setattr(imageio, 'get_writer', lambda *args, **kwargs: Writer())
    monkeypatch.setattr(renderer.subprocess, 'check_output', lambda args, **kwargs: 'a' * 40 if 'rev-parse' in args else '')
    monkeypatch.setenv('SCALDP_WORKING_COMMIT', 'a' * 40)
    args = SimpleNamespace(scored_attempt=directory, checkpoint=trial.cell.policy.checkpoint.path,
        run_dir=directory.parent.parent, device='cpu', fps=50, seconds=0.04,
        out_dir=directory.parent.parent / 'video', terrains=['waves'], columns=[15], rows=[row],
        variant_label='TruDi KD', variant_lambda=0.02, training_seed=1)
    if teacher is not None:
        args.terrains, args.columns = ['stairs', 'rough', 'waves'], [0, 10, 15]
        args.variant_label = args.variant_lambda = args.training_seed = None
    if row != 0 or explicit_none:
        args.illustration_row = row if row != 0 else None
    renderer.render_scored(args, teacher=teacher, burn_label=burn_label)
    manifest_raw = (args.out_dir / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    sidecar = Path(manifest['records'][0]['path']).with_suffix('.metadata.json')
    return manifest, manifest_raw, sidecar.read_bytes(), labels, starts, configs


DEPTH_VISUAL = {
    'depth_visual': 'frustum', 'scan_vis': False, 'depth_inset': False,
    'depth_frustum': {'scale': 0.15, 'line_width_px': 2.0, 'geom_rgba': [200, 200, 200, 0.99],
                      'displayed_rgb_target': [200, 200, 200],
                      'colour_reason': 'Alpha 0.99 skips the additive shadow pass and blends RGB 200 twice'},
}


def test_saved_row_output_is_byte_identical_without_override(monkeypatch, source):
    first = render_contract(monkeypatch, source)
    second = render_contract(monkeypatch, source, explicit_none=True)
    assert first[1:3] == second[1:3]
    manifest, _, sidecar_raw, labels, starts, configs = first
    sidecar = json.loads(sidecar_raw)
    directory, trial, original_raw = source
    assert (directory / 'resolved.json').read_bytes() == original_raw
    assert sidecar == {
        'path': str(directory.parent.parent / 'video/scored_waves_r0c15.mp4'),
        'family': 'waves', 'row': 0, 'column': 15, 'frames': 2, 'steps': 2, 'fps': 50,
        'seconds': 0.04, 'terminated': False, 'truncated': False,
        'initial': {'start_terrain_row': 0, 'start_terrain_column': 15},
        'seeds': dict(trial.cell.condition.seeds),
        'saved_resolved_sha256': hashlib.sha256(original_raw).hexdigest(),
        'world_identity': _safe(trial.world),
        'presentation_changes': {'num_envs': 1, 'viewer.width': 960, 'viewer.height': 540,
                                 'reuse_terrain_between_episodes': True},
        'episode_selection': 'saved scored columns; fresh single-env reset with common role seeds; not the original 200-env batch trajectory',
        **DEPTH_VISUAL,
    }
    assert manifest['schema'] == 'scored-posthoc/v1'
    assert manifest['records'] == [sidecar]
    assert all(lines[0] == 'SCORED-WORLD POSTHOC' for lines in labels)
    assert starts[0]['terrain_row'] == [0]
    assert (configs[0].scene.num_envs, configs[0].viewer.width, configs[0].viewer.height) == (1, 960, 540)


def test_illustration_resolves_unscored_row_and_never_labels_it_scored(monkeypatch, source):
    manifest, raw, sidecar_raw, labels, starts, configs = render_contract(monkeypatch, source, row=5)
    directory, trial, original_raw = source
    sidecar = json.loads(sidecar_raw)
    assert 'SCORED-WORLD' not in raw.decode() + sidecar_raw.decode()
    assert all(lines[0] == 'POSTHOC ILLUSTRATION (unscored row 5)' for lines in labels)
    assert starts[0]['terrain_row'] == [5]
    assert starts[0]['terrain_column'] == [15]
    assert 'saved_resolved_sha256' not in sidecar
    assert manifest['schema'] == 'posthoc-illustration/v1'
    for record in (manifest, sidecar):
        assert record['source_resolved_sha256'] == hashlib.sha256(original_raw).hexdigest()
        assert record['spawn_rule'] == SPAWN_RULE
        resolution = record['fresh_resolution']
        assert resolution['cell']['fields']['row'] == 5
        assert resolution['cell']['fields']['weight'] == 0.0
        assert set(resolution['provenance']['terrain_exposure']['starts']['terrain_row']) == {5}
        assert resolution['observation'] == _safe(trial.observation)
        assert resolution['action'] == _safe(trial.action)
        assert record['fresh_resolution_sha256'] == hashlib.sha256(
            json.dumps(resolution, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert sidecar['seeds'] == dict.fromkeys(('terrain', 'command', 'sensor', 'actor'), 0)
    assert (directory / 'resolved.json').read_bytes() == original_raw
    assert (configs[0].scene.num_envs, configs[0].viewer.width, configs[0].viewer.height) == (1, 960, 540)


def test_illustration_drives_each_saved_column_with_its_frozen_expert(monkeypatch, source):
    from scaldp.observations.contracts import facts

    columns = {'stairs': 0, 'rough': 10, 'waves': 15}
    experts = {f: {'task_id': f'Unitree-Go2-{f.title()}-G1Cmd-FwdScan', 'sha256': str(i) * 64}
               for i, f in enumerate(columns, 1)}

    def act(scan, family):
        np.testing.assert_array_equal(scan.numpy(), np.full((1, 388), columns[family]))
        return [columns[family]]

    student, *_ = render_contract(monkeypatch, source, row=5)
    manifest, _, _, labels, _, configs = render_contract(
        monkeypatch, source, row=5, teacher=(act, {'experts': experts}),
    )
    assert manifest['source_checkpoint_sha256'] == student['checkpoint_sha256']
    assert manifest['fresh_resolution_sha256'] == student['fresh_resolution_sha256']
    assert [(r['family'], r['row'], r['column'], r['frames']) for r in manifest['records']] == [
        (f, 5, c, 2) for f, c in columns.items()
    ]
    for record in manifest['records']:
        assert record['expert'] == experts[record['family']]
        assert record['viewer'] == facts(configs[0].viewer)
    assert [lines[1].split()[1] for lines in labels] == ['stairs', 'stairs', 'rough', 'rough', 'waves', 'waves']

    clean, _, clean_sidecar, clean_labels, *_ = render_contract(
        monkeypatch, source, row=5, teacher=(act, {'experts': experts}), burn_label=False,
    )
    assert not clean_labels
    assert manifest['label_mode'] == 'burned'
    assert clean['label_mode'] == 'none'
    assert json.loads(clean_sidecar) == clean['records'][0]
    assert all(r['label_mode'] == 'none' for r in clean['records'])
    assert clean == {
        **manifest, 'label_mode': 'none',
        'records': [{**r, 'label_mode': 'none'} for r in manifest['records']],
    }


@pytest.mark.parametrize('row', [0, 5])
def test_student_clips_omit_text_only_when_asked(monkeypatch, source, row):
    burned, burned_raw, burned_sidecar, burned_labels, *_ = render_contract(monkeypatch, source, row=row)
    # The default student output predates label_mode and must not gain the key.
    assert burned_labels
    assert 'label_mode' not in burned
    assert 'label_mode' not in json.loads(burned_sidecar)
    assert burned_raw == render_contract(monkeypatch, source, row=row, explicit_none=row == 0)[1]

    clean, _, clean_sidecar, clean_labels, *_ = render_contract(monkeypatch, source, row=row, burn_label=False)
    assert not clean_labels
    assert json.loads(clean_sidecar) == clean['records'][0]
    assert clean == {
        **burned, 'label_mode': 'none',
        'records': [{**r, 'label_mode': 'none'} for r in burned['records']],
    }


def scan_pins(cfg):
    return {s.name: s.debug_vis for s in cfg.scene.sensors if s.name in ('terrain_scan', 'forward_terrain_scan')}


def built_env(env_type, source):
    """Construct the renderer's env type on a fresh scored config with pins on, as the viewer draws them."""
    from scaldp.playback.visuals import configure_scan_vis

    _, trial, _ = source
    cfg = build_mixed_config(trial.cell)
    configure_scan_vis(cfg)
    assert scan_pins(cfg) and all(scan_pins(cfg).values())
    env, drawn = env_type(cfg), []
    env.update_visualizers(drawn)
    return env, drawn


@pytest.mark.parametrize('row', [0, 5])
def test_depth_student_shows_frustum_without_scan_pins(monkeypatch, source, row):
    for burn_label in (True, False):
        env_types = []
        manifest, _, sidecar, *_ = render_contract(
            monkeypatch, source, row=row, burn_label=burn_label, env_types=env_types)
        # The fixture actor declares front_depth, so the visual derives from it.
        assert {k: manifest[k] for k in DEPTH_VISUAL} == DEPTH_VISUAL
        assert json.loads(sidecar) == manifest['records'][0]
        assert all({k: r[k] for k in DEPTH_VISUAL} == DEPTH_VISUAL for r in manifest['records'])
        env, drawn = built_env(env_types[0], source)
        assert not any(scan_pins(env.cfg).values())
        assert env.kwargs == {'render_mode': 'rgb_array'}
        assert drawn == ['native', 'frustum']


def test_expert_clips_keep_scan_pins_and_unchanged_output(monkeypatch, source):
    columns = {'stairs': 0, 'rough': 10, 'waves': 15}
    experts = {f: {'task_id': f'Unitree-Go2-{f.title()}-G1Cmd-FwdScan', 'sha256': str(i) * 64}
               for i, f in enumerate(columns, 1)}
    env_types = []
    manifest, _, sidecar, *_ = render_contract(
        monkeypatch, source, row=5, teacher=(lambda scan, family: [columns[family]], {'experts': experts}),
        env_types=env_types)
    assert not set(DEPTH_VISUAL) & (set(manifest) | set(json.loads(sidecar)))
    env, drawn = built_env(env_types[0], source)
    assert all(scan_pins(env.cfg).values())
    assert drawn == ['native']


@pytest.mark.parametrize('row', [-1, 10, 0, 3, 6, 9])
def test_illustration_refuses_scored_or_out_of_grid_rows(source, row):
    _, trial, _ = source
    with pytest.raises(ValueError, match='illustration'):
        renderer.illustration_row(trial.cell, trial, row, 'cpu')
