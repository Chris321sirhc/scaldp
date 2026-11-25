"""Forward teacher admission preserves the depth student's sensor contracts."""
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scaldp.envs.recipe import configure_scan_teacher_input
from scaldp.envs.scan_teacher import ScanTeacherObservation
from scaldp.observations.contracts import facts, freeze
from scaldp.inference.adapters.native import source_recipe

ROOT = Path(__file__).resolve().parents[2]


def recipe():
    import mjlab.tasks
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg
    return load_env_cfg('Unitree-Go2-Rough-G1Cmd-Depth', play=False)


class ForwardScanTeacherTests(unittest.TestCase):
    def test_separate_sensor_preserves_all_student_groups_and_sensors(self):
        cfg = recipe()
        before_groups, before_sensors = facts(cfg.observations), facts(cfg.scene.sensors)
        configure_scan_teacher_input(cfg, 'Unitree-Go2-Rough-G1Cmd-FwdScan')
        for name, group in before_groups.items():
            self.assertEqual(facts(cfg.observations[name]), group)
        self.assertEqual(facts(cfg.scene.sensors)[:len(before_sensors)], before_sensors)
        self.assertEqual(cfg.scene.sensors[-1].name, 'teacher_forward_terrain_scan')
        provider = ScanTeacherObservation(cfg)
        provider.refresh({'teacher_scan': torch.zeros(2, 388)}, {},
                         batch_size=2, device=torch.device('cpu'))
        signature, scan = provider.observation()
        self.assertEqual(scan.shape, (2, 388))
        for family in ('Stairs', 'Slopes', 'Rough', 'Waves'):
            ref = SimpleNamespace(observation_profile='scan', provenance={
                'training_task_id': f'Unitree-Go2-{family}-G1Cmd-FwdScan'})
            self.assertEqual(signature, freeze(source_recipe(ref)[2]))
        self.assertEqual(len(signature['sensors']), 1)
        for wrong in (234, 389):
            with self.assertRaises(ValueError):
                provider.refresh({'teacher_scan': torch.zeros(2, wrong)}, {},
                                 batch_size=2, device=torch.device('cpu'))
            with self.assertRaises(RuntimeError):
                provider.observation()

    def test_forward_sensor_and_noise_drift_are_rejected(self):
        base = recipe()
        configure_scan_teacher_input(base, 'Unitree-Go2-Stairs-G1Cmd-FwdScan')
        for drift in ('pattern', 'noise'):
            cfg = copy.deepcopy(base)
            if drift == 'pattern':
                cfg.scene.sensors[-1].pattern.resolution = .2
            else:
                cfg.observations['teacher_scan'].terms['height_scan'].noise.n_max += .01
            with self.subTest(drift=drift), self.assertRaisesRegex(ValueError, 'signature'):
                ScanTeacherObservation(cfg)


class ForwardScanContractTests(unittest.TestCase):
    @staticmethod
    def config(student, mode):
        from scaldp.config import load_config
        cfg = load_config(ROOT / f'configs/trudi/final_go2_depth_mixed_{student}_{mode}.yaml')
        cfg['contract'].update(teacher_kind='fwdscan_actor', teacher_observation_dim=388)
        key = 'action_matching' if mode.startswith('am') else 'guided_distillation'
        cfg[key]['teacher']['observation_dim'] = 388
        return cfg

    def test_kd_and_am_admit_both_students_and_stamp_distinct_schemas(self):
        from scaldp.config import validate_config
        from scaldp.checkpoints.contracts import depth_checkpoint_schemas
        from scaldp.checkpoints.depth import depth_policy_schema, depth_policy_schema_version
        from scaldp.config_guided import parse_guided_settings, parse_depth_am_teacher_settings
        for student in ('trudi', 'gaussian'):
            for mode in ('kd1', 'am1'):
                with self.subTest(student=student, mode=mode):
                    cfg = self.config(student, mode)
                    validate_config(cfg)
                    settings = (parse_depth_am_teacher_settings(cfg) if mode == 'am1'
                                else parse_guided_settings(cfg))
                    self.assertEqual(settings.teacher.observation_dim, 388)
                    depth_checkpoint_schemas(cfg)
                    schema = depth_policy_schema(cfg)
                    self.assertEqual(schema['observation']['teacher_kind'], 'fwdscan_actor')
                    self.assertIn(depth_policy_schema_version(schema, task_id=cfg['task_id']), (2, 3))
                    for width in (234, 389):
                        wrong = copy.deepcopy(cfg)
                        wrong['contract']['teacher_observation_dim'] = width
                        with self.assertRaises(ValueError):
                            validate_config(wrong)
                        with self.assertRaises(ValueError):
                            depth_checkpoint_schemas(wrong)

    def test_h1a_forward_teachers_keep_single_family_routes(self):
        from scaldp.config import validate_config
        from scaldp.config_guided import parse_guided_settings, parse_depth_am_teacher_settings
        from tests.trudi.test_h1a_depth_recipes import H1aRecipeTests
        H1aRecipeTests.setUpClass()
        try:
            for (family, student, mode), original in H1aRecipeTests.configs.items():
                if mode == 'zero':
                    continue
                with self.subTest(family=family, student=student, mode=mode):
                    cfg = copy.deepcopy(original)
                    cfg['contract'].update(teacher_kind='fwdscan_actor', teacher_observation_dim=388)
                    key = 'action_matching' if mode == 'am' else 'guided_distillation'
                    cfg[key]['teacher']['observation_dim'] = 388
                    validate_config(cfg)
                    settings = (parse_depth_am_teacher_settings(cfg) if mode == 'am'
                                else parse_guided_settings(cfg))
                    self.assertEqual(settings.routing.families, (family,))
                    self.assertEqual(settings.teacher.observation_dim, 388)
        finally:
            H1aRecipeTests.tearDownClass()

    def test_selected_bundle_resolves_all_four_teachers_with_native_normalization(self):
        from scaldp.supervision.ppo import load_teacher_manifest
        from scaldp.supervision.manifests import load_teacher_records
        manifest = ROOT / 'configs/go2_teachers/fwdscan/artifacts.json'
        records = load_teacher_records(manifest, require_all_families=False)
        self.assertEqual(set(records), {
            'go2_stairs_g1cmd', 'go2_slopes_g1cmd',
            'go2_rough_g1cmd', 'go2_waves_g1cmd',
        })
        self.assertEqual({record.normalizer_epsilon for record in records.values()}, {0.01})
        teachers = load_teacher_manifest(
            manifest, ROOT, device='cpu', families=('stairs', 'slopes', 'rough', 'waves')
        )
        self.assertEqual(teachers.families, ('stairs', 'slopes', 'rough', 'waves'))
        self.assertEqual(
            {(teacher.observation_dim, teacher.action_dim) for teacher in teachers.teachers.values()},
            {(388, 12)},
        )
        from scaldp.config import load_config
        from scaldp.supervision.guided_kd import resolve_guided_config
        for actor in ('trudi', 'gaussian'):
            with self.subTest(actor=actor):
                config = load_config(
                    ROOT / f'configs/trudi/final_go2_depth_mixed_{actor}_kd1.yaml'
                )
                resolve_guided_config(config, None, ROOT)
                teacher = config['guided_distillation']['teacher']
                std_sources = config['guided_distillation']['smoothing_std_source']['per_family']
                self.assertEqual(set(std_sources), {'stairs', 'slopes', 'rough', 'waves'})
                self.assertTrue(all(
                    len(source['teacher_std']) == 12
                    for source in std_sources.values()
                ))
                if actor == 'gaussian':
                    self.assertEqual(set(teacher['teacher_sigma_latent']), set(std_sources))
                    self.assertTrue(all(
                        len(values) == 12 and all(value > 0 for value in values)
                        for values in teacher['teacher_sigma_latent'].values()
                    ))

    def test_checkpoint_metadata_pins_the_configured_manifest(self):
        import hashlib
        import json
        import tempfile
        from scaldp.runs.metadata import checkpoint_metadata
        for mode in ('kd1', 'am1'):
            cfg = self.config('trudi', mode)
            key = 'action_matching' if mode == 'am1' else 'guided_distillation'
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                manifest = json.loads((ROOT / 'configs/go2_teachers/artifacts.json').read_text())
                path = root / 'forward.json'
                path.write_text(json.dumps(manifest))
                cfg[key]['teacher']['manifest'] = 'forward.json'
                metadata = checkpoint_metadata(cfg, root, 'ode')
                self.assertEqual(metadata['teacher_manifest'], 'forward.json')
                self.assertEqual(metadata['teacher_manifest_sha256'],
                                 hashlib.sha256(path.read_bytes()).hexdigest())

    def test_teacher_gate_uses_forward_task_width_and_keeps_robot_defaults(self):
        from scaldp.tasks import teacher_contract_for_task
        for family in ('Stairs', 'Slopes', 'Rough', 'Waves'):
            self.assertEqual(teacher_contract_for_task(
                f'Unitree-Go2-{family}-G1Cmd-FwdScan'), (388, 12))
        self.assertEqual(teacher_contract_for_task('Unitree-Go2-Rough-G1Cmd'), (234, 12))
        self.assertEqual(teacher_contract_for_task('Unitree-G1-Stairs'), (285, 29))

    def test_kd_queries_the_cached_forward_scan(self):
        from scaldp.runs.runner import CTrudiMjlabRunner
        runner = object.__new__(CTrudiMjlabRunner)
        runner.config = self.config('trudi', 'kd1')
        scan = torch.ones(2, 388)
        env = SimpleNamespace(diagnostic_teacher_observation=lambda: ({}, scan))
        self.assertIs(runner._teacher_input(env, torch.zeros(2, 47)), scan)

    def test_managed_diagnostics_build_the_forward_teacher_sensor(self):
        from dataclasses import replace
        from scaldp.eval.protocols.mixed import build_mixed_config
        from scaldp.eval.spec import load_suite
        from tests.eval.test_protocols_mixed import cell_for
        suite = load_suite(ROOT / 'eval/configs/suites/go2-depth-final-v1.yaml')
        condition = suite.conditions['mixed']
        profiles = {k: dict(v) for k, v in condition.observation_profiles.items()}
        profiles['depth']['diagnostic_teacher'] = 'fwdscan_actor'
        condition = replace(condition, observation_profiles=profiles)
        cfg = build_mixed_config(replace(cell_for(profile='depth'), condition=condition))
        provider = ScanTeacherObservation(cfg)
        provider.refresh({'teacher_scan': torch.zeros(2, 388)}, {},
                         batch_size=2, device=torch.device('cpu'))
        self.assertEqual(provider.observation()[1].shape, (2, 388))


if __name__ == '__main__':
    unittest.main()
