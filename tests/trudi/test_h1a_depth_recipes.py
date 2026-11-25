"""H1a templates admit only after explicit selected weights are supplied.

The positive weights below are synthetic test inputs, not campaign selections.
No test trains a policy or changes the four-terrain recipe files.
"""
import copy
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from scaldp.config import load_config_mapping, load_config, require_recipe_launch_parameters, validate_config
from scaldp.config_action_matching import load_action_matching_config
from scaldp.config_guided import parse_guided_settings, parse_depth_am_teacher_settings
from scaldp.checkpoints.contracts import depth_checkpoint_schemas
from scaldp.observations.history import history_stamp
from scaldp.eval.checkpoint_grid import grid_points, prepare_checkpoint
from scaldp.eval.preflight import prepare_trudi
from scaldp.envs.mixed_recipe import resolve_mixed_family_recipe
from scaldp.envs.scan_teacher import ScanTeacherObservation
from scaldp.envs.recipe import configure_scan_teacher_input
from scaldp.runs.naming import run_name, parse_name, recipe_terrain
from scaldp.runs.telemetry import _fallback_group

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('stairs', 'slopes', 'rough', 'waves')
STUDENTS = ('trudi', 'gaussian')
MODES = {'zero': 'zero', 'kd_selected': 'kd', 'am_selected': 'am'}


class H1aRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        (cls.root / 'shared.yaml').write_bytes((ROOT / 'configs/trudi/shared.yaml').read_bytes())
        cls.configs, cls.paths = {}, {}
        cls.templates = list((ROOT / 'configs/trudi').glob('h1a_go2_depth_*.yaml'))
        for family in FAMILIES:
            for student in STUDENTS:
                for suffix, mode in MODES.items():
                    source = ROOT / f'configs/trudi/h1a_go2_depth_{family}_{student}_{suffix}.yaml'
                    raw = load_config_mapping(source)
                    if mode != 'zero':
                        raw['recipe_parameters']['campaign_values']['selected_lambda'] = .01 if mode == 'kd' else 1.
                    path = cls.root / source.name
                    path.write_text(yaml.safe_dump(raw))
                    cls.paths[family, student, mode] = path
                    cls.configs[family, student, mode] = load_config(path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_24_recipes_keep_budget_seeds_observations_and_existing_task_ids(self):
        self.assertEqual(len(self.templates), 24)
        for (family, student, mode), config in self.configs.items():
            with self.subTest(family=family, student=student, mode=mode):
                task = 'Unitree-Go2-Stairs-G1Cmd-Depth' if family == 'stairs' else 'Unitree-Go2-Rough-G1Cmd-Depth'
                self.assertEqual(config['task_id'], task)
                self.assertEqual(config['terrain']['families'], [family])
                self.assertEqual(config['training']['total_transitions'], 150_000_000)
                self.assertEqual(config['training']['checkpoint_interval_transitions'], 15_000_000)
                self.assertEqual(config['recipe_parameters']['campaign_values']['seed_ids'], [0,1,2])
                self.assertTrue(config['recipe_parameters']['observations_ratified_for_real_run'])
                self.assertEqual(config['network']['depth_encoder'], 'php_small_v1')
                self.assertIsNone(history_stamp(config))
                contract = config['contract']
                self.assertEqual((contract['actor_observation_dim'], contract['camera_shape'], contract['critic_observation_dim']), (47,[1,58,87],1222))
                self.assertEqual(grid_points(config), tuple(range(15_000_000,150_000_001,15_000_000)))
                require_recipe_launch_parameters(config)
                depth_checkpoint_schemas(config)

    def test_all_16_selected_weight_templates_refuse_loading_while_unset(self):
        refused = 0
        for path in self.templates:
            raw = yaml.safe_load(path.read_text())
            mode = raw['recipe_parameters']['guidance']
            if mode == 'zero':
                require_recipe_launch_parameters(load_config(path))
                continue
            refused += 1
            key = 'guided_distillation' if mode == 'kd' else 'action_matching'
            self.assertIsNone(raw['recipe_parameters']['campaign_values']['selected_lambda'])
            self.assertIsNone(raw[key]['lambda'])
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, 'requires selected_lambda'):
                load_config(path)
            if mode == 'am':
                with self.assertRaisesRegex(ValueError, 'requires selected_lambda'):
                    load_action_matching_config(path)
        self.assertEqual(refused, 16)

    def test_positive_templates_route_only_their_own_expert(self):
        for (family, student, mode), config in self.configs.items():
            if mode == 'zero':
                self.assertIsNone(config.get('guided_distillation'))
                self.assertIsNone(config.get('action_matching'))
                continue
            if mode == 'am':
                config = load_action_matching_config(self.paths[family, student, mode])
                settings = parse_depth_am_teacher_settings(config)
            else:
                settings = parse_guided_settings(config)
            self.assertEqual(settings.routing.families, (family,))
            self.assertEqual(settings.teacher.observation_dim, 388)
            self.assertEqual(config['contract']['teacher_kind'], 'fwdscan_actor')

    def test_unscoped_singleton_or_cross_family_routes_are_refused(self):
        for family in FAMILIES:
            config = copy.deepcopy(self.configs[family,'trudi','kd'])
            config['recipe_parameters']['scope'] = 'campaign'
            with self.assertRaises(ValueError):
                validate_config(config)
            config = copy.deepcopy(self.configs[family,'trudi','kd'])
            config['terrain']['families'] = ['waves' if family != 'waves' else 'stairs']
            with self.assertRaises(ValueError):
                validate_config(config)
            config = copy.deepcopy(self.configs[family,'trudi','kd'])
            config['recipe_parameters']['campaign_values']['selected_lambda'] = None
            with self.assertRaisesRegex(ValueError, 'selected_lambda'):
                require_recipe_launch_parameters(config)

    def test_filtered_factory_has_only_the_declared_family_and_same_scan_provider(self):
        for family in FAMILIES:
            task = self.configs[family,'trudi','kd']['task_id']
            recipe = resolve_mixed_family_recipe(2,'cpu',0,task_id=task,families=(family,),
                        num_rows=10,num_cols=20,family_allocation='uniform',
                        restrict_to_teacher_subterrains=True,
                        configure_env_cfg=configure_scan_teacher_input)
            self.assertEqual({column.family for column in recipe.column_map}, {family})
            ScanTeacherObservation(recipe.config)

    def test_all_interfaces_preflight_against_family_and_mixed_transfer(self):
        for (family, student, mode), config in self.configs.items():
            with self.subTest(family=family,student=student,mode=mode):
                record = prepare_trudi(config)
                self.assertEqual(set(record['conditions']), {family,'mixed'})

    def test_names_and_wandb_groups_describe_the_filtered_world(self):
        for (family, student, mode), config in self.configs.items():
            name = run_name(config['task_id'],algo=config['run_algorithm'],seed=0,
                            terrain=recipe_terrain(config),uid='job4242')
            self.assertEqual(parse_name(name)['terrain'],family)
            self.assertIn(f'-{family}-',_fallback_group(config))

    def test_grid_scores_family_each_point_and_mixed_transfer_only_at_final(self):
        pins = {'parent_commit':'a'*40,'env_commit':'b'*40,'image_digest':'sha256:'+'c'*64}
        for family in FAMILIES:
            config = self.configs[family,'gaussian','am']
            with tempfile.TemporaryDirectory() as tmp:
                for step, expected in ((15_000_000,{family}),(150_000_000,{family,'mixed'})):
                    checkpoint = Path(tmp) / f'model_{step}.pt'
                    torch.save({'resolved_config':config,'global_transitions':step},checkpoint)
                    _, cells = prepare_checkpoint(checkpoint,Path(tmp)/str(step),root=ROOT,pins=pins)
                    self.assertEqual({c.condition.id for c in cells},expected)
                    self.assertEqual(len(cells),4*len(expected))
                    self.assertEqual({c.episodes for c in cells},{200})
                    self.assertEqual({c.condition.horizon_steps for c in cells},{1000})
