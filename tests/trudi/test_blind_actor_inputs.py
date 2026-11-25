"""Actor-only camera ablation retains depth-world, critic and teacher contracts."""
from __future__ import annotations

import copy
from pathlib import Path
import unittest
import json
import tempfile
from types import SimpleNamespace

import torch
from scaldp.config import load_config, validate_config
from scaldp.config_action_matching import load_action_matching_config
from scaldp.inference.loading import base_model
from scaldp.observations.specs import resolve_actor_inputs
from scaldp.observations.inputs import actor_camera_shape
from scaldp.trainers.base import create_base_trainer

ROOT = Path(__file__).resolve().parents[2]


def config_for(student, arm):
    loader = load_action_matching_config if arm == 'am3' else load_config
    config = loader(ROOT / f'configs/trudi/final_go2_blind_mixed_{student}_{arm}.yaml')
    # Assembly needs resolved teacher distribution statistics, not weights.
    guided = config.get('guided_distillation')
    if guided and guided['lambda'] > 0:
        families = guided['teacher']['families']
        guided['smoothing_std'] = {f: 0.2 for f in families}
        guided['teacher']['teacher_sigma_latent'] = {f: [0.2] * 12 for f in families}
    config['training'].update(rollout_steps=2, epochs=1, minibatches=1)
    return config


class BlindActorInputsTests(unittest.TestCase):
    def test_six_arms_round_trip_without_camera_or_encoder(self):
        for student in ('gaussian', 'trudi'):
            for arm in ('zero_kd', 'kd3', 'am3'):
                with self.subTest(student=student, arm=arm):
                    config = config_for(student, arm)
                    self.assertEqual(config['contract']['camera_shape'], [1, 58, 87])
                    self.assertEqual(config['contract']['critic_observation_dim'], 1222)
                    self.assertEqual(config['contract']['teacher_observation_dim'], 5093 if arm == 'zero_kd' else 388)
                    self.assertIsNone(actor_camera_shape(config))
                    self.assertNotIn('depth_encoder', config['network'])
                    trainer = create_base_trainer(config, 2, 'cpu')
                    self.assertNotIn('Depth', type(trainer.storage).__name__)
                    payload = trainer.checkpoint_payload()
                    self.assertFalse(any('depth_encoder' in key for key in payload['actor']))
                    self.assertEqual(payload['resolved_config']['contract']['actor_inputs'], ['proprio'])
                    self.assertNotIn('depth_encoder', payload['score_architecture'])
                    from scaldp.checkpoints.contracts import depth_checkpoint_schemas
                    self.assertIsNone(depth_checkpoint_schemas(config)['depth_encoder'])
                    model, normalizer, _, _ = base_model(payload, 'cpu')
                    values = torch.randn(2, 47)
                    with torch.no_grad():
                        before = trainer.actor.sample(trainer.actor_normalizer(values), sampler='ode', generator=torch.Generator().manual_seed(19))
                        after = model.sample(normalizer(values), sampler='ode', generator=torch.Generator().manual_seed(19))
                    torch.testing.assert_close(before, after, rtol=0, atol=0)
                    restored = create_base_trainer(config, 2, 'cpu')
                    restored.load_checkpoint_payload(payload, restore_rng=False)
                    self.assertEqual(restored.actor.observation_dim, 47)

    def test_managed_loader_predicts_from_proprio_only(self):
        from scaldp.eval.interfaces import FileRef, PolicyRef
        from scaldp.inference.adapters.depth import construct
        from scaldp.checkpoints.source import sha256
        for student in ('gaussian', 'trudi'):
            with self.subTest(student=student), tempfile.TemporaryDirectory() as tmp:
                config = config_for(student, 'zero_kd')
                trainer = create_base_trainer(config, 2, 'cpu')
                payload = trainer.checkpoint_payload()
                path = Path(tmp) / 'producer.json'
                path.write_text(json.dumps({'resolved_config': config}))
                ref = PolicyRef('blind', 'go2_depth_gaussian' if student == 'gaussian' else 'go2_depth_trudi',
                                'depth', FileRef(Path('/unused'), '0' * 64), 'ode',
                                {'training_task_id': config['task_id'], 'training_seed': config['seed'],
                                 'transitions': 0, 'source': FileRef(path, sha256(path))})
                described, model, normalizer, predict = construct(ref, payload, 'cpu')
                self.assertEqual(described.architecture['actor_groups'], ('actor',))
                # The depth world still emits a camera. Its values must not
                # influence the actor, even though the transport retains it.
                values = {'actor': torch.zeros(2, 47), 'camera': torch.zeros(2, 1, 58, 87)}
                action = predict(values, SimpleNamespace(actor_seed=0), torch.Generator().manual_seed(19))
                values['camera'].fill_(0.49)
                changed = predict(values, SimpleNamespace(actor_seed=0), torch.Generator().manual_seed(19))
                self.assertEqual(tuple(action.shape), (2, 12))
                torch.testing.assert_close(action, changed, rtol=0, atol=0)

    def test_camera_declaration_retains_depth_config_and_actor(self):
        for student in ('gaussian', 'trudi'):
            config = load_config(ROOT / f'configs/trudi/final_go2_depth_mixed_{student}_zero_kd.yaml')
            before = copy.deepcopy(config)
            resolve_actor_inputs(config)
            self.assertEqual(config, before)
            declaration = config_for(student, 'zero_kd')['observations']
            declaration['inputs']['actor'] = ['proprio', 'depth']
            config['observations'] = declaration
            validate_config(config)
            self.assertEqual(actor_camera_shape(config), (1, 58, 87))
            self.assertEqual(config['network']['depth_encoder'], 'php_small_v1')
            self.assertNotIn('actor_reads_camera', config['contract'])

    def test_blind_resume_refuses_camera_actor(self):
        config = config_for('trudi', 'zero_kd')
        trainer = create_base_trainer(config, 1, 'cpu')
        payload = trainer.checkpoint_payload()
        config = load_config(ROOT / 'configs/trudi/final_go2_depth_mixed_trudi_zero_kd.yaml')
        config['training'].update(rollout_steps=2, epochs=1, minibatches=1)
        camera_trainer = create_base_trainer(config, 1, 'cpu')
        with self.assertRaisesRegex(ValueError, 'actor input change'):
            camera_trainer.load_checkpoint_payload(payload)

    def test_scan_teacher_refresh_precedes_blind_reset_and_step(self):
        from scaldp.envs.mjlab import MjlabAdapter
        from scaldp.observations.observers import Observers
        from scaldp.tasks import get_task_spec
        class Provider:
            def refresh(self, observation, info, **kwargs):
                self.value = observation['teacher_scan'].clone()
            def observation(self):
                return {}, self.value.clone()
        class Env:
            def __init__(self): self.count = 0
            def observations(self):
                self.count += 1
                return {'actor': torch.zeros(2, 47), 'critic': torch.ones(2, 1222),
                        'teacher_scan': torch.full((2, 388), float(self.count))}
            def reset(self): return self.observations(), {}
            def step(self, actions):
                return self.observations(), torch.zeros(2), torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {}
        adapter = MjlabAdapter.__new__(MjlabAdapter)
        adapter.env, adapter.device, adapter.num_envs = Env(), torch.device('cpu'), 2
        adapter.task_id = 'Unitree-Go2-Rough-G1Cmd-Depth'
        adapter.task_spec = get_task_spec(adapter.task_id)
        adapter.actor_reads_camera = False
        adapter._scan_teacher, adapter.step_observers = Provider(), Observers()
        actor, critic = adapter.reset()
        self.assertEqual(tuple(actor.shape), (2, 47))
        self.assertTrue(torch.all(adapter.scan_teacher_observations() == 1))
        adapter.step(torch.zeros(2, 12))
        self.assertTrue(torch.all(adapter.scan_teacher_observations() == 2))
