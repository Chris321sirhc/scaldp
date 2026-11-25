"""The actor declaration selects normalization; mismatches remain refused."""
from pathlib import Path
from types import SimpleNamespace
import unittest

from mjlab.tasks.registry import load_env_cfg
import mjlab.tasks
import src.tasks

from scaldp.config import load_config
from scaldp.eval.preflight import prepare_trudi, check_trudi_live, PreflightError
from scaldp.observations.normalizer import DepthNormalizer, EmpiricalNormalizer
from scaldp.trainers.base.registry import create_base_trainer

ROOT = Path(__file__).resolve().parents[2]


class BlindPreflightTests(unittest.TestCase):
    def test_depth_and_blind_declarations_and_live_checks_stay_strict(self):
        for reads_camera in (True, False):
            for student in ('trudi', 'gaussian'):
                with self.subTest(reads_camera=reads_camera, student=student):
                    kind = 'depth' if reads_camera else 'blind'
                    config = load_config(ROOT / f'configs/trudi/final_go2_{kind}_mixed_{student}_zero_kd.yaml')
                    config['network'].update(actor_width=16, actor_layers=1, critic_width=16)
                    config['training'].update(rollout_steps=1, minibatches=1)
                    record = prepare_trudi(config)
                    self.assertEqual(record['normalization']['kind'], 'DepthNormalizer' if reads_camera else 'EmpiricalNormalizer')
                    self.assertEqual(record['normalization']['camera'], 'identity' if reads_camera else None)
                    trainer = create_base_trainer(config, 1, 'cpu')
                    env = SimpleNamespace(cfg=load_env_cfg(config['task_id']), step_dt=0.02)
                    runner = SimpleNamespace(config=config, trainer=trainer)
                    self.assertTrue(check_trudi_live(record, env, runner)['actual_checked'])
                    trainer.actor_normalizer = EmpiricalNormalizer(47) if reads_camera else DepthNormalizer()
                    with self.assertRaisesRegex(PreflightError, 'actual normalization'):
                        check_trudi_live(record, env, runner)
                    # A declaration for the opposite actor cannot pass merely
                    # because its suite and environment still match.
                    opposite = 'blind' if reads_camera else 'depth'
                    config['eval_preflight'] = str(ROOT / f'configs/trudi/managed_go2_{opposite}_mixed_{student}_intent.yaml')
                    with self.assertRaisesRegex(PreflightError, 'normalization'):
                        prepare_trudi(config)
