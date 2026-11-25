"""Run retained hook bodies against a declared host-light foreign runtime.

These fixtures execute the source AST unchanged, with only the enclosing legacy
CLI/import bootstrap omitted. They prove interception, argument flow, cleanup and
ordering, not simulator/LeRobot acceptance. The separate LeRobot probe declares
its missing runtime instead of certifying a stub as the real dependency.
"""
from contextlib import ExitStack, contextmanager
import ast
import importlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def execute_nodes(path, names, namespace):
    tree = ast.parse((ROOT / path).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(ROOT / path), 'exec'), namespace)
    return namespace


@contextmanager
def foreign_modules(entries):
    """Install explicit foreign doubles, restoring both sys.modules and parent bindings."""
    with ExitStack() as stack:
        for name, module in entries.items():
            parent, _, leaf = name.rpartition('.')
            if parent:
                owner = importlib.import_module(parent)
                stack.enter_context(patch.object(owner, leaf, module, create=True))
        stack.enter_context(patch.dict(sys.modules, entries))
        yield


class EvaluationFailed(RuntimeError):
    pass


class AfterEvaluation(RuntimeError):
    pass


class RetainedHooks(unittest.TestCase):
    def test_dp_overrides_preserve_scheduler_and_reset_order(self):
        # E006/E007/E012: actual legacy function bodies, declared LeRobot double.
        events = []
        config = NS(num_inference_steps=100, n_action_steps=8, horizon=16, n_obs_steps=2)
        scheduler = NS(set_timesteps=lambda n: events.append(('timesteps', n)))
        policy = NS(config=config, diffusion=NS(num_inference_steps=100, noise_scheduler=scheduler))
        policy.to = lambda device: events.append(('to', device)) or policy
        policy.eval = lambda: events.append(('eval',)) or policy
        policy.reset = lambda: events.append(('reset', config.n_action_steps, policy.diffusion.num_inference_steps))
        policy.parameters = lambda: []
        def infer(p):
            events.append(('contract', p.config.num_inference_steps, p.config.n_action_steps))
            return dict(n_action_steps=p.config.n_action_steps)
        namespace = dict(torch=NS(cuda=NS(is_available=lambda: False)),
                         DiffusionPolicy=NS(from_pretrained=lambda path: policy),
                         make_pre_post_processors=lambda *a, **kw: ('pre', 'post'), _infer_contract=infer)
        execute_nodes('scripts/dp_policy_server.py', ['_load_policy'], namespace)
        args = NS(device='cpu', quantize_depth=False, log_every=0, max_batch=1, checkpoint='fixture',
                  num_inference_steps=7, expected_contract=None, n_action_steps_override=3)
        namespace['_load_policy'](args)
        self.assertEqual(events, [('to', 'cpu'), ('eval',), ('timesteps', 7), ('contract', 7, 8), ('reset', 3, 7)])
        self.assertIs(namespace['_POLICY'], policy)
        self.assertEqual(namespace['_CONTRACT'], dict(n_action_steps=3, n_action_steps_checkpoint=8, max_batch=1))
        args.n_action_steps_override = 16
        with self.assertRaisesRegex(ValueError, 'must be in'):
            namespace['_load_policy'](args)
        self.assertEqual(config.n_action_steps, 3)
        execute_nodes('scripts/eval_dp_openloop.py', ['_set_inference_steps'], namespace)
        namespace['_set_inference_steps'](policy, 5)
        self.assertEqual((config.num_inference_steps, policy.diffusion.num_inference_steps), (5, 5))
        self.assertEqual(events[-1], ('timesteps', 5))

    @unittest.skipUnless(importlib.util.find_spec('lerobot'), 'LeRobot runtime is unavailable on host; stub ordering is tested separately')
    def test_real_lerobot_runtime_is_available(self):
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        self.assertTrue(callable(DiffusionPolicy.from_pretrained))

    def test_legacy_factory_selection_and_restoration(self):
        # E013: curriculum injection changes the builder looked up by evaluate.
        import scaldp.envs
        native = ModuleType('scaldp.envs.mjlab')
        calls = []
        original = lambda *a, **kw: calls.append((a, kw)) or NS(close=lambda: None)
        native.build_mjlab_env = original
        tree = ast.parse((ROOT / 'scripts/eval_ppo_reference.py').read_text())
        block = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and any(isinstance(x, ast.FunctionDef) and x.name == '_forced_curriculum' for x in ast.walk(n)) and isinstance(n.test, ast.Attribute))
        with foreign_modules({'scaldp.envs.mjlab': native}):
            namespace = dict(args=NS(curriculum=True), variant='fixture')
            exec(compile(ast.Module(body=[block], type_ignores=[]), 'eval_ppo_reference.py', 'exec'), namespace)
            native.build_mjlab_env('task', curriculum=False, difficulty=(0, 1))
            self.assertEqual(calls[-1], (('task',), dict(curriculum=True, difficulty=(0, 1))))
            # Historical CLI owns this process-lifetime override; no restoration is promised.
            self.assertIsNot(native.build_mjlab_env, original)
        for rows in ('full', 'row0', 'train'):
            for fail in (False, True):
                with self.subTest(hook='E015/E016', rows=rows, fail=fail):
                    self.action_rows(rows, fail)
        for fail in (False, True):
            with self.subTest(hook='E075/E076', fail=fail):
                self.gait_tap(fail)

    def action_rows(self, rows, fail):
        calls, closed = [], []
        native = ModuleType('scaldp.envs.mjlab')
        original = lambda *a, **kw: calls.append(kw) or NS(close=lambda: closed.append(True))
        native.build_mjlab_env = original
        runner_module = ModuleType('scaldp.runs.runner')
        class Result:
            def __getitem__(self, key): raise AfterEvaluation()
        class Runner:
            def __init__(self, *args): pass
            def evaluate(self, episodes):
                native.build_mjlab_env('eval', curriculum=False, difficulty=(.4, .8))
                if fail: raise EvaluationFailed()
                return Result()
        runner_module.CTrudiMjlabRunner = Runner
        policy = NS(config={'evaluation': {}, 'seed': 5}, tag='fixture', task_id='fixture', forward=None, normalizer=None, is_diffusion=False)
        namespace = dict(Path=Path, REPO_ROOT=ROOT, ROW0_BAND=(0., .1), build_policy=lambda *a: policy,
                         Recorder=lambda **kw: NS(), _ProbeActor=lambda *a: NS(), _ProbeTrainer=lambda *a: NS(),
                         _action_term_scale=lambda *a: (None, None, []))
        execute_nodes('scripts/tools/action_distribution.py', ['_patch_rows', 'run_probe'], namespace)
        with tempfile.TemporaryDirectory() as directory, foreign_modules({'scaldp.envs.mjlab': native, 'scaldp.runs.runner': runner_module}):
            args = NS(policy='fixture', device='cpu', family='stairs', task='fixture', sampler='sde', clip=None,
                      rows=rows, output=directory, obs_cap=1, episodes=1)
            with self.assertRaises(EvaluationFailed if fail else AfterEvaluation):
                namespace['run_probe'](args)
            self.assertIs(native.build_mjlab_env, original)
            self.assertEqual(closed, [True])
            expected = {'full': dict(curriculum=False, difficulty=(.4, .8)), 'row0': dict(curriculum=False, difficulty=(0., .1)), 'train': dict(curriculum=True)}
            self.assertEqual(calls[-1], expected[rows])

    def gait_tap(self, fail):
        from scaldp.eval.diagnostics import gait
        native = ModuleType('scaldp.envs.mjlab')
        closed, wrapped = [], []
        original = lambda *a, **kw: NS(close=lambda: closed.append(True))
        native.build_mjlab_env = original
        runner_module = ModuleType('scaldp.runs.runner')
        tools = NS()  # the library helpers gait imports, replacing the retired script module
        tools.build_policy = lambda *a: NS(config={'evaluation': {'terrain_seed': 1, 'command_seed': 2}, 'seed': 3},
                                             trainer=object(), is_diffusion=True, task_id='fixture', provenance=lambda: {})
        tools._action_term_scale = lambda *a: (np.ones(1), np.zeros(1), ['joint'])
        class Tap:
            def __init__(self, env, names):
                wrapped.append((env, names))
                env.tapped = True
                self.frames = [{'action': np.array([.25])}]
                self.geom_labels = ['foot']
        class Runner:
            def __init__(self, *a): pass
            def evaluate(self, episodes):
                built = native.build_mjlab_env('eval')
                self.assert_tap = getattr(built, 'tapped', False)
                if not self.assert_tap: raise AssertionError('evaluation did not receive tapped env')
                if fail: raise EvaluationFailed()
                return {'return': 1.0}
        runner_module.CTrudiMjlabRunner = Runner
        teacher = ModuleType('eval_ppo_reference'); teacher._TeacherTrainer = object
        entries = {'scaldp.envs.mjlab': native, 'scaldp.runs.runner': runner_module, 'eval_ppo_reference': teacher}
        from scaldp.training_eval import diagnostic_policy
        with tempfile.TemporaryDirectory() as directory, foreign_modules(entries), ExitStack() as stack:
            stack.enter_context(patch.object(diagnostic_policy, 'build_policy', tools.build_policy))
            stack.enter_context(patch.object(diagnostic_policy, '_action_term_scale', tools._action_term_scale))
            stack.enter_context(patch.object(gait, '_StateTap', Tap))
            stack.enter_context(patch.object(gait, '_git_head', return_value='fixture'))
            stack.enter_context(patch.object(sys, 'path', list(sys.path)))
            args = NS(policy='fixture', device='cpu', family='stairs', task='fixture', out=directory, tag='test', rows=[0], episodes=1)
            if fail:
                with self.assertRaises(EvaluationFailed): gait.record(args)
            else:
                gait.record(args)
                arrays = np.load(Path(directory) / 'test-row0.npz')
                np.testing.assert_array_equal(arrays['action'], [[.25]])
                self.assertEqual(json.loads((Path(directory) / 'test-meta.json').read_text())['evaluation'], {'return': 1.0})
            self.assertIs(native.build_mjlab_env, original)
            self.assertEqual(closed, [True])
            self.assertEqual(wrapped[0][1], ['joint'])

    def test_state_tap_captures_the_action_after_the_foreign_step(self):
        """Declared torch/scene double exercises the actual tap, beyond dispatch."""
        import torch
        from scaldp.eval.diagnostics import gait
        events = []
        class Scene(dict):
            pass
        scene = Scene()
        scene['robot'] = NS(
            joint_names=['joint'], body_names=list(gait.FOOT_BODIES),
            geom_names=[f'{side}_foot{i}_collision' for side in ('left', 'right') for i in range(1, 8)],
            data=NS(joint_pos=torch.ones(1, 1), joint_vel=torch.zeros(1, 1),
                    root_link_pos_w=torch.zeros(1, 3), root_link_quat_w=torch.zeros(1, 4),
                    root_link_lin_vel_b=torch.zeros(1, 3), root_link_ang_vel_b=torch.zeros(1, 3),
                    body_link_pos_w=torch.zeros(1, 2, 3), body_link_quat_w=torch.zeros(1, 2, 4),
                    geom_pos_w=torch.zeros(1, 14, 3)))
        scene.sensors = {'feet_ground_contact': NS(data=NS(found=torch.ones(1, 2, 1), force=torch.zeros(1, 2, 3)))}
        result = (None, None, None, torch.tensor([False]), torch.tensor([True]))
        def original_step(action):
            events.append(action)
            scene['robot'].data.joint_pos.fill_(2)
            return result
        env = NS(scene=scene, command_manager=NS(get_term=lambda name: NS(command=torch.zeros(1, 3))), step=original_step)
        tap = gait._StateTap(env, ['joint'])
        action = torch.tensor([[.25]])
        self.assertIs(env.step(action), result)
        self.assertIs(events[0], action)
        np.testing.assert_array_equal(tap.frames[0]['joint_pos'], [[2.]])
        np.testing.assert_array_equal(tap.frames[0]['action'], [[.25]])
        np.testing.assert_array_equal(tap.frames[0]['done'], [True])
