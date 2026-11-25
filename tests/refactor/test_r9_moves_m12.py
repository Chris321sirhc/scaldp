"""M12 split exports and retained hooks, using explicit foreign runtime doubles."""

from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np


class M12CompatibilityTests(unittest.TestCase):
    def test_split_exports_and_builder_aliases_in_both_import_orders(self):
        code = """
import importlib, sys
first, second = sys.argv[1:]
a, b = importlib.import_module(first), importlib.import_module(second)
if first.startswith('scripts.') or second.startswith('scripts.'):
    for name in ('PolicyUnderTest', '_parse_spec', 'build_policy',
                 '_family_from_task', '_action_term_scale', 'CONFIGS'):
        assert getattr(a, name) is getattr(b, name), name
    assert a.PolicyUnderTest.__module__ == 'scripts.tools.action_distribution'
else:
    assert a is b
    original = a.build_routed_mixed_env
    marker = object()
    a.build_routed_mixed_env = marker
    assert b.build_routed_mixed_env is marker
    assert original.__globals__['build_routed_mixed_env'] is marker
"""
        pairs = [
            (
                "scripts.tools.action_distribution",
                "scaldp.training_eval.diagnostic_policy",
            ),
            ("scaldp.runs.environments", "scaldp.envs.builders"),
        ]
        for pair in pairs:
            for order in (pair, pair[::-1]):
                with self.subTest(order=order):
                    result = subprocess.run(
                        [sys.executable, "-B", "-c", code, *order],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_preflight_wrapper_persists_and_stamps_rebuilt_trainers_once(self):
        from scaldp.eval.preflight import stamp_runner

        calls = []

        def trainer():
            return NS(checkpoint_payload=lambda metadata=None: dict(metadata or {}))

        runner = NS(trainer=trainer())

        def save(tag):
            calls.append(tag)
            return runner.trainer.checkpoint_payload({"tag": tag})

        runner.save = save
        record = {"admission": ["fixture"]}
        stamp_runner(runner, record)
        wrapper = runner.save
        self.assertIsNot(wrapper, save)
        self.assertEqual(runner.save("first")["eval_preflight"], record)
        payload = runner.trainer.checkpoint_payload
        self.assertTrue(runner.trainer._eval_preflight_stamped)
        first = runner.save("second")
        self.assertIs(runner.trainer.checkpoint_payload, payload)
        first["eval_preflight"]["admission"].append("changed copy")
        self.assertEqual(record, {"admission": ["fixture"]})
        runner.trainer = trainer()
        self.assertEqual(runner.save("rebuilt")["eval_preflight"], record)
        self.assertTrue(runner.trainer._eval_preflight_stamped)
        self.assertIs(runner.save, wrapper)
        self.assertEqual(calls, ["first", "second", "rebuilt"])

    def test_gait_uses_library_policy_and_restores_factory_on_success_and_failure(self):
        from scaldp.eval.diagnostics import gait

        diagnostic_policy = importlib.import_module(
            "scaldp.training_eval.diagnostic_policy"
        )
        import scaldp.envs
        import scaldp.runs

        class EvaluationFailed(RuntimeError):
            pass

        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                closed = []
                native = ModuleType("scaldp.envs.mjlab")

                def original(*args, **kwargs):
                    return NS(close=lambda: closed.append(True))

                native.build_mjlab_env = original
                policy = NS(
                    config={
                        "evaluation": {"terrain_seed": 1, "command_seed": 2},
                        "seed": 3,
                    },
                    trainer=object(),
                    is_diffusion=True,
                    task_id="fixture",
                    provenance=lambda: {},
                )

                class Tap:
                    def __init__(self, env, names):
                        env.tapped = names
                        self.frames = [{"action": np.array([0.25])}]
                        self.geom_labels = ["foot"]

                class Runner:
                    def __init__(self, *args):
                        pass

                    def evaluate(self, episodes):
                        built = native.build_mjlab_env("eval")
                        if built.tapped != ["joint"]:
                            raise AssertionError("factory tap was bypassed")
                        if fail:
                            raise EvaluationFailed()
                        return {"return": 1.0}

                runners = ModuleType("scaldp.runs.runner")
                runners.CTrudiMjlabRunner = Runner
                teacher = ModuleType("eval_ppo_reference")
                teacher._TeacherTrainer = object
                entries = {
                    "scaldp.envs.mjlab": native,
                    "scaldp.runs.runner": runners,
                    "eval_ppo_reference": teacher,
                }
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(sys.modules, entries))
                    stack.enter_context(
                        patch.object(scaldp.envs, "mjlab", native, create=True)
                    )
                    stack.enter_context(
                        patch.object(scaldp.runs, "runner", runners, create=True)
                    )
                    build = stack.enter_context(
                        patch.object(
                            diagnostic_policy, "build_policy", return_value=policy
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            diagnostic_policy,
                            "_action_term_scale",
                            return_value=(np.ones(1), np.zeros(1), ["joint"]),
                        )
                    )
                    stack.enter_context(patch.object(gait, "_StateTap", Tap))
                    stack.enter_context(
                        patch.object(gait, "_git_head", return_value="fixture")
                    )
                    stack.enter_context(patch.object(sys, "path", list(sys.path)))
                    args = NS(
                        policy="fixture",
                        device="cpu",
                        family="stairs",
                        task="fixture",
                        out=directory,
                        tag="test",
                        rows=[0],
                        episodes=1,
                    )
                    if fail:
                        with self.assertRaises(EvaluationFailed):
                            gait.record(args)
                    else:
                        gait.record(args)
                        with np.load(Path(directory) / "test-row0.npz") as arrays:
                            np.testing.assert_array_equal(arrays["action"], [[0.25]])
                        metadata = json.loads(
                            (Path(directory) / "test-meta.json").read_text()
                        )
                        self.assertEqual(metadata["evaluation"], {"return": 1.0})
                    build.assert_called_once_with("fixture", "cpu", "stairs", "fixture")
                    self.assertIs(native.build_mjlab_env, original)
                    self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
