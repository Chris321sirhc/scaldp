"""M8 diagnostic construction with CPU tensors and stubbed checkpoint loaders.

M8_POLICY_OWNER selects the retained script for the pre-extraction baseline.
Source removal and real importer wiring belong to M12.
"""

from __future__ import annotations

import ast
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
OWNER = os.environ.get("M8_POLICY_OWNER", "scaldp.training_eval.diagnostic_policy")
policy = importlib.import_module(OWNER)
SYMBOLS = (
    "CONFIGS",
    "PolicyUnderTest",
    "_parse_spec",
    "build_policy",
    "_family_from_task",
    "_action_term_scale",
)


def identity(value):
    return value


class DiagnosticPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.checkpoint = Path(self.temp.name) / "model.pt"
        self.checkpoint.write_bytes(b"fixture checkpoint")

    def loaders(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        teacher = Mock(side_effect=identity)
        ppo = ModuleType("scaldp.supervision.ppo")
        ppo.load_ppo_teacher = Mock(return_value=teacher)
        trainer = NS(actor=NS(sample=identity), actor_normalizer=identity)
        adapters = ModuleType("scaldp.training_eval.policy_adapters")
        adapters.load_ctrudi_checkpoint = Mock(
            return_value=(
                trainer,
                {"resolved_config": {"task_id": "Unitree-G1-Stairs", "seed": 7}},
            )
        )
        stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "scaldp.supervision.ppo": ppo,
                    "scaldp.training_eval.policy_adapters": adapters,
                },
            )
        )
        config = stack.enter_context(
            patch.object(policy, "load_config", return_value={"seed": 7})
        )
        digest = stack.enter_context(
            patch.object(policy, "sha256", return_value="digest")
        )
        return teacher, ppo, trainer, adapters, config, digest

    def test_parse_and_refusals(self):
        for spec, expected in [
            ("teacher:stairs", ("teacher", "stairs")),
            ("ppo:a:b", ("ppo", "a:b")),
            ("ctrudi:", ("ctrudi", "")),
        ]:
            self.assertEqual(policy._parse_spec(spec), expected)
        for spec, message in [
            ("stairs", "must be 'teacher:<family>'"),
            ("other:x", "unknown policy kind 'other'"),
        ]:
            with self.subTest(spec=spec), self.assertRaisesRegex(SystemExit, message):
                policy._parse_spec(spec)

    def test_family_lookup(self):
        for task, family in [
            ("Unitree-G1-Stairs", "stairs"),
            ("SLOPES", "slopes"),
            ("waves", "waves"),
            ("random_rough", "rough"),
            ("unknown", "rough"),
        ]:
            self.assertEqual(policy._family_from_task(task), family)
        self.assertEqual(policy.CONFIGS["rough"], policy.CONFIGS["random_rough"])
        self.assertEqual(policy.REPO_ROOT, ROOT)

    def test_missing_checkpoint_precedes_loader(self):
        with patch.object(
            policy, "load_config", side_effect=AssertionError("unexpected config")
        ):
            for kind in ("ppo", "ctrudi"):
                with self.assertRaisesRegex(SystemExit, "checkpoint missing:"):
                    policy.build_policy(
                        f"{kind}:{self.checkpoint.parent}/absent", "cpu", None, None
                    )

    def test_ppo_requires_both_identity_fields(self):
        self.loaders()
        for family, task in [(None, None), ("stairs", None), (None, "task")]:
            with self.assertRaisesRegex(SystemExit, "needs both --family and --task"):
                policy.build_policy(f"ppo:{self.checkpoint}", "cpu", family, task)

    def test_ppo_constructor_and_provenance(self):
        teacher, ppo, _, _, config, digest = self.loaders()
        result = policy.build_policy(
            f"ppo:{self.checkpoint}", "cpu", "random_rough", "explicit-task"
        )
        ppo.load_ppo_teacher.assert_called_once_with(self.checkpoint, device="cpu")
        config.assert_called_once_with(ROOT / policy.CONFIGS["rough"])
        digest.assert_called_once_with(self.checkpoint)
        self.assertIs(type(result), policy.PolicyUnderTest)
        self.assertIs(result.forward, teacher)
        self.assertFalse(result.is_diffusion)
        raw = torch.tensor([2.0])
        self.assertIs(result.normalizer(raw), raw)
        self.assertEqual(result.config, {"seed": 7, "task_id": "explicit-task"})
        self.assertEqual(
            result.provenance(),
            {
                "policy_tag": f"ppo-{self.checkpoint.parent.name}-model",
                "policy_kind": "ppo",
                "family": "rough",
                "checkpoint": str(self.checkpoint),
                "checkpoint_sha256": "digest",
            },
        )

    def teacher_record(self):
        record = NS(
            resolve=Mock(return_value=self.checkpoint),
            sha256="digest",
            task_id="manifest-task",
        )
        reader = patch.object(
            policy, "load_teacher_records", return_value={"rough": record}
        )
        return record, reader

    def test_teacher_manifest_task_and_override(self):
        teacher, ppo, _, _, config, _ = self.loaders()
        record, reader = self.teacher_record()
        with reader as load:
            for task in (None, "override-task"):
                result = policy.build_policy("teacher:random_rough", "cpu", None, task)
                self.assertEqual(result.task_id, task or "manifest-task")
                self.assertEqual(result.tag, "teacher-rough")
                self.assertEqual(result.family, "rough")
                self.assertIs(result.forward, teacher)
                self.assertEqual(result.config["task_id"], result.task_id)
            load.assert_called_with(ROOT / policy.DEFAULT_TEACHER_MANIFEST)
        record.resolve.assert_called_with(ROOT)
        config.assert_called_with(ROOT / policy.CONFIGS["rough"])
        self.assertEqual(ppo.load_ppo_teacher.call_count, 2)

    def test_teacher_artifact_and_digest_refusals(self):
        _, ppo, _, _, config, _ = self.loaders()
        record, reader = self.teacher_record()
        with reader:
            record.sha256 = "different"
            with self.assertRaisesRegex(
                SystemExit,
                "teacher hash mismatch for random_rough: digest != different",
            ):
                policy.build_policy("teacher:random_rough", "cpu", None, None)
            self.checkpoint.unlink()
            with self.assertRaisesRegex(SystemExit, "teacher artifact missing:"):
                policy.build_policy("teacher:random_rough", "cpu", None, None)
        config.assert_not_called()
        ppo.load_ppo_teacher.assert_not_called()

    def test_ctrudi_constructor_retains_trainer_and_config(self):
        _, _, trainer, adapters, config, _ = self.loaders()
        result = policy.build_policy(f"ctrudi:{self.checkpoint}", "cpu", None, None)
        adapters.load_ctrudi_checkpoint.assert_called_once_with(
            str(self.checkpoint), "cpu"
        )
        config.assert_not_called()
        self.assertTrue(result.is_diffusion)
        self.assertIs(result.trainer, trainer)
        self.assertIs(result.forward, trainer.actor.sample)
        self.assertIs(result.normalizer, trainer.actor_normalizer)
        self.assertIs(
            result.config,
            adapters.load_ctrudi_checkpoint.return_value[1]["resolved_config"],
        )
        self.assertEqual(result.family, "stairs")
        self.assertEqual(result.provenance()["checkpoint_sha256"], "digest")
        explicit = policy.build_policy(
            f"ctrudi:{self.checkpoint}", "cpu", "random_rough", "Unitree-G1-Stairs"
        )
        self.assertEqual(explicit.family, "rough")

    def test_ctrudi_transfer_refusal(self):
        self.loaders()
        with self.assertRaisesRegex(
            SystemExit, "checkpoint task 'Unitree-G1-Stairs' != requested 'other'"
        ):
            policy.build_policy(f"ctrudi:{self.checkpoint}", "cpu", None, "other")

    def test_wrapper_traversal_and_scalar_expansion(self):
        term = NS(scale=0.5, offset=-1.0, _target_names=["a", "b"])
        manager = NS(get_term=Mock(return_value=term))
        inner = NS(action_manager=manager)
        env = NS(env=NS(env=None, unwrapped=inner))
        scale, offset, names = policy._action_term_scale(env, 2, "cpu")
        torch.testing.assert_close(scale, torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(offset, torch.tensor([-1.0, -1.0]))
        self.assertEqual(names, ["a", "b"])
        manager.get_term.assert_called_once_with("joint_pos")

    def test_tensor_scale_uses_first_batch_and_detaches(self):
        term = NS(
            scale=torch.tensor(
                [[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True
            ),
            offset=torch.tensor([[5.0, 6.0]]),
        )
        scale, offset, names = policy._action_term_scale(
            NS(action_manager=NS(get_term=lambda _: term)), 2, "cpu"
        )
        torch.testing.assert_close(scale, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(offset, torch.tensor([5.0, 6.0]))
        self.assertFalse(scale.requires_grad)
        self.assertEqual(str(scale.device), "cpu")
        self.assertEqual(names, [])

    def test_missing_manager_and_cycles_refuse(self):
        cyclic = NS()
        cyclic.env = cyclic
        for env in (None, NS(), cyclic):
            with self.assertRaisesRegex(
                RuntimeError, "no action manager behind the env wrapper chain"
            ):
                policy._action_term_scale(env, 2, "cpu")

    def test_pickle_legacy_lookup_and_payload_bytes(self):
        old = importlib.import_module("scripts.tools.action_distribution")
        values = dict(
            tag="fixture",
            kind="ppo",
            family="rough",
            task_id="task",
            checkpoint=Path("model.pt"),
            checkpoint_sha256="digest",
            forward=None,
            normalizer=None,
            config={"seed": 7},
        )
        baseline = pickle.dumps(old.PolicyUnderTest(**values), protocol=4)
        self.assertIn(b"scripts.tools.action_distribution", baseline)
        self.assertEqual(
            policy.PolicyUnderTest.__module__, "scripts.tools.action_distribution"
        )
        # Model the exact re-export M12 will install, without editing its source.
        with patch.object(old, "PolicyUnderTest", policy.PolicyUnderTest):
            result = policy.PolicyUnderTest(**values)
            self.assertEqual(pickle.dumps(result, protocol=4), baseline)
            self.assertIs(type(pickle.loads(baseline)), policy.PolicyUnderTest)
            self.assertEqual(
                json.dumps(result.provenance(), sort_keys=True),
                json.dumps(pickle.loads(baseline).provenance(), sort_keys=True),
            )


@unittest.skipIf(
    OWNER == "scripts.tools.action_distribution", "new owner is not created in baseline"
)
class ExtractionTests(unittest.TestCase):
    def test_exact_source_and_ast_without_import_normalization(self):
        old = (ROOT / "scripts/tools/action_distribution.py").read_text()
        new = (ROOT / "src/scaldp/training_eval/diagnostic_policy.py").read_text()

        def definitions(source):
            return {
                getattr(n, "name", None) or n.targets[0].id: n
                for n in ast.parse(source).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                or isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name)
            }

        before, after = definitions(old), definitions(new)
        # Once M12 removes old definitions, its exact re-export replaces this comparison.
        for name in SYMBOLS:
            if name in before:
                self.assertEqual(
                    ast.dump(before[name], include_attributes=False),
                    ast.dump(after[name], include_attributes=False),
                )
                self.assertEqual(
                    ast.get_source_segment(old, before[name]),
                    ast.get_source_segment(new, after[name]),
                )
        self.assertTrue(set(SYMBOLS) <= set(policy.__all__))

    def test_split_reexports_and_actual_function_globals(self):
        old = importlib.import_module("scripts.tools.action_distribution")
        original_all = list(old.__all__)
        exports = {name: getattr(policy, name) for name in SYMBOLS}
        # This models M12's split-module wiring; the retained script is still untouched.
        with patch.multiple(old, **exports):
            for name in SYMBOLS:
                self.assertIs(getattr(old, name), getattr(policy, name))
            self.assertEqual(old.__all__, original_all)
            self.assertIs(old.build_policy.__globals__, vars(policy))
            self.assertIs(old._action_term_scale.__globals__, vars(policy))
            with patch.object(old, "load_config", return_value={"legacy_patch": True}):
                self.assertIsNot(
                    old.load_config, old.build_policy.__globals__["load_config"]
                )

    def test_fresh_import_preserves_path_and_gl_setting(self):
        code = """import os, sys
before = list(sys.path)
gl = os.environ.get("MUJOCO_GL")
import scaldp.training_eval.diagnostic_policy
assert sys.path == before
assert os.environ.get("MUJOCO_GL") == gl
assert "scripts.tools.action_distribution" not in sys.modules
assert "scaldp.training_eval.policy_adapters" not in sys.modules
assert "scaldp.supervision.ppo" not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env=dict(
                os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT)))
            ),
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
