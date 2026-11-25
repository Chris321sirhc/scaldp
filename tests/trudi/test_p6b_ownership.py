"""P6b keeps runner delegates and adapter report composition explicit."""

from __future__ import annotations
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]


class EvaluationOwnershipTests(unittest.TestCase):
    def test_depth_report_extras_do_not_replace_identity_construction(self):
        from scaldp.training_eval.training import base_attach_condition_identity

        config = {
            "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
            "evaluation": {"command_seed": 1, "terrain_seed": 2},
        }
        kwargs = dict(
            condition=None,
            evaluation_config="training",
            sampler="ode",
            episodes=0,
            max_episode_steps=1000,
            metadata=None,
            env_facts={},
            env_reasons={},
        )
        base, depth = {}, {}
        base_attach_condition_identity(SimpleNamespace(config=config), base, **kwargs)
        base_attach_condition_identity(
            SimpleNamespace(
                config=config,
                condition_report_extras={
                    "teacher_action_distance_unavailable_reason": "evaluation-only depth policy; teacher not constructed"
                },
            ),
            depth,
            **kwargs,
        )
        self.assertEqual(
            depth.pop("teacher_action_distance_unavailable_reason"),
            "evaluation-only depth policy; teacher not constructed",
        )
        self.assertEqual(base, depth)

    def test_evidence_helpers_do_not_import_runtime_runners(self):
        for name in (
            "training_eval/training",
            "training_eval/monitor",
            "media/schedule",
        ):
            tree = ast.parse((ROOT / "src/scaldp" / f"{name}.py").read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(
                        node.module,
                        (
                            "scaldp.runs.runner",
                            "scaldp.runs.action_matching_runner",
                            "scaldp.runs.multihead_runner",
                            "trudi.runs.runner",
                            "trudi.runs.action_matching_runner",
                            "trudi.runs.multihead_runner",
                        ),
                    )

    def test_named_runner_methods_delegate_to_the_concern_owners(self):
        from scaldp.runs.runner import CTrudiMjlabRunner
        from scaldp.runs.action_matching_runner import ActionMatchingMjlabRunner
        from scaldp.runs.multihead_runner import StudentMjlabRunner
        from unittest.mock import patch

        subject = SimpleNamespace()
        for cls, method, target, args in (
            (
                CTrudiMjlabRunner,
                "evaluate",
                "scaldp.training_eval.training.base_evaluate",
                (2,),
            ),
            (
                ActionMatchingMjlabRunner,
                "evaluate",
                "scaldp.training_eval.training.action_matching_evaluate",
                (2,),
            ),
            (
                StudentMjlabRunner,
                "evaluate",
                "scaldp.training_eval.training.multihead_evaluate",
                (2,),
            ),
            (
                CTrudiMjlabRunner,
                "monitor_current",
                "scaldp.training_eval.monitor.base_monitor_current",
                (),
            ),
            (
                CTrudiMjlabRunner,
                "record_clip",
                "scaldp.media.schedule.base_record_clip",
                (),
            ),
        ):
            with (
                self.subTest(cls=cls.__name__, method=method),
                patch(target, return_value="receipt") as helper,
            ):
                self.assertEqual(getattr(cls, method)(subject, *args), "receipt")
                self.assertIs(helper.call_args.args[0], subject)
