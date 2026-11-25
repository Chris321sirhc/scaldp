"""Exercise producer cleanup blocks without constructing simulation environments."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scaldp.runs.lifecycle import RunSession
from scaldp.runs.runner import CTrudiMjlabRunner
from scaldp.runs.action_matching_runner import ActionMatchingMjlabRunner


class RunCleanupTests(unittest.TestCase):
    def test_audit_close_errors_propagate_from_both_runners(self):
        for cls in (CTrudiMjlabRunner, ActionMatchingMjlabRunner):
            with self.subTest(runner=cls.__name__):
                runner = cls.__new__(cls)
                error = OSError("audit close failed")
                runner.curriculum_audit = Mock(close=Mock(side_effect=error))
                runner._detach_curriculum_audit = Mock()
                with self.assertRaises(OSError) as raised:
                    runner.close()
                self.assertIs(raised.exception, error)

    def test_producer_cleanup_order_and_exception_priority(self):
        # Execute the actual CLI finally blocks; startup is unrelated to this boundary.
        for name in ("mjlab", "action_matching"):
            path = (
                Path(__file__).resolve().parents[2]
                / "src"
                / "scaldp"
                / "runs"
                / ("launch_base.py" if name == "mjlab" else "launch_action_matching.py")
            )
            main = next(
                n
                for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "main"
            )
            block = next(
                n
                for n in main.body
                if isinstance(n, ast.Try)
                and any(isinstance(x, ast.Try) for x in n.finalbody)
            )
            code = compile(
                ast.Module(body=block.finalbody, type_ignores=[]), str(path), "exec"
            )
            for fault in ("env", "audit"):
                for training_failed in (False, True):
                    with self.subTest(
                        script=name, fault=fault, training_failed=training_failed
                    ):
                        order = []
                        cleanup_error = OSError(f"{fault} close failed")
                        training_error = (
                            ValueError("learning failed") if training_failed else None
                        )

                        def close_env():
                            order.append("env")
                            if fault == "env":
                                raise cleanup_error

                        def close_audit():
                            order.append("audit")
                            if fault == "audit":
                                raise cleanup_error

                        logger = RunSession(Mock(finish=lambda: order.append("finish")))
                        logger.training_media_flush = Mock(
                            return_value=lambda: order.append("media")
                        )
                        scope = dict(
                            runner=SimpleNamespace(
                                close=close_audit,
                                trainer=SimpleNamespace(
                                    global_transitions=4, iteration=1
                                ),
                            ),
                            env=SimpleNamespace(close=close_env, num_envs=1),
                            logger=logger,
                            training_error=training_error,
                            stop_requested=False,
                            final=None,
                            run_dir=Path("unused"),
                            args=SimpleNamespace(training_video=True),
                            identity={"identity": {}},
                            finish_leg=Mock(),
                            record_leg_history=Mock(),
                            slurm_log_path=Mock(),
                            list_legs=Mock(),
                        )
                        with self.assertRaises(
                            type(training_error or cleanup_error)
                        ) as raised:
                            exec(code, scope)
                        self.assertIs(raised.exception, training_error or cleanup_error)
                        if training_failed:
                            self.assertIs(raised.exception.__cause__, cleanup_error)
                        self.assertEqual(order, ["audit", "env", "media", "finish"])
                        self.assertEqual(logger.failures, {})

    def test_student_environment_close_preserves_training_error_after_finish(self):
        path = (
            Path(__file__).resolve().parents[2] / "src/scaldp/runs/launch_multihead.py"
        )
        main = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "main"
        )
        block = next(
            n
            for n in main.body
            if isinstance(n, ast.Try) and any(isinstance(x, ast.With) for x in n.body)
        )
        code = compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec")
        for training_failed in (False, True):
            with self.subTest(training_failed=training_failed):
                order = []
                training_error = (
                    ValueError("learning failed") if training_failed else None
                )
                cleanup_error = OSError("environment close failed")

                def close_env():
                    order.append("env")
                    raise cleanup_error

                session = RunSession(Mock(finish=lambda: order.append("finish")))
                runner = Mock()
                runner.train.side_effect = training_error
                scope = dict(
                    RunSession=SimpleNamespace(open=Mock(return_value=session)),
                    args=SimpleNamespace(
                        wandb=False,
                        wandb_project="test",
                        run_name="fixed",
                        video_seconds=1,
                        resume=None,
                        max_iterations=1,
                    ),
                    config={},
                    REPO_ROOT=Path("unused"),
                    run_dir=Path("unused"),
                    teachers=None,
                    env=SimpleNamespace(close=close_env),
                    training_error=None,
                    StudentMjlabRunner=Mock(return_value=runner),
                    print=Mock(),
                )
                with self.assertRaises(type(training_error or cleanup_error)) as raised:
                    exec(code, scope)
                self.assertIs(raised.exception, training_error or cleanup_error)
                if training_failed:
                    self.assertIs(raised.exception.__cause__, cleanup_error)
                self.assertEqual(order, ["finish", "env"])


if __name__ == "__main__":
    unittest.main()
