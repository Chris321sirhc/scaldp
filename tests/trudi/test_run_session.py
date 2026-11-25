"""Run lifecycle error boundaries and cleanup ordering, independent of simulation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scaldp.runs.lifecycle import RunSession


class RunSessionTests(unittest.TestCase):
    def test_reporting_counts_and_warns_once_without_changing_payload(self):
        with tempfile.TemporaryDirectory() as td:
            logger = Mock(run_id="fixed", enabled=True)
            logger.log.side_effect = RuntimeError("offline")
            with (
                patch("builtins.print") as warning,
                RunSession(logger, Path(td)) as session,
            ):
                for _ in range(3):
                    session.log({"loss": 2}, step=4)
                session.emit_update(lambda: {}["missing"], step=4)
                session.log_video(Path("bad.mp4"), step=4)
                self.assertEqual(session.failures, {"log": 3, "missing_key": 1})
                self.assertEqual(warning.call_count, 2)
            rows = [
                json.loads(line)
                for line in (Path(td) / "logging_failures.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual([r["count"] for r in rows], [1, 2, 3, 1])
            logger.log.assert_called_with({"loss": 2}, step=4)

    def test_media_flush_and_finish_failures_do_not_mask_training_error(self):
        order = []
        logger = Mock(run_id=None, enabled=False)
        logger.finish.side_effect = RuntimeError("finish outage")
        session = RunSession(logger)

        def flush():
            order.append("flush")
            raise ValueError("bad video")

        session.close(cleanup=lambda: order.append("env"), flush_media=flush)
        session.close()
        self.assertEqual(order, ["env", "flush"])
        self.assertEqual(session.failures, {"media_flush": 1, "finish": 1})
        logger.finish.assert_called_once()
        with self.assertRaisesRegex(ValueError, "learning"):
            with RunSession(Mock()):
                raise ValueError("learning")

    def test_environment_close_error_propagates_after_media_and_finish(self):
        order = []
        error = OSError("environment close failed")

        def cleanup():
            order.append("env")
            raise error

        session = RunSession(Mock(finish=lambda: order.append("finish")))
        with self.assertRaises(OSError) as raised:
            session.close(cleanup=cleanup, flush_media=lambda: order.append("media"))
        self.assertIs(raised.exception, error)
        self.assertEqual(order, ["env", "media", "finish"])
        self.assertEqual(session.failures, {})

    def test_training_exception_wins_over_environment_close_error(self):
        training_error = ValueError("learning failed")
        cleanup_error = OSError("environment close failed")
        logger = Mock()
        session = RunSession(logger)
        with self.assertRaises(ValueError) as raised:
            try:
                raise training_error
            finally:
                session.close(cleanup=Mock(side_effect=cleanup_error))
        self.assertIs(raised.exception, training_error)
        self.assertIs(raised.exception.__cause__, cleanup_error)
        logger.finish.assert_called_once()
        self.assertEqual(session.failures, {})

    def test_checkpoint_and_init_errors_still_stop(self):
        with patch(
            "scaldp.runs.telemetry.RunLogger",
            side_effect=RuntimeError("resume id mismatch"),
        ):
            with self.assertRaisesRegex(RuntimeError, "resume id mismatch"):
                RunSession.open(True, resume_id="original")
        with patch(
            "scaldp.checkpoints.io.save_numbered_checkpoint",
            side_effect=OSError("disk full"),
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                RunSession.write_checkpoint(Path("model_4.pt"), {})

    def test_actual_resume_id_mismatch_is_not_a_logging_failure(self):
        wandb = Mock()
        wandb.init.return_value.id = "wrong"
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict("sys.modules", {"wandb": wandb}),
            patch.dict("os.environ", {"WANDB_MODE": "offline"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "resume id"):
                RunSession.open(
                    True,
                    project="test",
                    run_name="same",
                    config={"task_id": "Unitree-G1-Stairs"},
                    log_root=Path(td),
                    resume_id="original",
                )

    def test_signal_handler_is_restored_on_close(self):
        logger = Mock()
        with patch(
            "scaldp.runs.lifecycle.signal.signal", return_value="previous"
        ) as install:
            with RunSession(logger) as session:
                stop = Mock()
                session.bind_stop(stop)
                install.call_args.args[1](15, None)
                stop.assert_called_once_with(15)
            self.assertEqual(install.call_args.args[1], "previous")


if __name__ == "__main__":
    unittest.main()
