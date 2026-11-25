"""P5 completion, variants, resume deduplication and actual offline history."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.envs.training_video import align_recorder, make_training_recorder
from scaldp.media.training import bind_training_video


class Encoder:
    """Synchronous encoder boundary, with no renderer or simulator."""

    def __init__(self, env, **kwargs):
        self.env = env
        self.__dict__.update(kwargs)
        self.step_count = 0
        self.is_recording = False

    def _start_recording(self):
        self.is_recording = True
        self.current_video_path = (
            self.video_folder / f"rl-video-step-{self.step_count}.mp4"
        )

    def _finish_recording(self):
        self.video_folder.mkdir(parents=True, exist_ok=True)
        self.current_video_path.write_bytes(b"encoded")
        self.is_recording = False
        self.current_video_path = None


class CompletionTests(unittest.TestCase):
    def test_threshold_completion_capture_axes_and_resume_deduplication(self):
        from tests.logging.harness import logger

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = make_training_recorder(
                Encoder,
                object(),
                video_folder=root / "videos/train",
                interval=50,
                length=2,
                num_envs=4,
            )
            self.assertFalse(recorder.step_trigger(0))
            self.assertFalse(recorder.step_trigger(12))
            self.assertTrue(
                recorder.step_trigger(13)
            )  # first representable coordinate >= 50
            self.assertFalse(recorder.step_trigger(14))
            self.assertTrue(recorder.step_trigger(25))
            adapter = SimpleNamespace(env=recorder, num_envs=4)
            trainer = SimpleNamespace(iteration=7, global_transitions=48)
            log = logger()
            log.set_axes(iteration=8, transitions=80)
            bind_training_video(adapter, log, trainer, root)
            recorder.step_count = 13
            recorder._start_recording()
            trainer.iteration = (
                8  # encode completion occurs after a newer learner clock
            )
            recorder._finish_recording()
            self.assertEqual(len(log.run.rows), 1)
            row, step = log.run.rows[0]
            self.assertIsNone(step)
            self.assertEqual((row["iteration"], row["transitions"]), (7, 52))
            bind_training_video(adapter, log, trainer, root)
            self.assertEqual(len(log.run.rows), 1)
            align_recorder(recorder, 100, num_envs=4)
            self.assertFalse(recorder.step_trigger(25))
            self.assertTrue(recorder.step_trigger(38))
            log.log({"loss": 2}, step=80)
            self.assertEqual(log.run.rows[-1][0]["transitions"], 80)

    def test_unmarked_video_is_not_published_as_a_finished_capture(self):
        from tests.logging.harness import logger
        from scaldp.media.training import publish_training_videos

        with tempfile.TemporaryDirectory() as directory:
            video_dir = Path(directory)
            (video_dir / "rl-video-step-4.mp4").write_bytes(b"partial or legacy")
            log = logger()
            self.assertEqual(
                publish_training_videos(
                    video_dir, log, num_envs=4, final_transition_step=32
                ),
                [],
            )
            self.assertEqual(log.run.rows, [])

    def test_publication_failure_can_retry_without_reencoding(self):
        from tests.logging.harness import logger

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = make_training_recorder(
                Encoder,
                object(),
                video_folder=root / "videos/train",
                interval=16,
                length=2,
                num_envs=4,
            )
            adapter = SimpleNamespace(env=recorder, num_envs=4)
            trainer = SimpleNamespace(iteration=1, global_transitions=16)
            log = logger()
            bind_training_video(adapter, log, trainer, root)
            recorder.step_count = 4
            recorder._start_recording()
            with (
                patch.object(log, "log_video", side_effect=RuntimeError("sink failed")),
                patch("builtins.print"),
            ):
                recorder._finish_recording()
            self.assertFalse((root / "videos/train/.published-clips.json").exists())
            bind_training_video(adapter, log, trainer, root)
            self.assertEqual(len(log.run.rows), 1)

    def test_base_candidate_clean_and_perturbed_counts(self):
        from tests.logging.harness import runner

        for guided in (False, True):
            with (
                self.subTest(guided=guided),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, guided=guided)
                subject.video_seconds = 1.0
                subject.config["logging"] = {"clip": {"perturbed": True}}
                captures = []

                def encode(trainer, cfg, device, output, **kwargs):
                    captures.append(kwargs)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(b"encoded")

                with (
                    patch(
                        "scaldp.media.video.record_deployment_clip", side_effect=encode
                    ),
                    patch("builtins.print"),
                ):
                    subject.record_clip()
                rows = [row for row, _ in subject.logger.run.rows]
                self.assertEqual(
                    [call["perturbed"] for call in captures], [False, True]
                )
                self.assertIn("media/clip", rows[0])
                self.assertIn("media/clip_perturbed", rows[2])
                self.assertEqual(rows[-1]["media/clip_attempts"], 2)
                self.assertEqual(rows[-1]["media/clip_written"], 2)
                self.assertEqual(
                    subject.logger.run.notes["media_clip_last_capture"]["variant"],
                    "perturbed",
                )

    def test_student_variants_worker_flags_and_aggregate_status(self):
        from tests.logging.harness import runner

        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, student=True)
            subject.video_seconds = 1.0
            subject.config["logging"] = {"clip": {"perturbed": True}}
            checkpoint = Path(directory) / "model_0.pt"
            checkpoint.write_bytes(b"checkpoint")
            occupancy = [[0] * 20 for _ in range(10)]
            occupancy[2][3] = 4
            commands = []

            class Worker:
                def __init__(self, command, **kwargs):
                    commands.append(command)
                    output = Path(command[command.index("--output") + 1])
                    output.write_bytes(b"encoded")

                def wait(self, timeout):
                    return 0

            with (
                patch("scaldp.media.schedule.subprocess.Popen", side_effect=Worker),
                patch(
                    "scaldp.media.schedule.snapshot_monitor_current_occupancy",
                    return_value={"occupancy": occupancy},
                ),
                patch("builtins.print"),
            ):
                subject._record_clip(checkpoint)
            self.assertNotIn("--perturbed", commands[0])
            self.assertIn("--perturbed", commands[1])
            for option in ("--terrain-row", "--terrain-column"):
                self.assertEqual(
                    commands[0][commands[0].index(option) + 1],
                    commands[1][commands[1].index(option) + 1],
                )
            rows = [row for row, _ in subject.logger.run.rows]
            self.assertEqual(rows[-1]["media/clip_written"], 2)
            self.assertTrue(any("media/clip_perturbed" in row for row in rows))
            status = json.loads(
                (Path(directory) / "videos/clip_perturbed_0.status.json").read_text()
            )
            self.assertEqual(status["variant"], "perturbed")

    def test_ppo_launcher_flushes_open_clip_before_writer_stop_and_env_close(self):
        import importlib.util
        import sys
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "p5_fork_train", root / "unitree_rl_mjlab/scripts/train.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        events = []

        class RawEnv:
            def __init__(self, **kwargs):
                pass

            def close(self):
                events.append("env.close")

        class Wrapper:
            def __init__(self, env, **kwargs):
                self.env = env

            def close(self):
                self.env.env.close()

        class Writer:
            def save_video(self, video, it):
                self.axes = json.loads(video.with_suffix(".capture.json").read_text())
                events.append("video.ready")

        class Runner:
            current_learning_iteration = 0

            def __init__(self, env, cfg, *args, **kwargs):
                self.env = env
                self.logger = SimpleNamespace(
                    writer=Writer(),
                    rewbuffer=[],
                    lenbuffer=[],
                    stop_logging_writer=lambda: events.append("writer.stop"),
                )

            def _wrap_logging_writer(self):
                pass

            def add_git_repo_to_log(self, path):
                pass

            def load(self, path, *args, **kwargs):
                pass

            def learn(self, **kwargs):
                recorder = self.env.env
                recorder.step_count = 4
                recorder._start_recording()
                # Stock PPO stops the writer at the end of learn; capture is still open.
                self.logger.stop_logging_writer()
                self.capture_axes = self.logger.writer.axes

        for stopped in (False, True):
            with (
                self.subTest(stopped=stopped),
                tempfile.TemporaryDirectory() as directory,
            ):
                events.clear()
                # EF5 admits no fresh Ant PPO launch (its managed intent is a pinned
                # rejection example, tests/eval/test_preflight.py:429-433), and managed
                # mode inspects a live actor these doubles lack. So the double models a
                # historical continuation: a numbered checkpoint at iteration 0 plus
                # --legacy-eval-resume. The capture clocks stay those of a first rollout.
                cfg = module.TrainConfig(
                    env=load_env_cfg("Ant-Flat"),
                    agent=load_rl_cfg("Ant-Flat"),
                    video=True,
                    video_interval=16,
                    video_length=200,
                    legacy_eval_resume=True,
                )
                cfg.env.scene.num_envs = 4
                cfg.agent.num_steps_per_env = 4
                cfg.agent.resume = True
                import torch

                torch.save({"iter": 0}, Path(directory) / "model_0.pt")
                if stopped:

                    def interrupted(runner, **kwargs):
                        recorder = runner.env.env
                        recorder.step_count = 4
                        recorder._start_recording()
                        raise module._StopRequested("test signal")

                    learn_patch = patch.object(Runner, "learn", interrupted)
                else:
                    from contextlib import nullcontext

                    learn_patch = nullcontext()
                with (
                    patch.dict(
                        "os.environ", {"CUDA_VISIBLE_DEVICES": "", "WORLD_SIZE": "1"}
                    ),
                    patch.object(module, "configure_torch_backends"),
                    patch.object(module, "ManagerBasedRlEnv", RawEnv),
                    patch.object(module, "RslRlVecEnvWrapper", Wrapper),
                    patch.object(module, "VideoRecorder", Encoder),
                    patch.object(module, "load_runner_cls", return_value=Runner),
                    patch.object(module, "_install_wandb_capture"),
                    patch.object(module, "dump_yaml"),
                    patch.object(module, "_sync_wandb_legs"),
                    patch("builtins.print"),
                    learn_patch,
                ):
                    identity = {
                        "target_history": [
                            {
                                "leg": 1,
                                "start_transitions": 0,
                                "start_iterations": 0,
                                "target_transitions": 100,
                                "target_iterations": 10,
                            }
                        ]
                    }
                    (Path(directory) / "ppo_run_identity.json").write_text(
                        json.dumps(identity)
                    )
                    module.run_train("Ant-Flat", cfg, Path(directory))
                self.assertEqual(events, ["video.ready", "writer.stop", "env.close"])
                captures = list(
                    (Path(directory) / "videos/train").glob("*.capture.json")
                )
                self.assertEqual(
                    json.loads(captures[0].read_text()),
                    {"iteration": 1, "transitions": 16},
                )

    def test_base_builder_clean_hook_changes_only_recording_config(self):
        import mjlab.tasks  # noqa: F401  (registers the G1 tasks; do not rely on test order)
        import src.tasks  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg
        from scaldp.envs.mjlab import build_mjlab_env
        from scaldp.media.video import apply_clean_clip_disturbances

        before = load_env_cfg("Unitree-G1-Stairs")
        configs = []

        class StopBuild(Exception):
            pass

        def construct(config, **kwargs):
            configs.append(config)
            raise StopBuild

        for hook in (None, apply_clean_clip_disturbances):
            with (
                patch("mjlab.envs.ManagerBasedRlEnv", side_effect=construct),
                self.assertRaises(StopBuild),
            ):
                build_mjlab_env(
                    "Unitree-G1-Stairs", 1, "cpu", 0, configure_env_cfg=hook
                )
        perturbed, clean = configs
        self.assertIn("reset_robot_joints", perturbed.events)
        self.assertIn("reset_robot_joints", clean.events)
        self.assertNotIn("push_robot", clean.events)
        self.assertEqual(
            repr(load_env_cfg("Unitree-G1-Stairs").events), repr(before.events)
        )


class OfflineHistoryTests(unittest.TestCase):
    def tearDown(self):
        import wandb

        # unittest exits with a bool; this SDK's atexit protobuf expects an int.
        wandb.teardown(exit_code=0)

    def test_late_media_preserves_own_axes_in_real_trudi_and_ppo_history(self):
        import wandb
        from wandb.proto import wandb_internal_pb2
        from wandb.sdk.internal.datastore import DataStore
        from rsl_rl.utils.wandb_utils import WandbSummaryWriter
        from src.tasks.velocity.rl.runner import _PpoAxesWriter
        from scaldp.runs.telemetry import RunLogger

        # Numeric surrogate isolates SDK storage semantics; rendering/upload is a C4 gate.
        for family in ("trudi", "ppo"):
            with (
                self.subTest(family=family),
                tempfile.TemporaryDirectory() as directory,
                patch.dict(
                    "os.environ",
                    {
                        "WANDB_MODE": "offline",
                        "WANDB_DIR": directory,
                        "WANDB_API_KEY": "",
                    },
                ),
                patch.object(wandb, "Video", return_value=123),
            ):
                root = Path(directory)
                clip = root / "rl-video-step-4.mp4"
                clip.write_bytes(b"surrogate")
                clip.with_suffix(".capture.json").write_text(
                    json.dumps({"iteration": 0, "transitions": 16})
                )
                if family == "trudi":
                    log = RunLogger(
                        True,
                        project="logging-v2-offline-test",
                        run_name=family,
                        config={"task_id": "Ant-Flat"},
                        log_root=root,
                    )
                    log.set_axes(iteration=1, transitions=32)
                    log.log({"actor_loss": 2}, step=32)
                    log.log_video(
                        clip, step=16, key="video", iteration=0, transitions=16
                    )
                    log.set_axes(iteration=2, transitions=48)
                    log.log({"actor_loss": 1}, step=48)
                    log.finish()
                else:
                    initialize = wandb.init
                    with patch.object(
                        wandb,
                        "init",
                        side_effect=lambda **kwargs: initialize(
                            dir=str(root), **kwargs
                        ),
                    ):
                        writer = WandbSummaryWriter(
                            str(root),
                            flush_secs=1,
                            cfg={"wandb_project": "logging-v2-offline-test"},
                        )
                    log = _PpoAxesWriter(writer)
                    log.axes = {"iteration": 1, "transitions": 32}
                    log.add_scalar("actor_loss", 2, 1)
                    log.save_video(clip, 1)
                    # Same-process and fresh-writer resume both retain publication deduplication.
                    log.save_video(clip, 1)
                    writer.logged_videos.clear()
                    log.save_video(clip, 1)
                    log.axes = {"iteration": 2, "transitions": 48}
                    log.add_scalar("actor_loss", 1, 2)
                    writer.stop()
                    writer.close()
                binaries = list(root.glob("wandb/offline-run-*/*.wandb"))
                self.assertEqual(len(binaries), 1)
                store = DataStore()
                store.open_for_scan(str(binaries[0]))
                rows = []
                try:
                    while (blob := store.scan_data()) is not None:
                        record = wandb_internal_pb2.Record()
                        record.ParseFromString(blob)
                        if record.HasField("history"):
                            rows.append(
                                {
                                    item.key or ".".join(item.nested_key): json.loads(
                                        item.value_json
                                    )
                                    for item in record.history.item
                                }
                            )
                finally:
                    store.close()
                self.assertEqual(len(rows), 3)
                self.assertEqual([row["_step"] for row in rows], [0, 1, 2])
                self.assertEqual(
                    [(row["iteration"], row["transitions"]) for row in rows],
                    [(1, 32), (0, 16), (2, 48)],
                )
                self.assertEqual(rows[1]["video"], 123)


class OracleWrappedAttachTests(unittest.TestCase):
    def test_attach_through_oracle_wrapper_reaches_the_stepped_adapter(self):
        # KIT 7783281/7783282: the recorder landed on the label wrapper while the
        # inner adapter kept stepping the raw env, so no frame was ever recorded.
        from scaldp.envs.oracle import ConstantFamilyLabels, OracleLabelEnv
        from scaldp.media.training import attach_training_video

        raw = object()
        inner = SimpleNamespace(env=raw, num_envs=4)
        wrapped = OracleLabelEnv(inner, ConstantFamilyLabels(4, "cpu", "stairs"))
        with tempfile.TemporaryDirectory() as directory:
            attach_training_video(
                wrapped, Path(directory), interval=50, length=2, recorder_cls=Encoder
            )
        self.assertIs(inner.env, wrapped.env)
        self.assertIsInstance(inner.env, Encoder)
        self.assertIs(inner.env.env, raw)
        self.assertNotIn("env", vars(wrapped))
