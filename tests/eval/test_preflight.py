"""CPU configuration and actor builders only: no simulator or training evidence."""

import copy
import importlib.util
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch, Mock

import torch
import yaml
import mjlab.tasks
import src.tasks
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from scaldp.eval.interfaces import FileRef
from scaldp.eval.preflight import (
    TrainingIntent,
    PreflightError,
    PROMISES,
    _history,
    check_intent,
    prepare_training,
    prepare_trudi,
    prepare_ppo,
    check_live,
    check_ppo_live,
    check_trudi_live,
    describe_training_config,
    ppo_normalization,
    trudi_normalization,
    stamp_runner,
)
from scaldp.eval.spec import load_suite
from scaldp.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    import sys

    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


class IntentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = "Ant-Flat"
        cls.cfg = load_env_cfg(cls.task)
        cls.spec, cls.obs, cls.action = describe_training_config(cls.task, cls.cfg)
        cls.suite = load_suite(ROOT / "eval/configs/suites/ant-flat-v1.yaml")
        cls.intent = TrainingIntent(
            cls.suite.source,
            ("flat",),
            "ctrudi",
            "canonical_reverse_base",
            "state",
            "ant",
            60,
            cls.obs,
            cls.action,
            _history(cls.obs),
            trudi_normalization({"training": {}}, cls.spec),
            PROMISES,
            cls.task,
        )

    def test_checkpoint_free_and_training_reward_curriculum_independent(self):
        self.assertEqual(check_intent(self.intent).id, self.suite.id)
        cfg = copy.deepcopy(self.cfg)
        cfg.rewards = {}
        cfg.curriculum = {}
        cfg.episode_length_s = 3.0
        record = prepare_training(
            ROOT / "configs/trudi/managed_ant_base_intent.yaml",
            task_id=self.task,
            env_cfg=cfg,
            actor_family="ctrudi",
            profile="canonical_reverse_base",
            normalization=self.intent.normalization,
        )
        self.assertEqual(record["suite"]["sha256"], self.suite.source.sha256)
        self.assertNotIn("checkpoint", record)
        self.assertEqual(record["input_schema"], self.obs)

    def test_bad_pins_profiles_robot_rate_promises(self):
        variants = [
            dict(suite=FileRef(self.suite.source.path, "0" * 64)),
            dict(actor_family="oracle_ppo"),
            dict(profile="invented"),
            dict(robot="go2"),
            dict(control_hz=50),
            dict(normalization={}),
            dict(metadata_promises=("suite",)),
            dict(conditions=("missing",)),
            dict(observation_profile="depth"),
        ]
        for values in variants:
            with self.subTest(values=values), self.assertRaises(ValueError):
                check_intent(replace(self.intent, **values))

    def test_input_schema_history_and_action_drift(self):
        for field, value in [
            ("input_schema", dict(self.obs, schema_version=9)),
            ("history", {}),
            ("action", dict(self.action, dimension=9)),
            (
                "action",
                dict(
                    self.action, joint_order=list(reversed(self.action["joint_order"]))
                ),
            ),
        ]:
            with self.subTest(field=field), self.assertRaises(PreflightError):
                check_intent(replace(self.intent, **{field: value}))

    def test_declaration_normalization_mismatch(self):
        with self.assertRaisesRegex(PreflightError, "normalization"):
            prepare_training(
                ROOT / "configs/trudi/managed_ant_base_intent.yaml",
                task_id=self.task,
                env_cfg=self.cfg,
                actor_family="ctrudi",
                profile="canonical_reverse_base",
                normalization={},
            )

    def test_fresh_cannot_be_legacy_by_omission(self):
        for legacy in (False, True):
            with self.assertRaises(PreflightError):
                prepare_training(
                    None,
                    task_id=self.task,
                    env_cfg=self.cfg,
                    actor_family="ctrudi",
                    profile="canonical_reverse_base",
                    normalization={},
                    legacy_resume=legacy,
                )

    def test_explicit_historical_stamp_and_managed_resume_pin(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model_10.pt"
            torch.save(
                {
                    "actor": {},
                    "metadata": {},
                    "resolved_config": {"task_id": self.task},
                },
                path,
            )
            record = prepare_training(
                None,
                task_id=self.task,
                env_cfg=self.cfg,
                actor_family="ctrudi",
                profile="canonical_reverse_base",
                normalization={},
                legacy_resume=True,
                resume=path,
            )
            self.assertEqual(record["mode"], "legacy_resume")
            kwargs = dict(
                task_id=self.task,
                env_cfg=self.cfg,
                actor_family="ctrudi",
                profile="canonical_reverse_base",
                normalization=self.intent.normalization,
            )
            with self.assertRaisesRegex(PreflightError, "historical"):
                prepare_training(
                    ROOT / "configs/trudi/managed_ant_base_intent.yaml",
                    resume=path,
                    **kwargs,
                )
            managed = prepare_training(
                ROOT / "configs/trudi/managed_ant_base_intent.yaml", **kwargs
            )
            torch.save({"metadata": {"eval_preflight": managed}}, path)
            self.assertEqual(
                prepare_training(
                    ROOT / "configs/trudi/managed_ant_base_intent.yaml",
                    resume=path,
                    **kwargs,
                )["suite"],
                managed["suite"],
            )
            with self.assertRaisesRegex(PreflightError, "managed checkpoint"):
                prepare_training(None, resume=path, legacy_resume=True, **kwargs)
            managed["suite"]["sha256"] = "0" * 64
            torch.save({"metadata": {"eval_preflight": managed}}, path)
            with self.assertRaisesRegex(PreflightError, "resume suite"):
                prepare_training(
                    ROOT / "configs/trudi/managed_ant_base_intent.yaml",
                    resume=path,
                    **kwargs,
                )

    def test_future_checkpoint_stamp_survives_trainer_replacement(self):
        class Trainer:
            def checkpoint_payload(self, metadata=None):
                return {"metadata": metadata, "format_version": 3, "rng": "unchanged"}

        runner = N(trainer=Trainer())
        runner.save = lambda: runner.trainer.checkpoint_payload({"existing": True})
        stamp_runner(runner, {"suite": "test"})
        for _ in range(2):
            payload = runner.save()
            self.assertEqual(
                payload["metadata"],
                {"existing": True, "eval_preflight": {"suite": "test"}},
            )
            self.assertEqual(payload["format_version"], 3)
            self.assertEqual(payload["rng"], "unchanged")
            runner.trainer = Trainer()


class ProducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = module("ef5_base_train", "src/scaldp/runs/launch_base.py")
        cls.am = module("ef5_am_train", "src/scaldp/runs/launch_action_matching.py")
        cls.ppo = module("ef5_ppo_train", "unitree_rl_mjlab/scripts/train.py")

    def test_direct_base_and_action_matching_launch_refuse_before_env_or_logger(self):
        for entry, argv in [
            (
                self.base,
                [
                    "train",
                    "Ant-Flat",
                    "--config",
                    str(ROOT / "configs/trudi/ant_flat.yaml"),
                ],
            ),
            (
                self.am,
                [
                    "train",
                    "--config",
                    str(ROOT / "configs/trudi/action_matching_ant_flat.yaml"),
                ],
            ),
        ]:
            with (
                self.subTest(entry=entry.__name__),
                patch("sys.argv", argv),
                patch.object(entry, "build_training_env") as env,
                patch("scaldp.runs.telemetry.RunLogger") as logger,
            ):
                with self.assertRaisesRegex(PreflightError, "fresh managed launch"):
                    entry.main()
                env.assert_not_called()
                logger.assert_not_called()

    def test_static_only_cli_checks_admission_without_creating_run_or_logger(self):
        import contextlib
        import io

        for entry, is_am in ((self.base, False), (self.am, True)):
            for managed in (False, True):
                with (
                    self.subTest(action_matching=is_am, managed=managed),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    name = ("managed_" if managed else "") + (
                        "action_matching_ant_flat.yaml" if is_am else "ant_flat.yaml"
                    )
                    run = Path(temp) / "must-not-exist"
                    argv = (
                        ["train"]
                        + ([] if is_am else ["Ant-Flat"])
                        + [
                            "--config",
                            str(ROOT / "configs/trudi" / name),
                            "--eval-preflight-only",
                            "--run-dir",
                            str(run),
                            "--dry-run",
                        ]
                    )
                    with (
                        patch("sys.argv", argv),
                        patch.object(entry, "build_training_env") as env,
                        patch("scaldp.runs.telemetry.RunLogger") as logger,
                        patch.object(entry, "prepare_run") as register,
                        contextlib.redirect_stdout(io.StringIO()) as output,
                    ):
                        if managed:
                            entry.main()
                            self.assertEqual(
                                json.loads(output.getvalue())["mode"], "managed"
                            )
                        else:
                            with self.assertRaisesRegex(
                                PreflightError, "fresh managed launch"
                            ):
                                entry.main()
                        env.assert_not_called()
                        logger.assert_not_called()
                        register.assert_not_called()
                    self.assertFalse(run.exists())

    def test_capacity_direct_paths_refuse_before_allocation(self):
        cfg = self.base.load_profile_config(
            ROOT / "configs/trudi/ant_flat.yaml", "canonical_reverse_base"
        )
        with patch.object(self.base, "build_run_env") as env:
            for call in (
                lambda: self.base.preflight(cfg, "cpu"),
                lambda: self.base.capacity_check(cfg, 1, "cpu"),
            ):
                with self.assertRaises(PreflightError):
                    call()
            env.assert_not_called()

    def test_direct_ppo_worker_and_launcher_refuse_before_allocation(self):
        cfg = self.ppo.TrainConfig.from_task("Ant-Flat")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(self.ppo, "ManagerBasedRlEnv") as env,
            patch.object(self.ppo, "select_gpus") as gpu,
        ):
            for call in (
                lambda: self.ppo.run_train("Ant-Flat", cfg, Path(temp)),
                lambda: self.ppo._launch_training_locked(
                    "Ant-Flat", cfg, Path(temp), "test"
                ),
            ):
                with self.assertRaisesRegex(PreflightError, "fresh managed launch"):
                    call()
            env.assert_not_called()
            gpu.assert_not_called()

    def test_train_sbatch_style_resume_is_legacy_without_new_flags(self):
        from contextlib import ExitStack

        class BeforeAllocation(Exception):
            pass

        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "model_10.pt"
            torch.save({"metadata": {}}, checkpoint)
            for capacity in (False, True):
                argv = [
                    "train",
                    "Ant-Flat",
                    "--config",
                    str(ROOT / "configs/trudi/ant_flat.yaml"),
                    "--resume",
                    str(checkpoint),
                    "--num-envs",
                    "1",
                ]
                if capacity:
                    argv += ["--capacity-check"]
                with self.subTest(capacity=capacity), ExitStack() as stack:
                    stack.enter_context(patch("sys.argv", argv))
                    stack.enter_context(
                        patch.object(self.base, "assert_video_schedule")
                    )
                    gate = stack.enter_context(
                        patch.object(self.base, "prepare_trudi", wraps=prepare_trudi)
                    )
                    if capacity:
                        stop = stack.enter_context(
                            patch.object(
                                self.base,
                                "capacity_check",
                                side_effect=BeforeAllocation,
                            )
                        )
                    else:
                        stop = stack.enter_context(
                            patch.object(
                                self.base, "prepare_run", side_effect=BeforeAllocation
                            )
                        )
                    stack.enter_context(
                        patch.object(
                            self.base,
                            "build_training_env",
                            side_effect=AssertionError("allocated"),
                        )
                    )
                    with self.assertRaises(BeforeAllocation):
                        self.base.main()
                    config = gate.call_args.args[0]
                    record = prepare_trudi(config, resume=checkpoint)
                    self.assertEqual(record["mode"], "legacy_resume")
                    self.assertIn("unknown", record["compatibility"])
                    self.assertEqual(config["run_algorithm"], "ctrudi")
                    if capacity:
                        self.assertEqual(
                            stop.call_args.kwargs["compatibility_record"]["mode"],
                            "legacy_resume",
                        )

    def test_resume_wandb_name_group_id_and_logger_order_unchanged(self):
        from contextlib import ExitStack
        from scaldp.runs.telemetry import RunLogger

        class AtLogger(Exception):
            pass

        for entry, is_am in ((self.base, False), (self.am, True)):
            with (
                self.subTest(action_matching=is_am),
                tempfile.TemporaryDirectory() as temp,
                ExitStack() as stack,
            ):
                checkpoint = Path(temp) / "model_10.pt"
                payload = {"metadata": {"wandb_run_id": "original-id"}}
                torch.save(payload, checkpoint)
                config_path = (
                    ROOT
                    / "configs/trudi"
                    / ("action_matching_ant_flat.yaml" if is_am else "ant_flat.yaml")
                )
                argv = (
                    ["train"]
                    + ([] if is_am else ["Ant-Flat"])
                    + [
                        "--config",
                        str(config_path),
                        "--resume",
                        str(checkpoint),
                        "--run-dir",
                        temp,
                        "--num-envs",
                        "1",
                        "--wandb",
                        "--no-training-video",
                    ]
                )
                if is_am:
                    argv += ["--teacher", str(Path(temp) / "teacher.pt")]
                stack.enter_context(patch("sys.argv", argv))
                stack.enter_context(
                    patch.dict(
                        "os.environ",
                        {"WANDB_MODE": "offline", "WANDB_RUN_GROUP": "original-group"},
                    )
                )
                stack.enter_context(
                    patch("scaldp.checkpoints.io.load_checkpoint", return_value=payload)
                )
                stack.enter_context(
                    patch.object(
                        entry,
                        "prepare_run",
                        return_value={
                            "checkpoint": checkpoint,
                            "identity": {},
                            "run_name": "original-name",
                            "start_transitions": 10,
                            "start_iterations": 1,
                        },
                    )
                )
                for name in (
                    "persist_run",
                    "start_leg",
                    "finish_leg",
                    "record_leg_history",
                ):
                    stack.enter_context(patch.object(entry, name))
                if not is_am:
                    stack.enter_context(patch.object(entry, "assert_video_schedule"))
                else:
                    stack.enter_context(
                        patch.object(entry, "load_ppo_teacher", return_value=N())
                    )
                    stack.enter_context(
                        patch.object(entry, "TeacherRouter", return_value=N())
                    )
                stack.enter_context(
                    patch.object(
                        entry, "build_training_env", return_value=N(close=Mock())
                    )
                )
                constructor = stack.enter_context(
                    patch.object(
                        entry,
                        "ActionMatchingMjlabRunner" if is_am else "CTrudiMjlabRunner",
                    )
                )
                fake_wandb = N(init=Mock(side_effect=AtLogger))
                stack.enter_context(patch.dict("sys.modules", {"wandb": fake_wandb}))

                def logger(enabled, **kwargs):
                    # Exercise the real W&B argument resolution, using a temporary log root.
                    kwargs["log_root"] = Path(temp)
                    return RunLogger(enabled, **kwargs)

                stack.enter_context(
                    patch("scaldp.runs.telemetry.RunLogger", side_effect=logger)
                )
                with self.assertRaises(AtLogger):
                    entry.main()
                constructor.assert_not_called()
                call = fake_wandb.init.call_args.kwargs
                self.assertEqual(
                    (call["name"], call["group"], call["id"], call["resume"]),
                    ("original-name", "original-group", "original-id", "must"),
                )

    def test_runner_load_order_preserves_logger_and_stop_hooks(self):
        # Source order is exact here: these calls are intentionally in separate
        # exception scopes, preserving the pre-existing cleanup/signal lifecycle.
        import inspect

        for entry, is_am in ((self.base, False), (self.am, True)):
            source = inspect.getsource(entry.main)
            self.assertLess(
                source.index("logger = RunSession.open("),
                source.index(
                    "runner = "
                    + ("ActionMatchingMjlabRunner(" if is_am else "CTrudiMjlabRunner(")
                ),
            )
            self.assertLess(
                source.index(
                    "RunSession.install_stop_handler("
                    if is_am
                    else "install_stop_handler("
                ),
                source.index("runner.load(args.resume)"),
            )
            self.assertLess(
                source.index("runner.load(args.resume)"),
                source.index("check_trudi_live("),
            )
        source = inspect.getsource(self.ppo.run_train)
        self.assertLess(
            source.index("_install_wandb_capture("), source.index("runner.load(")
        )
        self.assertLess(
            source.index("runner.add_git_repo_to_log("), source.index("runner.load(")
        )

    def test_ppo_checks_checkpoint_selected_after_pending_leg_recovery(self):
        class Checked(Exception):
            pass

        cfg = self.ppo.TrainConfig.from_task("Ant-Flat")
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)

            def recovery(directory):
                (directory / "model_49.pt").touch()

            def check(task, args, *, resume):
                self.assertEqual(resume, run / "model_49.pt")
                raise Checked

            # R9 retained: eval.preflight.prepare_ppo only in
            # ProducerTests.test_ppo_checks_checkpoint_selected_after_pending_leg_recovery. This
            # test deliberately patches the historical native facade to verify its producer binding.
            # Never reuse this test-only alias mutation in production or replace it with a canonical
            # patch that stops exercising the native caller.
            with (
                patch.object(self.ppo, "_recover_pending_leg", side_effect=recovery),
                patch("eval.preflight.prepare_ppo", side_effect=check),
            ):
                with self.assertRaises(Checked):
                    self.ppo._launch_training_locked("Ant-Flat", cfg, run, "test")

    def test_all_managed_examples_static_pass(self):
        for task, name in [
            ("Unitree-Go2-Stairs-G1Cmd-Depth", "managed_go2_depth_ppo_intent")
        ]:
            with self.subTest(task=task):
                cfg = replace(
                    self.ppo.TrainConfig.from_task(task),
                    eval_preflight=str(ROOT / f"configs/trudi/{name}.yaml"),
                )
                self.assertEqual(prepare_ppo(task, cfg)["mode"], "managed")
        cfg = self.base.load_profile_config(
            ROOT / "configs/trudi/managed_ant_flat.yaml", "canonical_reverse_base"
        )
        self.assertEqual(prepare_trudi(cfg)["mode"], "managed")
        cfg = self.am.load_action_matching_config(
            ROOT / "configs/trudi/managed_action_matching_ant_flat.yaml"
        )
        self.assertEqual(prepare_trudi(cfg)["mode"], "managed")
        cfg = self.base.load_profile_config(
            ROOT / "configs/trudi/smoke_go2_depth_mixed_trudi_kd.yaml",
            "canonical_reverse_base",
        )
        self.assertEqual(prepare_trudi(cfg)["mode"], "managed")

    def test_ppo_actual_actor_builder_and_normalizer(self):
        from tensordict import TensorDict
        from rsl_rl.models import MLPModel, CNNModel

        for task, name in [
            ("Unitree-Go2-Stairs-G1Cmd-Depth", "managed_go2_depth_ppo_intent")
        ]:
            with self.subTest(task=task):
                cfg = replace(
                    self.ppo.TrainConfig.from_task(task),
                    eval_preflight=str(ROOT / f"configs/trudi/{name}.yaml"),
                )
                record = prepare_ppo(task, cfg)
                groups = {
                    k: torch.zeros((1, *v))
                    for k, v in record["input_schema"]["groups"].items()
                }
                actor_cfg = asdict(cfg.agent.actor)
                cls = CNNModel if "Depth" in task else MLPModel
                actor_cfg.pop("class_name")
                if cls is MLPModel:
                    actor_cfg.pop("cnn_cfg")
                actor = cls(
                    TensorDict(groups, batch_size=[1]),
                    asdict(cfg.agent)["obs_groups"],
                    "actor",
                    record["action"]["dimension"],
                    **actor_cfg,
                )
                env = N(cfg=cfg.env, step_dt=1 / record["control_hz"])
                runner = N(alg=N(actor=actor))
                state = copy.deepcopy(actor.state_dict())
                rng = torch.get_rng_state().clone()
                actual = check_ppo_live(record, env, runner)
                self.assertTrue(actual["actual_checked"])
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for k, v in actor.state_dict().items():
                    self.assertTrue(torch.equal(v, state[k]), k)
                env.step_dt = 0.5
                with self.assertRaisesRegex(PreflightError, "control rate"):
                    check_ppo_live(record, env, runner)

    def test_ppo_immutable_save_adds_suite_preserving_old_infos_and_bytes(self):
        class Runner:
            def __init__(self):
                self.logger = N(save_model=lambda *args: None)
                self.current_learning_iteration = 1

            def save(self, path, infos=None):
                torch.save({"infos": infos, "iter": 1, "rng": "same"}, path)

        wrapped = self.ppo._immutable_runner_class(Runner, None, {"suite": "pin"})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model_1.pt"
            r = wrapped()
            r.save(str(path), {"existing": True})
            before = path.read_bytes()
            p = torch.load(path, weights_only=False)
            self.assertEqual(
                p["infos"], {"existing": True, "eval_preflight": {"suite": "pin"}}
            )
            r.save(str(path))
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(FileExistsError):
                wrapped().save(str(path))

    def test_direct_trudi_launch_actual_mismatch_precedes_wandb(self):
        from contextlib import ExitStack

        for entry, cfg_name, is_am in [
            (self.base, "managed_ant_flat.yaml", False),
            (self.am, "managed_action_matching_ant_flat.yaml", True),
        ]:
            with (
                self.subTest(entry=entry.__name__),
                tempfile.TemporaryDirectory() as temp,
                ExitStack() as stack,
            ):
                config = (
                    entry.load_action_matching_config
                    if is_am
                    else lambda p: entry.load_profile_config(
                        p, "canonical_reverse_base"
                    )
                )(ROOT / "configs/trudi" / cfg_name)
                # Labelled double: actual env rate contradicts the intent.
                env = N(cfg=load_env_cfg("Ant-Flat"), step_dt=0.5, close=Mock())
                actor = type(
                    "DiffusionActor", (), {"observation_dim": 48, "action_dim": 8}
                )()
                from scaldp.observations.normalizer import EmpiricalNormalizer

                normalizer = EmpiricalNormalizer(48)
                trainer = N(
                    actor=actor,
                    actor_normalizer=normalizer,
                    PROFILE_NAME="canonical_reverse_base",
                )
                runner = N(trainer=trainer, config=config)
                argv = (
                    ["train"]
                    + ([] if is_am else ["Ant-Flat"])
                    + [
                        "--config",
                        str(ROOT / "configs/trudi" / cfg_name),
                        "--num-envs",
                        "1",
                        "--run-dir",
                        temp,
                        "--no-training-video",
                    ]
                )
                if is_am:
                    argv += ["--teacher", str(Path(temp) / "teacher.pt")]
                    stack.enter_context(
                        patch.object(entry, "load_ppo_teacher", return_value=N())
                    )
                    stack.enter_context(
                        patch.object(entry, "TeacherRouter", return_value=N())
                    )
                else:
                    stack.enter_context(patch.object(entry, "assert_video_schedule"))
                stack.enter_context(patch("sys.argv", argv))
                stack.enter_context(
                    patch.object(entry, "build_training_env", return_value=env)
                )
                stack.enter_context(
                    patch.object(
                        entry,
                        "ActionMatchingMjlabRunner" if is_am else "CTrudiMjlabRunner",
                        return_value=runner,
                    )
                )
                stack.enter_context(
                    patch.object(
                        entry,
                        "prepare_run",
                        return_value={
                            "checkpoint": None,
                            "identity": {},
                            "run_name": "test",
                            "start_transitions": 0,
                            "start_iterations": 0,
                        },
                    )
                )
                for name in (
                    "persist_run",
                    "start_leg",
                    "finish_leg",
                    "record_leg_history",
                ):
                    stack.enter_context(patch.object(entry, name))
                logger = stack.enter_context(patch("scaldp.runs.telemetry.RunLogger"))
                with self.assertRaisesRegex(PreflightError, "actual control rate"):
                    entry.main()
                logger.assert_not_called()
                env.close.assert_called_once()

    def test_capacity_actual_mismatch_precedes_update(self):
        cfg = self.base.load_profile_config(
            ROOT / "configs/trudi/managed_ant_flat.yaml", "canonical_reverse_base"
        )
        record = prepare_trudi(cfg)
        env = N(cfg=load_env_cfg("Ant-Flat"), step_dt=0.5, close=Mock())
        from scaldp.observations.normalizer import EmpiricalNormalizer

        actor = type("DiffusionActor", (), {"observation_dim": 48, "action_dim": 8})()
        runner = N(
            trainer=N(
                actor=actor,
                actor_normalizer=EmpiricalNormalizer(48),
                PROFILE_NAME="canonical_reverse_base",
            ),
            config=cfg,
            collect_and_update=Mock(),
        )
        with (
            patch.object(self.base, "build_run_env", return_value=env),
            patch.object(self.base, "CTrudiMjlabRunner", return_value=runner),
        ):
            for call in (
                lambda: self.base.preflight(cfg, "cpu", compatibility_record=record),
                lambda: self.base.capacity_check(
                    cfg, 1, "cpu", compatibility_record=record
                ),
            ):
                with self.assertRaisesRegex(PreflightError, "actual control rate"):
                    call()
            runner.collect_and_update.assert_not_called()

    def test_direct_ppo_worker_actual_mismatch_precedes_logger_startup(self):
        from contextlib import ExitStack

        task = "Unitree-Go2-Stairs-G1Cmd-Depth"
        cfg = replace(
            self.ppo.TrainConfig.from_task(task),
            eval_preflight=str(
                ROOT / "configs/trudi/managed_go2_depth_ppo_intent.yaml"
            ),
            video=False,
        )
        raw = N(cfg=cfg.env, step_dt=0.5, close=Mock())
        normalizer = type("EmpiricalNormalization", (), {"eps": 0.01})()
        actor = type("CNNModel", (), {"obs_normalizer": normalizer, "obs_dim": 47})()
        runner = N(alg=N(actor=actor))
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}))
            stack.enter_context(
                patch.object(self.ppo, "ManagerBasedRlEnv", return_value=raw)
            )
            stack.enter_context(
                patch.object(
                    self.ppo, "RslRlVecEnvWrapper", side_effect=lambda env, **kw: env
                )
            )
            stack.enter_context(
                patch.object(
                    self.ppo,
                    "load_runner_cls",
                    return_value=lambda *args, **kwargs: runner,
                )
            )
            stack.enter_context(
                patch.object(
                    self.ppo,
                    "_immutable_runner_class",
                    side_effect=lambda cls, *args: cls,
                )
            )
            logger = stack.enter_context(
                patch.object(self.ppo, "_install_wandb_capture")
            )
            with self.assertRaisesRegex(PreflightError, "actual control rate"):
                self.ppo.run_train(task, cfg, Path(temp))
            logger.assert_not_called()
            raw.close.assert_called_once()

    def test_real_trudi_builders_and_checkpoint_descriptor_round_trip(self):
        from scaldp.trainers.base.registry import create_base_trainer

        for cfg_name in (
            "managed_ant_flat.yaml",
            "final_go2_depth_mixed_trudi_zero_kd.yaml",
        ):
            with self.subTest(config=cfg_name):
                cfg = self.base.load_profile_config(
                    ROOT / "configs/trudi" / cfg_name, "canonical_reverse_base"
                )
                cfg.pop("guided_distillation", None)
                cfg["network"].update(actor_width=16, actor_layers=1, critic_width=16)
                record = prepare_trudi(cfg)
                trainer = create_base_trainer(cfg, 1, "cpu")
                raw = N(
                    cfg=load_env_cfg(cfg["task_id"]), step_dt=1 / record["control_hz"]
                )
                runner = N(trainer=trainer, config=cfg)
                checked = check_trudi_live(record, raw, runner)
                self.assertTrue(checked["actual_checked"])
                runner.save = lambda: runner.trainer.checkpoint_payload(
                    {"existing": "kept"}
                )
                stamp_runner(runner, checked)
                payload = runner.save()
                self.assertEqual(
                    payload["metadata"]["eval_preflight"]["input_schema"],
                    record["input_schema"],
                )
                self.assertEqual(payload["metadata"]["existing"], "kept")
                self.assertEqual(
                    payload["format_version"], 5 if "depth" in cfg_name else 3
                )
                trainer.actor_normalizer.eps = 0.1
                with self.assertRaisesRegex(PreflightError, "normalization"):
                    check_trudi_live(record, raw, runner)

    def test_actual_ppo_action_input_and_rate_drift_fail_static(self):
        task = "Unitree-Go2-Stairs-G1Cmd-Depth"
        original = replace(
            self.ppo.TrainConfig.from_task(task),
            eval_preflight=str(
                ROOT / "configs/trudi/managed_go2_depth_ppo_intent.yaml"
            ),
        )
        for mutate in (
            lambda cfg: setattr(cfg.env.actions["joint_pos"], "scale", 0.5),
            lambda cfg: setattr(cfg.env.observations["actor"], "history_length", 2),
            lambda cfg: setattr(cfg.env, "decimation", cfg.env.decimation + 1),
            lambda cfg: setattr(cfg.agent.actor, "obs_normalization", False),
        ):
            cfg = copy.deepcopy(original)
            mutate(cfg)
            with self.assertRaises(ValueError):
                prepare_ppo(task, cfg)

    def test_native_flat_ppo_fails_closed_on_known_normalization_gap(self):
        for task, name in [
            ("Ant-Flat", "managed_ant_ppo_intent"),
            ("Unitree-Go2-Stairs-G1Cmd", "managed_go2_scan_ppo_intent"),
        ]:
            cfg = replace(
                self.ppo.TrainConfig.from_task(task),
                eval_preflight=str(ROOT / f"configs/trudi/{name}.yaml"),
            )
            with self.assertRaisesRegex(
                PreflightError, "flat PPO normalization unsupported"
            ):
                prepare_ppo(task, cfg)

    def test_unconfigured_dry_run_is_unadmitted_preview(self):
        import io
        from contextlib import redirect_stdout

        with (
            patch(
                "sys.argv",
                [
                    "train",
                    "Ant-Flat",
                    "--config",
                    str(ROOT / "configs/trudi/ant_flat.yaml"),
                    "--dry-run",
                ],
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.base.main()
        preview = yaml.safe_load(out.getvalue())
        self.assertEqual(
            preview["eval_preflight"],
            {"mode": "unconfigured_preview", "admitted": False},
        )
