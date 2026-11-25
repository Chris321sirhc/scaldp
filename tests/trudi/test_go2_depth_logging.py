import unittest
import subprocess
import json
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stdout

from tests.logging.contract import Context, assert_keys, environment_keys, keys, load
from scaldp.runs.naming import parse_name, run_name, wandb_fields
from scaldp.runs.logging import depth_dagger_metadata

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
STAIRS_TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
FAMILIES = ("stairs", "slopes", "rough", "waves")


class DepthIdentityManifestTests(unittest.TestCase):
    def test_depth_arm_names_groups_tags_and_profiles(self):
        arms = (
            ("ppo", "go2_depth_ppo"),
            ("dagger", "go2_depth_dagger"),
            ("trudi-base", "ctrudi"),
        )
        for algo, _loader in arms:
            with self.subTest(algo=algo):
                name = run_name(
                    TASK, algo=algo, purpose="smoke", seed=0, uid="job999999-0"
                )
                self.assertEqual(
                    name,
                    f"go2-depth.g1cmd.smoke.{algo}-mixed-uniformnoise-s0-job999999-0",
                )
                fields = wandb_fields(
                    TASK,
                    algo=algo,
                    profile="go2-depth",
                    seed=0,
                    site="kit",
                    purpose="smoke",
                    extra_tags=[
                        "observation:depth",
                        "actor-scan:none",
                        "depth-pixel-noise:none",
                    ],
                )
                self.assertEqual(
                    fields["group"], f"go2-depth-{algo}-mixed-uniformnoise"
                )
                self.assertEqual(fields["job_type"], algo)
                self.assertEqual(
                    fields["tags"],
                    [
                        f"algo:{algo}",
                        "terrain:mixed",
                        "noise:uniformnoise",
                        "seed:0",
                        f"task:{TASK}",
                        "robot:go2-depth",
                        "recipe:g1cmd",
                        "site:kit",
                        "profile:go2-depth",
                        "purpose:smoke",
                        "observation:depth",
                        "actor-scan:none",
                        "depth-pixel-noise:none",
                    ],
                )
                parsed = parse_name(name)
                self.assertEqual(parsed["algo"], algo)
                self.assertEqual(parsed["terrain"], "mixed")
                eval_name = run_name(
                    TASK,
                    algo=algo,
                    kind="eval",
                    purpose="probe",
                    seed=0,
                    uid="job999999-0",
                )
                self.assertEqual(
                    eval_name,
                    f"go2-depth.g1cmd.eval.probe.{algo}-mixed-uniformnoise-s0-job999999-0",
                )
                eval_fields = wandb_fields(
                    TASK, algo=algo, profile="go2-depth", kind="eval", purpose="probe"
                )
                self.assertEqual(
                    (
                        eval_fields["group"],
                        eval_fields["job_type"],
                        "purpose:probe" in eval_fields["tags"],
                    ),
                    (f"go2-depth-{algo}-mixed-uniformnoise", "eval", True),
                )

    def test_stairs_depth_uses_stairs_slug_and_depth_robot_tag(self):
        name = run_name(
            STAIRS_TASK, algo="trudi-base", purpose="smoke", seed=0, uid="job123-0"
        )
        self.assertEqual(
            name, "go2-depth.g1cmd.smoke.trudi-base-stairs-uniformnoise-s0-job123-0"
        )
        fields = wandb_fields(
            STAIRS_TASK, algo="trudi-base", profile="go2-depth", seed=0
        )
        self.assertEqual(fields["group"], "go2-depth-trudi-base-stairs-uniformnoise")
        self.assertIn("robot:go2-depth", fields["tags"])
        self.assertEqual(parse_name(name)["robot"], "go2-depth")

    def test_shell_registers_dagger_with_uniform_profile_group(self):
        command = (
            'source "containers/kit-naming.sh"; RUN_ALGO=dagger RUN_PROFILE=go2-depth '
            "RUN_PURPOSE=smoke RUN_UID=job999999-0 SEED=0; "
            "kit_run_name Unitree-Go2-Rough-G1Cmd-Depth; printf '\\n'; "
            "kit_export_wandb_fields Unitree-Go2-Rough-G1Cmd-Depth; "
            'printf \'%s\\n%s\\n\' "$WANDB_RUN_GROUP" "$WANDB_JOB_TYPE"'
        )
        result = subprocess.run(
            ["bash", "-c", command], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "go2-depth.g1cmd.smoke.dagger-mixed-uniformnoise-s0-job999999-0",
                "go2-depth-dagger-mixed-uniformnoise",
                "dagger",
            ],
        )

    def test_dagger_metadata_names_learner_and_profile_carrier(self):
        self.assertEqual(
            depth_dagger_metadata({"algorithm_profile": "canonical_reverse_base"}),
            {
                "run_algorithm": "dagger",
                "learner_identity": "routed_depth_dagger",
                "algorithm_profile_carrier": "canonical_reverse_base",
            },
        )
        with self.assertRaisesRegex(ValueError, "profile carrier"):
            depth_dagger_metadata({"algorithm_profile": "other"})

    def test_manifest_is_finite_l0_go2_and_unbounded(self):
        manifest = load("dagger-depth")
        self.assertEqual(manifest["extends"], ["l0-common"])
        context = Context(
            families=FAMILIES,
            valid_families=("stairs", "waves"),
            episode_history=True,
            support_bounded=False,
            env_keys=("Episode_Reward/progress",),
            allow_empty=("valid_family",),
        )
        required, optional = keys("dagger-depth", context=context)
        self.assertTrue({"iteration", "transitions"} <= required)
        self.assertTrue(
            {
                "dagger/mse",
                "dagger/teacher/stairs/action_abs_mean",
                "dagger/teacher/waves/action_nominal_exceedance",
            }
            <= optional
        )
        self.assertEqual(
            {key for key in required if key.startswith("dagger/oracle/count_")},
            {f"dagger/oracle/count_{family}" for family in FAMILIES},
        )
        self.assertIn("Train/mean_reward", required)
        self.assertIn(
            "Episode_Metrics/action_nominal_exceedance",
            environment_keys("go2", support_bounded=False),
        )
        self.assertNotIn(
            "Episode_Metrics/action_saturation",
            environment_keys("go2", support_bounded=False),
        )
        self.assertFalse(
            any(key.startswith(("Loss/", "trudi/")) for key in required | optional)
        )
        self.assertEqual(load("ppo")["extends"], ["l0-common"])
        self.assertEqual(load("l2-candidate-a")["extends"], ["l1-trudi-base"])


class DepthDaggerIdentityLoggerTests(unittest.TestCase):
    def config(self):
        return {
            "task_id": TASK,
            "algorithm_profile": "canonical_reverse_base",
            "training": {},
            "logging": {
                "eval": {
                    "enabled": True,
                    "interval_transitions": 5_000_000,
                    "episodes": 100,
                    "conditions": [],
                }
            },
        }

    def test_seed_identity_and_inactive_eval_keep_defaults(self):
        from scaldp.runs.launch_depth_dagger import resolve_depth_run

        config = self.config()
        with patch.dict(
            "os.environ", {"SLURM_ARRAY_JOB_ID": "888888", "SLURM_ARRAY_TASK_ID": "1"}
        ):
            name, fields = resolve_depth_run(config, 17)
        self.assertEqual(
            name, "go2-depth.g1cmd.smoke.dagger-mixed-uniformnoise-s17-job888888-1"
        )
        self.assertEqual(
            (fields["group"], fields["job_type"]),
            ("go2-depth-dagger-mixed-uniformnoise", "dagger"),
        )
        self.assertIn("seed:17", fields["tags"])
        self.assertEqual(
            (config["seed"], config["run_algorithm"], config["run_profile"]),
            (17, "dagger", "go2-depth"),
        )
        self.assertEqual(config["learner_identity"], "routed_depth_dagger")
        self.assertEqual(config["algorithm_profile_carrier"], "canonical_reverse_base")
        self.assertEqual(
            config["logging"]["eval"],
            {
                "enabled": False,
                "interval_transitions": 5_000_000,
                "episodes": 100,
                "conditions": [],
                "reason": "DAgger has no periodic training evaluator; use post-hoc depth evaluation.",
            },
        )

    def test_run_uid_override_matches_kit_name_for_smoke_directory(self):
        from scaldp.runs.launch_depth_dagger import resolve_depth_run

        with patch.dict(
            "os.environ", {"RUN_UID": "job7444974-0", "SLURM_JOB_ID": "7444974"}
        ):
            name, _ = resolve_depth_run(self.config(), 0)
        self.assertEqual(
            name, "go2-depth.g1cmd.smoke.dagger-mixed-uniformnoise-s0-job7444974-0"
        )

    def test_explicit_training_evaluation_request_is_rejected(self):
        from scaldp.runs.launch_depth_dagger import (
            _requests_training_eval,
            resolve_depth_run,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("logging:\n  eval:\n    enabled: true\n")
            self.assertTrue(_requests_training_eval(path))
            with self.assertRaisesRegex(
                ValueError, "training evaluation is unsupported"
            ):
                resolve_depth_run(
                    self.config(),
                    0,
                    training_eval_requested=_requests_training_eval(path),
                )
            path.write_text("logging:\n  eval:\n    enabled: false\n")
            self.assertFalse(_requests_training_eval(path))

    def test_cli_dry_run_resolves_seed_before_teacher_config(self):
        from scaldp.runs.launch_depth_dagger import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path, manifest = root / "config.yaml", root / "teachers.json"
            config_path.write_text("{}\n")
            manifest.write_text("{}\n")
            config = self.config() | {
                "guided_distillation": {"teacher": {"manifest": str(manifest)}}
            }
            seen, output = [], io.StringIO()
            with (
                patch("scaldp.config.load_config", return_value=config),
                patch(
                    "scaldp.supervision.guided_kd.resolve_guided_config",
                    side_effect=lambda cfg, *_: seen.append(cfg["seed"]),
                ),
                patch(
                    "scaldp.supervision.config.parse_guided_settings", return_value=None
                ),
                patch.dict(
                    "os.environ",
                    {"SLURM_ARRAY_JOB_ID": "888888", "SLURM_ARRAY_TASK_ID": "1"},
                ),
                redirect_stdout(output),
            ):
                self.assertEqual(
                    main(
                        [
                            "--config",
                            str(config_path),
                            "--output",
                            str(root / "run"),
                            "--manifest",
                            str(manifest),
                            "--seed",
                            "17",
                            "--dry-run",
                        ]
                    ),
                    0,
                )
            summary = json.loads(output.getvalue())
            self.assertEqual((seen, config["seed"], summary["seed"]), ([17], 17, 17))
            self.assertEqual(
                summary["run_name"],
                "go2-depth.g1cmd.smoke.dagger-mixed-uniformnoise-s17-job888888-1",
            )
            self.assertEqual(
                summary["wandb_group"], "go2-depth-dagger-mixed-uniformnoise"
            )

    def test_offline_logger_forwards_identity_and_writes_both_mirrors(self):
        from scaldp.runs.launch_depth_dagger import (
            create_depth_logger,
            resolve_depth_run,
        )

        class Run:
            id = "offline-id"

            def __init__(self):
                self.rows = []

            def log(self, row, step=None):
                self.rows.append((dict(row), step))

            def finish(self):
                pass

        run = Run()
        fake = SimpleNamespace(
            init=lambda **kwargs: (init_args.update(kwargs) or run),
            define_metric=lambda *args, **kwargs: None,
        )
        init_args, config = {}, self.config()
        name, fields = resolve_depth_run(config, 0)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"wandb": fake}),
            patch.dict(
                "os.environ", {"WANDB_MODE": "disabled", "WANDB_PROJECT": "depth-test"}
            ),
        ):
            output = Path(tmp)
            logger = create_depth_logger(output, config, name, fields)
            logger.set_axes(iteration=3, transitions=72)
            logger.log({"dagger/valid_rows": 6}, step=72)
            logger.finish()
            self.assertEqual(init_args["project"], "depth-test")
            self.assertEqual(
                (init_args["name"], init_args["group"], init_args["job_type"]),
                (name, fields["group"], "dagger"),
            )
            self.assertEqual(init_args["tags"], fields["tags"])
            self.assertEqual(
                init_args["config"]["learner_identity"], "routed_depth_dagger"
            )
            self.assertEqual(run.rows[0][1], None)
            self.assertEqual(
                (run.rows[0][0]["iteration"], run.rows[0][0]["transitions"]), (3, 72)
            )
            self.assertEqual(
                json.loads((output / "logging.json").read_text()), config["logging"]
            )
            self.assertEqual(
                json.loads((output / "metrics.jsonl").read_text()), run.rows[0][0]
            )
            self.assertEqual(__import__("os").environ["WANDB_MODE"], "offline")


class DepthDaggerProducerTests(unittest.TestCase):
    def test_cycle_rows_match_finite_contract_and_omit_empty_measurements(self):
        from scaldp.runs.launch_depth_dagger import depth_dagger_training_row

        context = Context(
            families=FAMILIES,
            valid_families=FAMILIES,
            env_keys=("Episode_Reward/progress",),
            episode_history=True,
        )
        collection = {
            "rollout_transitions": 48,
            "dagger/oracle/valid_fraction": 3 / 48,
            "dagger/oracle/invalid_rows": 45,
            "Episode_Reward/progress": 0.5,
            "Train/mean_reward": 8.0,
            "Train/mean_episode_length": 12.0,
            "dagger/oracle/count_stairs": 1,
            "dagger/oracle/count_slopes": 2,
            "dagger/oracle/count_rough": 0,
            "dagger/oracle/count_waves": 0,
            "dagger/oracle/share_stairs": 1 / 3,
            "dagger/oracle/share_slopes": 2 / 3,
            "dagger/oracle/share_rough": 0.0,
            "dagger/oracle/share_waves": 0.0,
            "dagger/teacher/stairs/action_abs_mean": 0.7,
        }
        row = depth_dagger_training_row(
            collection,
            {"valid": 3, "skipped": False, "loss": 0.25},
            iteration=1,
            transitions=48,
            optimizer_steps=1,
            learning_rate=1e-3,
            collection_seconds=2.0,
            learning_seconds=1.0,
        )
        assert_keys(row, "dagger-depth", context=context)
        self.assertAlmostEqual(row["Perf/total_fps"], 16.0)
        self.assertAlmostEqual(
            row["dagger/oracle/share_stairs"] + row["dagger/oracle/share_slopes"], 1.0
        )
        self.assertEqual((row["dagger/mse"], row["dagger/update_skipped"]), (0.25, 0))
        empty = {
            key: value
            for key, value in collection.items()
            if not key.startswith("Train/") and not key.startswith("dagger/teacher/")
        }
        for family in FAMILIES:
            empty[f"dagger/oracle/count_{family}"] = 0
            empty[f"dagger/oracle/share_{family}"] = 0.0
        empty.update(
            {"dagger/oracle/valid_fraction": 0.0, "dagger/oracle/invalid_rows": 48}
        )
        skipped = depth_dagger_training_row(
            empty,
            {"valid": 0, "skipped": True, "loss": None},
            iteration=2,
            transitions=96,
            optimizer_steps=1,
            learning_rate=1e-3,
            collection_seconds=1.0,
            learning_seconds=0.5,
        )
        assert_keys(
            skipped,
            "dagger-depth",
            context=Context(
                families=FAMILIES,
                env_keys=("Episode_Reward/progress",),
                allow_empty=("valid_family",),
            ),
        )
        self.assertNotIn("dagger/mse", skipped)
        self.assertNotIn("Train/mean_reward", skipped)
        self.assertEqual(skipped["dagger/update_skipped"], 1)


class DepthDaggerLifecycleTests(unittest.TestCase):
    def test_checkpoint_clock_and_final_smoke_sidecar_keep_capture_identity(self):
        from scaldp.runs.launch_depth_dagger import (
            DepthDaggerEvalFacade,
            DepthDaggerVideoClock,
            next_checkpoint_transition,
            record_final_smoke,
        )

        self.assertEqual(
            [
                next_checkpoint_transition(step, 50_000_000)
                for step in (0, 49_999_999, 50_000_000)
            ],
            [50_000_000, 50_000_000, 100_000_000],
        )
        runner = SimpleNamespace(
            completed_cycles=4,
            _collecting=True,
            transitions=96,
            storage=SimpleNamespace(step=3),
            env=SimpleNamespace(num_envs=2),
        )
        clock = DepthDaggerVideoClock(runner)
        self.assertEqual((clock.iteration, clock.global_transitions), (5, 104))

        class Student(__import__("torch").nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = __import__("torch").nn.Parameter(
                    __import__("torch").ones(1)
                )

            def forward(self, obs):
                return self.weight.expand(obs.batch_size[0], 12)

        student = Student()
        facade = DepthDaggerEvalFacade(student, [1, 58, 87])
        torch = __import__("torch")
        action = facade.actor.sample(torch.zeros(1, 47 + 58 * 87))
        self.assertEqual(tuple(action.shape), (1, 12))
        self.assertFalse(student.training)
        self.assertFalse(student.weight.requires_grad)
        self.assertFalse(hasattr(facade, "optimizer"))
        with tempfile.TemporaryDirectory() as directory:

            class Logger:
                run_id = "offline-id"

                def __init__(self):
                    self.rows, self.video = [], None

                def set_axes(self, **axes):
                    self.axes = axes

                def log(self, row, **kwargs):
                    self.rows.append(
                        {
                            f"{kwargs.get('prefix')}/{key}": value
                            for key, value in row.items()
                        }
                    )

                def note(self, *_args):
                    pass

                def log_video(self, path, **kwargs):
                    self.video = (path, kwargs)
                    self.assert_sidecar = path.with_suffix(".capture.json").is_file()

            logger, config = (
                Logger(),
                {"task_id": TASK, "contract": {"camera_shape": [1, 58, 87]}},
            )
            with (
                patch(
                    "scaldp.trainers.depth_dagger.DepthDaggerRunner.from_checkpoint",
                    return_value=SimpleNamespace(student=student),
                ),
                patch(
                    "scaldp.media.video.record_deployment_clip",
                    side_effect=lambda _p, _c, _d, path, **_kw: (
                        path.parent.mkdir(parents=True, exist_ok=True),
                        path.write_bytes(b"mp4"),
                    ),
                ),
                patch("scaldp.runs.launch_depth_dagger._require_playable_clip"),
            ):
                result = record_final_smoke(
                    {},
                    config,
                    Path(directory),
                    seed=17,
                    iteration=8,
                    transitions=196_608,
                    device="cpu",
                    logger=logger,
                )
            sidecar = json.loads(result.with_suffix(".capture.json").read_text())
            self.assertEqual(
                (
                    sidecar["variant"],
                    sidecar["iteration"],
                    sidecar["transitions"],
                    sidecar["seed"],
                    sidecar["difficulty"],
                    logger.assert_sidecar,
                ),
                ("final-smoke", 8, 196_608, 17, 0.8, True),
            )
            self.assertEqual(logger.rows[-1]["media/clip_written"], 1)


if __name__ == "__main__":
    unittest.main()
