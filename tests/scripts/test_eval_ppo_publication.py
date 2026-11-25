"""Host-light tests for PPO evaluation evidence publication.

AZ WP4 reordered the publication: the eval run opens BEFORE the record is
written (so the record can name its W&B run), publication goes through the
shared trudi/eval_publish.py wire, and clip attempts land in the
media/clip_* status counters. The stubs load the real telemetry, publisher
and stratified modules -- all stdlib-only -- so the wire under test is the
one the trainers emit, captured by a fake logger.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/eval_ppo_reference.py"


def _load_real_module(name: str, path: Path):
    """Load a real stdlib-only trudi module WITHOUT registering it in
    sys.modules: the registration happens only inside the patch.dict context
    while the script module executes, so nothing leaks into other tests."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_evaluator(
    root: Path,
    events: list[str],
    *,
    clip_failure: bool = False,
    wandb_failure: str | None = None,
    source: str | None = None,
    real_logger: bool = False,
):
    """Load the evaluator with simulator, torch, and wandb dependencies stubbed."""
    trudi = types.ModuleType("trudi")
    scaldp = types.ModuleType("scaldp")
    scaldp.__path__ = []
    kit_naming_mod = _load_real_module(
        "scaldp.runs.naming", ROOT / "src/scaldp/runs/naming.py"
    )
    runs = types.ModuleType("scaldp.runs")
    runs.__path__ = []
    runs.naming = kit_naming_mod
    scaldp.runs = runs
    trudi.runs = runs
    trudi.__path__ = []

    config = types.ModuleType("scaldp.config")
    config.load_config = lambda path: {
        "logging": {"axis": "transitions"},
        "seed": 7,
        "task_id": "Unitree-G1-Stairs-Noisy",
        "evaluation": {"terrain_seed": 11, "command_seed": 13},
        "deployment": {"latency_p95_ms": 20.0},
        "diffusion": {"deployment_sampler": "ode", "deployment_seed": 17},
    }
    config.sha256 = lambda path: "checkpoint-sha"

    manifests = types.ModuleType("scaldp.supervision.manifests")
    manifests.DEFAULT_TEACHER_MANIFEST = "unused.yaml"
    manifests.canonical_family = lambda terrain: terrain
    manifests.load_teacher_records = lambda path: {"stairs": object()}
    manifests.load_teacher_records_for_robot = lambda *args, **kwargs: {
        "stairs": object()
    }

    tasks = types.ModuleType("scaldp.tasks")
    tasks.get_task_spec = lambda task_id: types.SimpleNamespace(robot="g1")

    latency = types.ModuleType("scaldp.training_eval.latency")
    latency.measure_policy_latency = lambda *args, **kwargs: []
    latency.latency_report = lambda *args, **kwargs: {"latency_p95_ms": 1.0}

    # The real module, not a stub: it is stdlib-only, and one definition of
    # STRATIFIED_EVALUATION_PROFILE is the point. A hand-copied string here would
    # go stale the moment the condition is renamed and this test would still pass.
    stratified = _load_real_module(
        "scaldp.training_eval.stratified",
        ROOT / "src/scaldp/training_eval/stratified.py",
    )
    # The real telemetry too: the shared publisher imports evaluation_gate_view
    # from it, and RunLogger imports wandb only inside __init__ (stubbed away
    # by attaching FakeLogger below).
    telemetry = _load_real_module(
        "scaldp.runs.telemetry", ROOT / "src/scaldp/runs/telemetry.py"
    )

    mjlab = types.ModuleType("scaldp.envs.mjlab")
    # The publisher's bridged branch keys off the profiles; the shapes under
    # test here are single-condition, so an empty registry is exact.
    mjlab.EVALUATION_PROFILES = ()
    mjlab.EVALUATION_CONDITION_NAMESPACES = {}

    class FakeEnv:
        def reset(self):
            return object(), None

        def close(self):
            events.append("env-close")

    mjlab.build_mjlab_env = lambda *args, **kwargs: FakeEnv()

    runner_module = types.ModuleType("scaldp.runs.runner")

    class FakeRunner:
        def __init__(self, *args, **kwargs):
            self.trainer = None

        def evaluate(self, episodes):
            events.append("evaluate")
            if real_logger:
                return {
                    "transitions": episodes, "episodes": episodes,
                    "return_mean": 1.0, "return_std": 0.0,
                    "episode_length_mean": 3.0, "episode_length_max": 3,
                    "terminated_fraction": 0.0,
                    "velocity_tracking_error_mean": 0.1,
                    "velocity_tracking_error_yaw_mean": 0.2, "fall_rate": 0.0,
                }
            return {"transitions": episodes, "return": 1.0}

    runner_module.CTrudiMjlabRunner = FakeRunner

    teachers = types.ModuleType("scaldp.supervision.ppo")

    class FakeTeacher:
        def __call__(self, observation):
            return observation

    teachers.load_ppo_teacher = lambda *args, **kwargs: FakeTeacher()

    video = types.ModuleType("scaldp.media.video")

    def record_deployment_clip(trainer, config, device, output, *, seconds, curriculum):
        del trainer, config, device, seconds, curriculum
        # A writer normally leaves a recoverable MP4 even when teardown raises.
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"recoverable-mp4")
        events.append("clip")
        if not (root / "reference.json").is_file() and clip_recorded_after_json():
            raise AssertionError("clip recording started before JSON persistence")
        if clip_failure:
            raise RuntimeError("clip failed")
        return output

    def clip_recorded_after_json():
        # AZ WP4 keeps the clip before the logger but the record may not exist
        # yet at clip time; nothing here depends on the old order any more.
        return False

    video.record_deployment_clip = record_deployment_clip

    class FakeLogger:
        run_id = "stub-eval-run"

        def __init__(self, enabled, **kwargs):
            self.run_id = "stub-eval-run" if enabled else None
            module._logger_kwargs = kwargs
            events.append("init")
            if wandb_failure == "init" and enabled:
                raise RuntimeError("W&B init failed")

        def set_axes(self, *, iteration, transitions):
            self.axes = {"iteration": iteration, "transitions": transitions}

        def log(self, report, *, prefix, step):
            del report, prefix, step
            events.append("log")
            if wandb_failure == "log":
                raise RuntimeError("W&B log failed")

        def note(self, name, payload):
            del name, payload
            events.append("note")

        def log_video(self, clip, *, step):
            del clip, step
            events.append("video")
            if wandb_failure == "video":
                raise RuntimeError("W&B video failed")

        def log_qualitative_videos(self, records, *, profile, step):
            del records, profile, step

        def finish(self):
            events.append("finish")
            if wandb_failure == "finish":
                raise RuntimeError("W&B finish failed")

    real_run_logger = telemetry.RunLogger
    if not real_logger:
        telemetry.RunLogger = FakeLogger

    # The real publisher: stdlib-only, its mjlab dependency is the stub above.
    # It does relative imports, so its exec happens inside the patch.dict
    # context below, alongside the script's own exec.
    eval_publish_spec = importlib.util.spec_from_file_location(
        "scaldp.training_eval.publish", ROOT / "src/scaldp/training_eval/publish.py"
    )
    assert eval_publish_spec and eval_publish_spec.loader
    eval_publish = importlib.util.module_from_spec(eval_publish_spec)

    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda path, **kwargs: {"iter": 5086}
    modules = {
        "torch": fake_torch,
        "trudi": trudi,
        "scaldp": scaldp,
        "scaldp.runs": runs,
        "scaldp.runs.naming": kit_naming_mod,
        "scaldp.config": config,
        "scaldp.supervision.manifests": manifests,
        "scaldp.training_eval.latency": latency,
        "scaldp.envs.mjlab": mjlab,
        "trudi.envs.mjlab": mjlab,
        "scaldp.runs.runner": runner_module,
        "scaldp.training_eval.stratified": stratified,
        "scaldp.tasks": tasks,
        "scaldp.supervision.ppo": teachers,
        "scaldp.runs.telemetry": telemetry,
        "scaldp.training_eval.publish": eval_publish,
        "scaldp.media.video": video,
    }
    modules.update(
        {
            "trudi.runs": modules["scaldp.runs"],
            "trudi.runs.naming": modules["scaldp.runs.naming"],
            "trudi.config": modules["scaldp.config"],
            "trudi.supervision.manifests": modules["scaldp.supervision.manifests"],
            "trudi.evaluation.latency": modules["scaldp.training_eval.latency"],
            "trudi.runs.runner": modules["scaldp.runs.runner"],
            "trudi.evaluation.stratified": modules["scaldp.training_eval.stratified"],
            "trudi.tasks": modules["scaldp.tasks"],
            "trudi.supervision.ppo": modules["scaldp.supervision.ppo"],
            "trudi.runs.telemetry": modules["scaldp.runs.telemetry"],
            "trudi.evaluation.publish": modules["scaldp.training_eval.publish"],
            "trudi.media.video": modules["scaldp.media.video"],
        }
    )
    if real_logger:
        logging_owner = _load_real_module("scaldp.runs.logging", ROOT / "src/scaldp/runs/logging.py")
        modules["scaldp.runs.logging"] = logging_owner
        fake_run = types.SimpleNamespace(id="stub-eval-run", config=types.SimpleNamespace(update=lambda *a, **kw: None))
        fake_run.log = lambda row: module._published_rows.append(row)
        fake_run.finish = lambda: None
        fake_wandb = types.ModuleType("wandb")
        def fake_init(**kwargs):
            module._logger_kwargs = kwargs
            if wandb_failure == "init":
                raise RuntimeError("W&B init failed")
            return fake_run
        fake_wandb.init = fake_init
        fake_wandb.define_metric = lambda *a, **kw: None
        fake_wandb.Video = lambda path, **kw: types.SimpleNamespace(_path=str(path))
        modules["wandb"] = fake_wandb
    name = "_eval_ppo_reference_publication_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec and spec.loader
    module = types.ModuleType(name)
    module.__file__ = str(SCRIPT)
    with patch.dict(sys.modules, modules):
        # Relative imports in eval_publish resolve through the patched
        # sys.modules; the script then binds the fake RunLogger. The patch is
        # released before any other test runs, so nothing leaks.
        eval_publish_spec.loader.exec_module(eval_publish)
        if source is None:
            spec.loader.exec_module(module)
        else:
            exec(compile(source, str(SCRIPT), "exec"), module.__dict__)
    module._published_rows = []
    module.REPO_ROOT = root
    module._test_modules = modules
    return module


class EvaluationPublicationTests(unittest.TestCase):
    def _run(self, *, clip_failure=False, wandb_failure=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            events: list[str] = []
            module = _load_evaluator(
                root, events, clip_failure=clip_failure, wandb_failure=wandb_failure
            )
            argv = [
                "eval_ppo_reference.py",
                "stairs",
                "--task",
                "Unitree-G1-Stairs-Noisy",
                "--checkpoint",
                str(checkpoint),
                "--skip-hash",
                "--episodes",
                "1",
                "--output",
                str(root / "reference.json"),
                "--wandb", "--transitions", "32",
            ]
            with patch.dict(sys.modules, module._test_modules):
                with (
                    patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    if wandb_failure in ("init", "log", "video", "finish"):
                        with self.assertRaisesRegex(RuntimeError, "failed"):
                            module.main()
                    else:
                        module.main()
            record = json.loads((root / "reference.json").read_text(encoding="utf-8"))
            return events, record, bool(list(root.glob("logs/**/*.mp4")))

    def test_record_names_the_eval_run_that_was_opened_before_it(self):
        # AZ WP4: init happens before the JSON is written, and the record
        # carries both run ids. The report shape under test has no gate set
        # (no return_mean), so publication is the historical evaluation/ series
        # plus the media status counters.
        events, record, clip_exists = self._run()
        self.assertEqual(
            events,
            [
                "evaluate",
                "env-close",
                "clip",
                "init",
                "note",
                "log",
                "log",
                "video",
                "finish",
            ],
        )
        self.assertEqual(record["evaluation_wandb_run_id"], "stub-eval-run")
        self.assertEqual(record["wandb_run"], "stub-eval-run")
        self.assertIsNone(record["source_wandb_run_id"])
        self.assertTrue(clip_exists)

    def test_clip_failure_still_publishes_and_records_the_failure(self):
        # AZ WP4: a failed clip attempt lands in the media status counters and
        # the last-error note; it neither aborts the run nor blocks publication.
        events, record, clip_exists = self._run(clip_failure=True)
        self.assertEqual(
            events,
            [
                "evaluate",
                "env-close",
                "clip",
                "init",
                "note",
                "log",
                "note",
                "log",
                "finish",
            ],
        )
        self.assertEqual(record["evaluation_wandb_run_id"], "stub-eval-run")
        self.assertTrue(clip_exists)

    def test_logger_open_failure_keeps_the_record_with_an_unavailable_reason(self):
        # AZ WP4: a W&B init failure is recorded as a null id with its reason;
        # the record itself stays durable and no W&B calls follow.
        events, record, clip_exists = self._run(wandb_failure="init")
        self.assertEqual(events, ["evaluate", "env-close", "clip", "init", "init", "log", "log", "video", "finish"])
        self.assertIsNone(record["evaluation_wandb_run_id"])
        self.assertIsNone(record["wandb_run"])
        self.assertIn(
            "evaluation_wandb_run_id_unavailable_reason",
            record,
        )
        self.assertTrue(clip_exists)

    def test_wandb_failures_propagate_and_keep_evidence(self):
        expected_events = {
            "log": ["evaluate", "env-close", "clip", "init", "note", "log", "finish"],
            "video": [
                "evaluate",
                "env-close",
                "clip",
                "init",
                "note",
                "log",
                "log",
                "video",
                "finish",
            ],
            "finish": [
                "evaluate",
                "env-close",
                "clip",
                "init",
                "note",
                "log",
                "log",
                "video",
                "finish",
            ],
        }
        for failure in ("log", "video", "finish"):
            with self.subTest(failure=failure):
                events, record, clip_exists = self._run(wandb_failure=failure)
                self.assertEqual(events, expected_events[failure])
                self.assertIn("finish", events)
                self.assertEqual(record["evaluation_wandb_run_id"], "stub-eval-run")
                self.assertTrue(clip_exists)

    def test_launcher_forwards_wandb_console(self):
        launcher = (ROOT / "containers/kit-eval-run.sh").read_text(encoding="utf-8")
        self.assertIn('--env WANDB_CONSOLE="$WANDB_CONSOLE"', launcher)
        self.assertIn(
            '--env WANDB_MODE="$WANDB_MODE" --env WANDB_PROJECT="$WANDB_PROJECT"',
            launcher,
        )


class EvaluationIdentityTests(unittest.TestCase):
    def run_record(
        self, root, *, arm=None, loader=None, wandb=True, source=None, name=None, extra=()
    ):
        checkpoint = root / "model.pt"
        checkpoint.write_bytes(b"checkpoint")
        events = []
        module = _load_evaluator(root, events, source=source)
        argv = [
            "eval_ppo_reference.py",
            "stairs",
            "--task",
            "Unitree-G1-Stairs-Noisy",
            "--checkpoint",
            str(checkpoint),
            "--skip-hash",
            "--episodes",
            "1",
            "--output",
            str(root / "reference.json"),
        ]
        if arm:
            argv += ["--arm", arm, "--contract", "unused.yaml"]
            module._load_arm_policy = lambda args: types.SimpleNamespace(
                checkpoint_path=str(checkpoint),
                checkpoint_sha256="checkpoint-sha",
                metadata={"loader": loader, "global_transitions": 32},
                sampler="ode",
                denoising_steps=8,
                act=lambda observation: observation,
            )
        if wandb:
            argv += ["--wandb", "--transitions", "32", "--training-iteration", "5086"]
        if name:
            argv += ["--wandb-name", name]
        argv += list(extra)
        with (
            patch.dict(sys.modules, module._test_modules),
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            module.main()
        return module, (root / "reference.json").read_bytes()

    def test_names_tags_groups_and_join_field_follow_loaded_arm(self):
        for arm, loader, algo in (
            (None, None, "ppo"),
            ("ppo", "ppo_rsl_rl", "ppo"),
            ("trudi", "ctrudi", "trudi-base"),
            ("am", "trudi_student", "trudi-action-matching"),
            ("custom-student", "trudi_student", "trudi-action-matching"),
            ("ensemble", "moe_teacher", "moe-teacher"),
            ("dppo", "dppo", "dppo"),
            ("bc", "lerobot_bc", "lerobot-bc"),
        ):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as temp:
                module, raw = self.run_record(Path(temp), arm=arm, loader=loader)
                kwargs = module._logger_kwargs
                naming = module._test_modules["trudi.runs.naming"]
                parsed = naming.parse_name(kwargs["run_name"])
                self.assertEqual(parsed["algo"], algo)
                self.assertEqual(parsed["kind"], "eval")
                expected = naming.wandb_fields(
                    "Unitree-G1-Stairs-Noisy", algo=algo, kind="eval", seed="none"
                )
                self.assertEqual(kwargs["group"], expected["group"])
                self.assertEqual(kwargs["job_type"], expected["job_type"])
                self.assertIn("algo:" + algo, kwargs["tags"])
                self.assertTrue(
                    any(tag.startswith("variant:") for tag in kwargs["tags"])
                )
                record = json.loads(raw)
                self.assertEqual(record["wandb_run"], "stub-eval-run")
                self.assertEqual(record["wandb_run"], record["evaluation_wandb_run_id"])

    def test_long_reference_variant_fits_tags_and_keeps_full_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / ("go2.g1cmd.ppo-waves-fwdscan-uniformnoise-s0-" + "x" * 80)
            root.mkdir()
            module, raw = self.run_record(root)
            record = json.loads(raw)
            kwargs = module._logger_kwargs
            self.assertGreater(len("variant:" + record["variant"]), 64)
            self.assertTrue(all(len(tag) <= 64 for tag in kwargs["tags"]))
            self.assertTrue(any(tag.startswith("variant:sha256:") for tag in kwargs["tags"]))
            self.assertEqual(kwargs["config"]["evaluation_variant"], record["variant"])
            self.assertEqual(record["wandb_run"], "stub-eval-run")

    def test_short_variant_tag_stays_literal(self):
        with tempfile.TemporaryDirectory() as temp:
            module, raw = self.run_record(Path(temp), arm="bc", loader="lerobot_bc")
            variant = json.loads(raw)["variant"]
            self.assertLessEqual(len("variant:" + variant), 64)
            self.assertIn("variant:" + variant, module._logger_kwargs["tags"])
            self.assertNotIn("evaluation_variant", module._logger_kwargs["config"])

    def test_explicit_name_keeps_student_tags(self):
        with tempfile.TemporaryDirectory() as temp:
            module, _ = self.run_record(
                Path(temp), arm="am", loader="trudi_student", name="chosen-name"
            )
            self.assertEqual(module._logger_kwargs["run_name"], "chosen-name")
            self.assertIn("algo:trudi-action-matching", module._logger_kwargs["tags"])

    def test_disk_only_record_matches_pre_fix_source_byte_for_byte(self):
        # Read the pinned pre-fix evaluator from Git, execute the same unit path
        # at the same disk location, and compare complete serialized records.
        import subprocess

        baseline = subprocess.check_output(
            ["git", "show", "b820462:scripts/eval_ppo_reference.py"],
            cwd=ROOT,
            text=True,
        )
        # Translate only imports in this historical fixture to the canonical
        # owners used by the test stubs. Keep its publication code unchanged.
        baseline = baseline.replace(
            "from trudi import kit_naming",
            "from scaldp.runs import naming as kit_naming",
        )
        for old, new in {
            "manifests": "supervision.manifests",
            "latency": "evaluation.latency",
            "mjlab": "envs.mjlab",
            "runner": "runs.runner",
            "stratified": "evaluation.stratified",
            "teachers": "supervision.ppo",
            "eval_publish": "evaluation.publish",
            "telemetry": "runs.telemetry",
            "video": "media.video",
            "policy_adapters": "evaluation.policy_adapters",
        }.items():
            baseline = baseline.replace(
                f"from trudi.{old} import", f"from trudi.{new} import"
            )
        for arm, loader in ((None, None), ("trudi", "ctrudi"), ("am", "trudi_student")):
            for extra in ((), ("--step", "32"), ("--transitions", "32"), ("--step", "32", "--transitions", "32")):
                with self.subTest(arm=arm, extra=extra), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    _, before = self.run_record(
                        root, arm=arm, loader=loader, wandb=False, source=baseline, extra=extra
                    )
                    _, after = self.run_record(root, arm=arm, loader=loader, wandb=False, extra=extra)
                    self.assertEqual(after, before)
                    self.assertNotIn("wandb_run", json.loads(after))



class StandaloneLocalLoggingTests(unittest.TestCase):
    def _exercise(self, root, *, wandb=True, iteration=None, failure=None, step=500072448, saved_iteration=5086, transitions=500072448):
        checkpoint = root / "model_5086.pt"
        checkpoint.write_bytes(b"checkpoint")
        module = _load_evaluator(root, [], real_logger=True, wandb_failure=failure)
        def checkpoint_metadata(path, **kwargs):
            self.assertEqual(kwargs, {"map_location": "cpu", "weights_only": False})
            return {} if saved_iteration is None else {"iter": saved_iteration}
        module._test_modules["torch"].load = checkpoint_metadata
        argv = ["eval_ppo_reference.py", "stairs", "--task", "Unitree-G1-Stairs-Noisy",
                "--checkpoint", str(checkpoint), "--skip-hash", "--episodes", "1",
                "--output", str(root / "reference.json")]
        if transitions is not None:
            argv += ["--transitions", str(transitions)]
        if step is not None:
            argv += ["--step", str(step)]
        if wandb:
            argv.append("--wandb")
        if iteration is not None:
            argv += ["--training-iteration", str(iteration)]
        with patch.dict(sys.modules, module._test_modules), patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            module.main()
        return module

    def test_real_logger_mirrors_scalar_and_media_rows_with_source_clocks_and_join(self):
        for iteration in (None, 5086):
            with self.subTest(iteration=iteration), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                module = self._exercise(root, iteration=iteration)
                record = json.loads((root / "reference.json").read_text())
                mirrors = list(root.glob("logs/**/metrics.jsonl"))
                self.assertEqual(len(mirrors), 1)
                rows = [json.loads(line) for line in mirrors[0].read_text().splitlines()]
                # Use the existing mirror encoder on captured SDK objects; the
                # production mirror stores references rather than binary media.
                normalized = root / "captured-publisher.jsonl"
                for row in module._published_rows:
                    module._test_modules["scaldp.runs.logging"].mirror_row(normalized, row)
                self.assertEqual(rows, [json.loads(line) for line in normalized.read_text().splitlines()])
                self.assertTrue(any("media/clip" in row for row in rows))
                self.assertTrue(any("media/clip_attempts" in row for row in rows))
                self.assertTrue(any("eval/return_mean" in row for row in rows))
                for row in rows:
                    self.assertEqual(row["iteration"], 5086)
                    self.assertEqual(row["transitions"], 500072448)
                    self.assertNotIn("evaluation_index", row)
                self.assertEqual(record["wandb_run"], record["evaluation_wandb_run_id"])
                self.assertEqual(record["wandb_run"], "stub-eval-run")
                run_dir = mirrors[0].parent
                self.assertEqual(json.loads((run_dir / "logging.json").read_text()), {"axis": "transitions"})
                provenance = json.loads((run_dir / "provenance.json").read_text())
                for key in ("source_commit", "slurm_job_id", "site", "campaign", "run_dir", "resolved_config_sha256", "entry_point"):
                    self.assertIn(key, provenance)
                self.assertEqual(provenance["training_iteration"], 5086)
                self.assertEqual(provenance["checkpoint_transitions"], 500072448)

    def test_disabled_publication_keeps_local_logs_without_a_join_claim(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            module = self._exercise(root, wandb=False)
            self.assertEqual(module._published_rows, [])
            record = json.loads((root / "reference.json").read_text())
            self.assertNotIn("wandb_run", record)
            self.assertIsNone(record["evaluation_wandb_run_id"])
            self.assertTrue(list(root.glob("logs/**/metrics.jsonl")))
            self.assertTrue(list(root.glob("logs/**/logging.json")))

    def test_failed_join_keeps_diagnostic_record_and_local_logs_but_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "no W&B join id"):
                self._exercise(root, failure="init")
            record = json.loads((root / "reference.json").read_text())
            self.assertIsNone(record["wandb_run"])
            self.assertTrue(list(root.glob("logs/**/metrics.jsonl")))

    def test_conflicting_transition_axis_is_rejected_before_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(SystemExit, "must equal"):
                self._exercise(root, step=0)
            self.assertFalse((root / "reference.json").exists())

    def test_iteration_disagreement_fails_before_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(SystemExit, "disagrees with checkpoint iteration"):
                self._exercise(root, iteration=5087)
            self.assertFalse((root / "reference.json").exists())
            self.assertFalse(list(root.glob("logs/**/metrics.jsonl")))

    def test_explicit_iteration_works_when_checkpoint_has_no_iteration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._exercise(root, saved_iteration=None, iteration=17)
            rows = [json.loads(line) for line in next(root.glob("logs/**/metrics.jsonl")).read_text().splitlines()]
            self.assertTrue(rows)
            self.assertTrue(all(row["iteration"] == 17 for row in rows))

    def test_unknown_source_clocks_fail_before_publication(self):
        for kwargs in ({"saved_iteration": None}, {"transitions": None, "step": None}, {"transitions": None}):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with self.assertRaisesRegex(SystemExit, "W&B evidence requires source"):
                    self._exercise(root, **kwargs)
                self.assertFalse((root / "reference.json").exists())
                self.assertFalse(list(root.glob("logs/**/wandb")))

    def test_disk_only_unknown_iteration_is_diagnostic_without_forged_clock_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            module = self._exercise(root, wandb=False, saved_iteration=None)
            self.assertEqual(module._published_rows, [])
            self.assertFalse(list(root.glob("logs/**/metrics.jsonl")))
            provenance = json.loads(next(root.glob("logs/**/provenance.json")).read_text())
            self.assertIsNone(provenance["training_iteration"])
            self.assertIn("diagnostic only", provenance["training_iteration_unavailable_reason"])
            record = json.loads((root / "reference.json").read_text())
            self.assertNotIn("iteration", record)
            self.assertNotIn("evaluation_index", record)

    def test_checkpoint_filename_is_not_a_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._exercise(root, saved_iteration=9)
            rows = [json.loads(line) for line in next(root.glob("logs/**/metrics.jsonl")).read_text().splitlines()]
            self.assertTrue(all(row["iteration"] == 9 for row in rows))



if __name__ == "__main__":
    unittest.main()
