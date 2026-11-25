"""AZ WP4: the TruDi standalone evaluator's record names its W&B run.

The record gains `evaluation_wandb_run_id` (the eval run opened before the
record is written) and `source_wandb_run_id` (the training run's id from the
checkpoint metadata, null when absent). Under --latency-only no logger opens,
so the field is null with its unavailable reason -- never a guessed id.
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
SCRIPT = ROOT / "scripts/eval_trudi_mjlab.py"
DEPLOYMENT_CLIP_SKIP_REASON = (
    "deployment clip intentionally skipped: KIT offscreen-render SIGABRT (7232412_0)"
)


class _FakeTensor:
    def __init__(self, value: float) -> None:
        self.value = value

    def __sub__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(self.value - other.value)

    def __add__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(self.value + other.value)

    def to(self, _device: str) -> "_FakeTensor":
        return self


class _FakeActor:
    action_b = _FakeTensor(0.1)
    action_c = _FakeTensor(1.0)

    def sample(self, *_args, **_kwargs):
        return _FakeTensor(0.0)

    actor_normalizer = staticmethod(lambda x: x)


def _load_evaluator(root: Path, events: list[str]):
    trudi = types.ModuleType("trudi")
    scaldp = types.ModuleType("scaldp")
    scaldp.__path__ = []
    kit_naming_mod = types.ModuleType("scaldp.runs.naming")
    kit_naming_mod.run_name = lambda task, **kwargs: "eval-stub-name"
    kit_naming_mod.wandb_fields = lambda task, **kwargs: {
        "group": "stub-group",
        "job_type": "eval",
        "tags": [],
    }
    kit_naming_mod.UnknownRobotError = type("UnknownRobotError", (ValueError,), {})
    runs = types.ModuleType("scaldp.runs")
    runs.__path__ = []
    runs.naming = kit_naming_mod
    scaldp.runs = runs
    trudi.runs = runs
    trudi.__path__ = []

    config_mod = types.ModuleType("scaldp.config")
    config_mod.DEFAULT_QUALITATIVE_LEVEL_ROWS = {"low": 0, "middle": 3, "high": 9}
    config_mod.PUBLIC_QUALITATIVE_PROFILES = ()
    config_mod.QUALITATIVE_MEDIA_KEYS = {}

    latency = types.ModuleType("scaldp.training_eval.latency")
    latency.measure_policy_latency = lambda _fn, _device, validate=None: []
    latency.latency_report = lambda latencies, default: {"latency_p95_ms": default}

    def _load_real(name: str, path: str):
        """Load a real stdlib-only trudi module without registering it in
        sys.modules: registration happens only inside the patch.dict context
        while the script executes, so nothing leaks into other tests."""
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    stratified = _load_real(
        "scaldp.training_eval.stratified", "src/scaldp/training_eval/stratified.py"
    )
    telemetry = _load_real("scaldp.runs.telemetry", "src/scaldp/runs/telemetry.py")

    metrics: list[tuple[object, dict[str, object]]] = []
    notes: list[tuple[str, object]] = []

    class FakeLogger:
        run_id = "stub-eval-run"

        def __init__(self, *args, **kwargs):
            del args, kwargs
            events.append("init")

        def log(self, *args, **kwargs):
            metrics.append((args[0], kwargs))

        def set_axes(self, *, iteration, transitions):
            notes.append(
                ("logging_axes", {"iteration": iteration, "transitions": transitions})
            )

        def note(self, key, value):
            notes.append((key, value))

        def log_video(self, *args, **kwargs):
            events.append("log_video")

        def log_qualitative_videos(self, *args, **kwargs):
            del args, kwargs

        def finish(self):
            events.append("finish")

    telemetry.RunLogger = FakeLogger

    mjlab = types.ModuleType("scaldp.envs.mjlab")
    mjlab.EVALUATION_PROFILES = ()
    mjlab.EVALUATION_CONDITION_NAMESPACES = {}

    class FakeEnv:
        def reset(self):
            return _FakeTensor(0.0), None

        def close(self):
            events.append("env-close")

    mjlab.build_mjlab_env = lambda *args, **kwargs: FakeEnv()

    policy_adapters = types.ModuleType("scaldp.training_eval.policy_adapters")
    policy_adapters.sha256 = lambda path: "checkpoint-sha"

    def load_ctrudi_checkpoint(checkpoint, device):
        del checkpoint, device
        payload = {
            "format_version": 3,
            "profile": "canonical_reverse_base",
            "iteration": 11,
            "global_transitions": 777,
            "metadata": {"wandb_run_id": "source-123"},
            "resolved_config": {
                "seed": 0,
                "task_id": "Unitree-G1-Stairs",
                "contract": {
                    "actor_observation_dim": 235,
                    "critic_observation_dim": 300,
                    "action_dim": 29,
                    "control_frequency_hz": 50,
                },
                "evaluation": {
                    "terrain_seed": 0,
                    "command_seed": 0,
                    "sampler": "ode",
                    "episodes": 4,
                },
                "deployment": {"latency_p95_ms": 20.0, "deployment_seed": 5},
                "diffusion": {"deployment_seed": 5},
            },
        }
        trainer = types.SimpleNamespace(
            actor=_FakeActor(),
            actor_normalizer=lambda x: x,
            iteration=0,
            global_transitions=0,
        )
        return trainer, payload

    policy_adapters.load_ctrudi_checkpoint = load_ctrudi_checkpoint

    runner_module = types.ModuleType("scaldp.runs.runner")
    runner_module.CTrudiMjlabRunner = lambda *args, **kwargs: types.SimpleNamespace(
        trainer=None,
        evaluate=lambda episodes: {"episodes": episodes, "return_mean": 1.0},
    )

    video = types.ModuleType("scaldp.media.video")

    def record_deployment_clip(*args, **kwargs):
        del kwargs
        events.append("record_deployment_clip")
        return args[3]

    video.record_deployment_clip = record_deployment_clip
    video.qualitative_clip_filename = lambda *args, **kwargs: "stub.mp4"
    video.record_qualitative_clip = lambda *args, **kwargs: {}
    video.write_qualitative_media_manifest = lambda *args, **kwargs: None

    fake_torch = types.ModuleType("torch")

    class _Generator:
        def __init__(self, device=None):
            del device

        def manual_seed(self, seed):
            del seed
            return self

    fake_torch.Generator = _Generator
    fake_torch.no_grad = lambda: (lambda fn: fn)

    # The real publisher: stdlib-only; it does relative imports, so its exec
    # happens inside the patch.dict context alongside the script's exec.
    eval_publish_spec = importlib.util.spec_from_file_location(
        "scaldp.training_eval.publish", ROOT / "src/scaldp/training_eval/publish.py"
    )
    assert eval_publish_spec is not None and eval_publish_spec.loader is not None
    eval_publish = importlib.util.module_from_spec(eval_publish_spec)
    modules = {
        "torch": fake_torch,
        "trudi": trudi,
        "scaldp": scaldp,
        "scaldp.runs": runs,
        "scaldp.runs.naming": kit_naming_mod,
        "scaldp.config": config_mod,
        "scaldp.training_eval.latency": latency,
        "scaldp.envs.mjlab": mjlab,
        "scaldp.training_eval.policy_adapters": policy_adapters,
        "scaldp.runs.runner": runner_module,
        "scaldp.training_eval.stratified": stratified,
        "scaldp.runs.telemetry": telemetry,
        "scaldp.training_eval.publish": eval_publish,
        "scaldp.media.video": video,
    }
    modules.update(
        {
            "trudi.runs": modules["scaldp.runs"],
            "trudi.runs.naming": modules["scaldp.runs.naming"],
            "trudi.config": modules["scaldp.config"],
            "trudi.evaluation.latency": modules["scaldp.training_eval.latency"],
            "trudi.evaluation.policy_adapters": modules[
                "scaldp.training_eval.policy_adapters"
            ],
            "trudi.runs.runner": modules["scaldp.runs.runner"],
            "trudi.evaluation.stratified": modules["scaldp.training_eval.stratified"],
            "trudi.runs.telemetry": modules["scaldp.runs.telemetry"],
            "trudi.evaluation.publish": modules["scaldp.training_eval.publish"],
            "trudi.media.video": modules["scaldp.media.video"],
        }
    )
    name = "_eval_trudi_mjlab_record_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec and spec.loader
    module = types.ModuleType(name)
    module.__file__ = str(SCRIPT)
    with patch.dict(sys.modules, modules):
        eval_publish_spec.loader.exec_module(eval_publish)
        spec.loader.exec_module(module)
    module.REPO_ROOT = root
    module._test_modules = modules
    module._test_metrics = metrics
    module._test_notes = notes
    return module


class EvalTrudiRecordFieldTests(unittest.TestCase):
    def _run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model_final.pt"
            checkpoint.write_bytes(b"checkpoint")
            events: list[str] = []
            module = _load_evaluator(root, events)
            output = root / "eval" / "record.json"
            argv = [
                "eval_trudi_mjlab.py",
                "Unitree-G1-Stairs",
                "--checkpoint",
                str(checkpoint),
                "--episodes",
                "1",
                "--latency-only",
                "--output",
                str(output),
            ]
            with patch.dict(sys.modules, module._test_modules):
                with (
                    patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    module.main()
            record = json.loads(output.read_text(encoding="utf-8"))
            return events, record

    def test_latency_only_record_carries_null_ids_with_reasons(self):
        events, record = self._run()
        self.assertNotIn("init", events)
        self.assertIsNone(record["evaluation_wandb_run_id"])
        self.assertIn("evaluation_wandb_run_id_unavailable_reason", record)
        # The training run this checkpoint came from, from the payload metadata.
        self.assertEqual(record["source_wandb_run_id"], "source-123")
        self.assertEqual(record["policy"], "ctrudi")

    def test_provenance_json_lands_beside_the_record(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model_final.pt"
            checkpoint.write_bytes(b"checkpoint")
            module = _load_evaluator(root, [])
            output = root / "eval" / "record.json"
            argv = [
                "eval_trudi_mjlab.py",
                "Unitree-G1-Stairs",
                "--checkpoint",
                str(checkpoint),
                "--episodes",
                "1",
                "--latency-only",
                "--output",
                str(output),
            ]
            with patch.dict(sys.modules, module._test_modules):
                with (
                    patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    module.main()
            provenance = json.loads(
                (root / "eval" / "provenance.json").read_text(encoding="utf-8")
            )
        self.assertEqual(provenance["entry_point"], "eval_trudi_mjlab.py")
        self.assertIsNone(provenance["source_commit"])

    def test_phase_markers_bracket_wandb_teardown_path_when_enabled(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model_final.pt"
            checkpoint.write_bytes(b"checkpoint")
            events: list[str] = []
            module = _load_evaluator(root, events)
            module.publish_evaluation_report = lambda *args, **kwargs: events.append(
                "publish"
            )
            output = root / "eval" / "record.json"
            argv = [
                "eval_trudi_mjlab.py",
                "Unitree-G1-Stairs",
                "--checkpoint",
                str(checkpoint),
                "--episodes",
                "1",
                "--wandb",
                "--output",
                str(output),
            ]
            stderr = io.StringIO()
            with patch.dict(sys.modules, module._test_modules):
                with patch.dict("os.environ", {"SCALDP_EVAL_PHASE_MARKERS": "1"}):
                    with (
                        patch.object(sys, "argv", argv),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        with contextlib.redirect_stderr(stderr):
                            module.main()

        markers = [
            line
            for line in stderr.getvalue().splitlines()
            if line.startswith("[eval-phase]")
        ]
        expected = [
            "[eval-phase] publish_evaluation_report:start",
            "[eval-phase] publish_evaluation_report:end",
            "[eval-phase] record_deployment_clip:start",
            "[eval-phase] record_deployment_clip:end",
            "[eval-phase] log_video:start",
            "[eval-phase] log_video:end",
            "[eval-phase] eval_logger.finish:start",
            "[eval-phase] eval_logger.finish:end",
            "[eval-phase] main:end",
        ]
        offsets = [markers.index(marker) for marker in expected]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn("publish", events)
        self.assertIn("record_deployment_clip", events)
        self.assertIn("log_video", events)
        self.assertIn(
            ("logging_axes", {"iteration": 11, "transitions": 777}), module._test_notes
        )
        self.assertEqual(
            module._test_metrics,
            [
                (
                    {"clip_attempts": 1, "clip_written": 1, "clip_failed": 0},
                    {"prefix": "media", "step": 777},
                )
            ],
        )

    def test_skip_deployment_clip_publishes_metrics_and_records_failed_media(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model_final.pt"
            checkpoint.write_bytes(b"checkpoint")
            events: list[str] = []
            module = _load_evaluator(root, events)
            module.publish_evaluation_report = lambda *args, **kwargs: events.append(
                "publish"
            )

            def renderer_must_not_run(*args, **kwargs):
                raise AssertionError("deployment clip renderer must be skipped")

            module._test_modules[
                "trudi.media.video"
            ].record_deployment_clip = renderer_must_not_run
            output = root / "eval" / "record.json"
            argv = [
                "eval_trudi_mjlab.py",
                "Unitree-G1-Stairs",
                "--checkpoint",
                str(checkpoint),
                "--episodes",
                "1",
                "--wandb",
                "--skip-deployment-clip",
                "--output",
                str(output),
            ]
            stderr = io.StringIO()
            with patch.dict(sys.modules, module._test_modules):
                with patch.dict("os.environ", {"SCALDP_EVAL_PHASE_MARKERS": "1"}):
                    with (
                        patch.object(sys, "argv", argv),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        with contextlib.redirect_stderr(stderr):
                            module.main()

        self.assertIn("publish", events)
        self.assertNotIn("record_deployment_clip", events)
        self.assertNotIn("log_video", events)
        self.assertEqual(events[-1], "finish")
        self.assertEqual(
            module._test_metrics,
            [
                (
                    {"clip_attempts": 1, "clip_written": 0, "clip_failed": 1},
                    {"prefix": "media", "step": 777},
                )
            ],
        )
        self.assertIn(
            (
                "media_clip_last_error",
                {"step": 777, "error": DEPLOYMENT_CLIP_SKIP_REASON},
            ),
            module._test_notes,
        )
        self.assertIn("[eval-phase] main:end", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
