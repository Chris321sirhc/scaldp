from __future__ import annotations

import ast
import shutil
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("PyTorch tests run in the sim image") from error

from tests._crash_support import expected_abort_child_argv
from scaldp.supervision.action_matching_config import (
    ACTION_MATCHING_MODE,
    ACTION_MATCHING_OBJECTIVE,
    action_contract_digest,
    load_action_matching_config,
    shaping_contract,
    shaping_contract_digest,
    validate_shaping_contract,
)
from scaldp.trainers.action_matching import (
    ActionMatchingTrainer,
)
from scaldp.checkpoints.action_matching import (
    action_matching_metadata,
)
from scaldp.rewards.action_matching import (
    action_matching_reward,
    normalized_action_distance,
)
from scaldp.actions.projection import (
    project_teacher_mean,
    resolve_action_contract,
)
from scaldp.actions.bounds import g1_bounds, resolve_action_bounds
from scaldp.runs.action_matching_runner import ActionMatchingMjlabRunner
from scaldp.training_eval.common import select_modal_terrain_tile
from scaldp.checkpoints.io import (
    save_checkpoint,
)
from scaldp.training_eval.policy_adapters import load_policy
from scaldp.supervision.ppo import FrozenPpoTeacher
from scaldp.media.video import (
    apply_clean_clip_disturbances,
    record_action_matching_clip,
)
from scaldp.runs.launch_action_matching import (
    apply_runtime_config_overrides,
    checkpoint_wandb_run_id,
)
import scripts.record_trudi_action_matching_clip as clip_worker


ROOT = Path(__file__).resolve().parents[2]


class ActionMatchingMathTests(unittest.TestCase):
    def test_projection_and_distance_are_bounded(self) -> None:
        raw = torch.full((3, 29), 4.0)
        action = torch.full((3, 29), -1.0)
        self.assertTrue(torch.equal(project_teacher_mean(raw), torch.ones_like(raw)))
        distance = normalized_action_distance(action, raw)
        self.assertTrue(torch.equal(distance, torch.ones(3)))
        identity = normalized_action_distance(action, action)
        self.assertTrue(torch.equal(identity, torch.zeros(3)))
        self.assertTrue(bool(((distance >= 0.0) & (distance <= 1.0)).all()))

    def test_invalid_labels_preserve_task_reward(self) -> None:
        task = torch.tensor([1.0, -2.0, 3.0])
        action = torch.zeros(3, 29)
        teacher = torch.full((3, 29), 2.0)
        shaped = action_matching_reward(
            task, action, teacher, torch.tensor([True, False, True])
        )
        self.assertTrue(torch.equal(shaped[1], task[1]))
        self.assertNotEqual(float(shaped[0]), float(task[0]))

    def test_nonfinite_and_out_of_support_values_fail_closed(self) -> None:
        with self.assertRaises(FloatingPointError):
            normalized_action_distance(
                torch.full((1, 29), float("nan")), torch.zeros(1, 29)
            )
        with self.assertRaises(ValueError):
            normalized_action_distance(torch.full((1, 29), 1.1), torch.zeros(1, 29))


class ActionMatchingContractTests(unittest.TestCase):
    def test_teacher_normalizer_is_independent_from_student_normalizer(self) -> None:
        teacher = FrozenPpoTeacher(285, 29, [4], torch.nn.ELU)
        teacher.obs_normalizer._mean.fill_(3.0)
        teacher.obs_normalizer._std.fill_(2.0)
        observation = torch.full((1, 285), 3.0)
        # The teacher receives raw observations and applies its frozen statistics; a
        # separately constructed student normalizer must not be reused for this call.
        with torch.no_grad():
            expected = teacher.mlp(teacher.obs_normalizer(observation))
            actual = teacher(observation)
        self.assertTrue(torch.equal(actual, expected))

    def _manager(self, scale, offset=0.0, declared_dim=29):
        if isinstance(offset, (int, float)):
            offset = torch.full((29,), float(offset))
        term = SimpleNamespace(
            _target_names=[f"joint_{i}" for i in range(29)],
            scale=scale,
            offset=offset,
        )
        manager = SimpleNamespace(
            total_action_dim=declared_dim, get_term=lambda name: term
        )
        return manager

    def test_scale_metadata_accepts_broadcastable_rows_and_hashes(self) -> None:
        scale = torch.arange(29, dtype=torch.float32) + 1.0
        manager = self._manager(scale.reshape(1, 29), torch.zeros(2, 29))
        contract = resolve_action_contract(SimpleNamespace(action_manager=manager))
        self.assertEqual(len(contract["scale"]), 29)
        self.assertEqual(len(contract["joint_order"]), 29)
        self.assertEqual(len(contract["sha256"]), 64)

        for value in (scale, scale.reshape(1, 29), scale.repeat(3, 1)):
            with self.subTest(shape=tuple(value.shape)):
                self.assertEqual(
                    resolve_action_contract(
                        SimpleNamespace(action_manager=self._manager(value))
                    )["scale"],
                    contract["scale"],
                )

    def test_scale_metadata_rejects_inconsistent_or_bad_shapes(self) -> None:
        scale = torch.ones(29)
        inconsistent = torch.ones(2, 29)
        inconsistent[1].fill_(2.0)
        for value in (
            inconsistent,
            torch.ones(1, 28),
            torch.ones(1, 1, 29),
            torch.ones(29, 1),
        ):
            with self.subTest(shape=tuple(value.shape)):
                with self.assertRaises(RuntimeError):
                    resolve_action_contract(
                        SimpleNamespace(action_manager=self._manager(value))
                    )
        with self.assertRaises(RuntimeError):
            resolve_action_contract(
                SimpleNamespace(action_manager=self._manager(scale, declared_dim=28))
            )

    def test_missing_scale_contract_fails_closed(self) -> None:
        with self.assertRaises(RuntimeError):
            resolve_action_contract(SimpleNamespace())

    def test_config_selects_canonical_single_policy(self) -> None:
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        self.assertEqual(config["algorithm_profile"], "canonical_reverse_base")
        self.assertEqual(config["action_matching"]["distance"], "huber")
        self.assertEqual(
            config["student"]["families"], ["stairs", "slopes", "rough", "waves"]
        )
        self.assertFalse(config["monitor_current"]["enabled"])

    def test_stairs_config_is_a_250m_stairs_only_overlay(self) -> None:
        import yaml

        path = ROOT / "configs/trudi/action_matching_stairs.yaml"
        config = load_action_matching_config(path)
        overlay = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(config["student"]["families"], ["stairs"])
        self.assertEqual(config["training"]["total_transitions"], 250000000)
        self.assertTrue(config["evaluation"]["stairs_slice"]["enabled"])
        self.assertNotIn("action_bounds", overlay.get("diffusion", {}))

    def test_semantic_contract_digest_and_mutation_gate(self) -> None:
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        scaling = {
            "coordinate": "post_tanh_pre_action_scale",
            "dimension": 29,
            "scale": [1.0] * 29,
            "offset": [0.0] * 29,
            "joint_order": [f"joint_{index}" for index in range(29)],
        }
        scaling["sha256"] = action_contract_digest(scaling)
        metadata = action_matching_metadata(
            config,
            ROOT,
            action_contract=scaling,
            families=tuple(config["student"]["families"]),
        )
        validate_shaping_contract(metadata, config)
        mutated = dict(config)
        mutated["action_matching"] = dict(config["action_matching"], delta=0.5)
        with self.assertRaises(ValueError):
            validate_shaping_contract(metadata, mutated)


class ActionMatchingTrainerTests(unittest.TestCase):
    def _config(self) -> dict:
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=16,
            actor_layers=1,
            critic_width=16,
            critic_atoms=11,
            critic_support=[-10.0, 10.0],
            auxiliary_feature_dim=8,
        )
        config["diffusion"].update(steps=2, initial_std=1.0)
        return config

    def test_one_base_actor_and_marker(self) -> None:
        trainer = ActionMatchingTrainer(self._config(), 1, "cpu")
        self.assertEqual(trainer.base.PROFILE_NAME, "canonical_reverse_base")
        self.assertFalse(hasattr(trainer.base, "heads"))
        payload = trainer.checkpoint_payload({"task_id": "Unitree-G1-Rough"})
        self.assertEqual(payload["format_version"], 3)
        self.assertEqual(payload["training_mode"], ACTION_MATCHING_MODE)
        self.assertEqual(payload["objective"], ACTION_MATCHING_OBJECTIVE)

    def test_nan_action_config_fails_closed(self) -> None:
        config = self._config()
        config["action_matching"]["lambda"] = float("nan")
        with self.assertRaises(ValueError):
            ActionMatchingTrainer(config, 1, "cpu")

    def test_loader_rejects_an_ordinary_base_checkpoint(self) -> None:
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )

        trainer = CTrudiTrainer(self._config(), 1, "cpu")
        payload = trainer.checkpoint_payload({"task_id": "Unitree-G1-Rough"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            save_checkpoint(path, payload)
            with self.assertRaises(ValueError):
                load_policy(
                    "trudi_student",
                    {"loader": "trudi_student", "checkpoint": str(path)},
                    device="cpu",
                )


class ActionMatchingBoundsTests(unittest.TestCase):
    """The lifted W-0f refusal. Chris authorised this on 2026-08-27.

    W-0f section 6.8 refused `diffusion.action_bounds != 1.0` here, on the grounds
    that `ACTION_SUPPORT = 1.0` was load-bearing in the clamp, the out-of-support
    assertion and the Huber denominator. All three now take the resolved box as an
    explicit argument, so the ceiling can move; the reason it must is that the
    teachers ask for knee p99 3.33 action units and a unit-bounded student's maximum
    output is 1.0. It cannot represent its own target.

    What did NOT change: the projection is still a clamp, still explicit, and the
    contract still records the box, so a wider student cannot be tabulated as a unit
    one. These tests assert acceptance where they used to assert refusal.
    """

    def _overlay(self, directory: Path, bounds) -> Path:
        import yaml

        with (ROOT / "configs/trudi/action_matching_student.yaml").open(
            encoding="utf-8"
        ) as stream:
            overlay = yaml.safe_load(stream)
        overlay.setdefault("diffusion", {})["action_bounds"] = bounds
        shutil.copy(ROOT / "configs/trudi/shared.yaml", directory / "shared.yaml")
        scaled = directory / "action_matching_scaled.yaml"
        with scaled.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(overlay, stream)
        return scaled

    def test_config_loader_accepts_a_scaled_bound(self) -> None:
        # Validation site 1: load_action_matching_config. It validates the support now
        # instead of refusing it.
        with tempfile.TemporaryDirectory() as directory:
            path = self._overlay(Path(directory), 3.5)
            config = load_action_matching_config(path)
        self.assertEqual(config["diffusion"]["action_bounds"], 3.5)

    def test_trainer_init_accepts_a_scaled_bound_and_resolves_the_support(self) -> None:
        # Validation site 2: ActionMatchingTrainer.__init__, still a separate site so a
        # hand-built config dict cannot bypass the loader.
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        config["diffusion"]["action_bounds"] = 3.5
        trainer = ActionMatchingTrainer(config, 1, "cpu")
        self.assertEqual(trainer.support.scalar, 3.5)
        self.assertEqual(trainer.support.lower, (-3.5,) * 29)
        self.assertEqual(trainer.base.actor.action_bounds.upper, trainer.support.upper)

    def test_a_malformed_support_is_still_refused(self) -> None:
        # Lifting the ceiling is not lifting the validation.
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        for bounds in (0.0, -1.0, {"c": [1.0] * 29}, {"b": [0.0] * 3, "c": [1.0] * 3}):
            with self.subTest(bounds=bounds):
                broken = dict(
                    config, diffusion=dict(config["diffusion"], action_bounds=bounds)
                )
                with self.assertRaises(ValueError):
                    ActionMatchingTrainer(broken, 1, "cpu")

    def test_the_clamp_stays_a_clamp_at_a_wider_support(self) -> None:
        # Explicit projection, not the actor's tanh. A tanh would reshape every target;
        # the clamp leaves reachable ones untouched and clips only the rest.
        support = resolve_action_bounds(3.5, 29)
        raw = torch.linspace(-7.0, 7.0, 29).unsqueeze(0)
        projected = project_teacher_mean(raw, support=support)
        inside = raw.abs() <= 3.5
        self.assertTrue(torch.equal(projected[inside], raw[inside]))
        self.assertTrue(torch.equal(projected.clamp(-3.5, 3.5), projected))
        self.assertFalse(torch.allclose(projected, 3.5 * torch.tanh(raw / 3.5)))

    def test_the_distance_stays_bounded_at_a_wider_support(self) -> None:
        support = resolve_action_bounds(3.5, 29)
        raw = torch.full((3, 29), 9.0)
        action = torch.full((3, 29), -3.5)
        distance = normalized_action_distance(action, raw, support=support)
        self.assertTrue(torch.equal(distance, torch.ones(3)))
        identity = normalized_action_distance(action, action, support=support)
        self.assertTrue(torch.equal(identity, torch.zeros(3)))
        # A student action inside the unit box but outside a NARROWER support still
        # fails closed, so the assertion tracks the box rather than being weakened.
        narrow = resolve_action_bounds(0.5, 29)
        with self.assertRaises(ValueError):
            normalized_action_distance(
                torch.full((1, 29), 0.9), torch.zeros(1, 29), support=narrow
            )

    def test_the_unit_box_digest_is_unchanged_by_the_lift(self) -> None:
        # The ratified digest must not move for a run whose semantics did not move.
        # This is the fixture recorded in the W-0g implementation report.
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        scaling = {
            "coordinate": "post_tanh_pre_action_scale",
            "dimension": 29,
            "scale": [1.0] * 29,
            "offset": [0.0] * 29,
            "joint_order": [f"joint_{index}" for index in range(29)],
        }
        scaling["sha256"] = action_contract_digest(scaling)
        families = tuple(config["student"]["families"])
        hashes = {family: f"{index:064x}" for index, family in enumerate(families)}
        contract = shaping_contract(
            config, action_contract=scaling, families=families, teacher_hashes=hashes
        )
        self.assertNotIn("shaping_contract_version", contract)
        self.assertEqual(
            shaping_contract_digest(contract),
            "1ec483930efb6c483f316bca72c5c576d36d5cf8e088c350ea36b8d96006b891",
        )
        # A wider support is version 2 and a different digest, and carries the box
        # itself so two different boxes can never collide.
        scaled = dict(config, diffusion=dict(config["diffusion"], action_bounds=3.5))
        scaled_contract = shaping_contract(
            scaled, action_contract=scaling, families=families, teacher_hashes=hashes
        )
        self.assertEqual(scaled_contract["shaping_contract_version"], 2)
        self.assertEqual(scaled_contract["action_support"]["upper"], [3.5] * 29)
        self.assertNotEqual(
            shaping_contract_digest(scaled_contract), shaping_contract_digest(contract)
        )
        per_joint = dict(
            config,
            diffusion=dict(
                config["diffusion"],
                action_bounds=g1_bounds("rom_capped", cap=2.0).to_config(),
            ),
        )
        per_joint_contract = shaping_contract(
            per_joint, action_contract=scaling, families=families, teacher_hashes=hashes
        )
        self.assertNotEqual(
            shaping_contract_digest(per_joint_contract),
            shaping_contract_digest(scaled_contract),
        )

    def test_a_v2_contract_validates_and_a_swapped_support_does_not(self) -> None:
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        config["diffusion"]["action_bounds"] = 3.5
        scaling = {
            "coordinate": "post_tanh_pre_action_scale",
            "dimension": 29,
            "scale": [1.0] * 29,
            "offset": [0.0] * 29,
            "joint_order": [f"joint_{index}" for index in range(29)],
        }
        scaling["sha256"] = action_contract_digest(scaling)
        metadata = action_matching_metadata(
            config,
            ROOT,
            action_contract=scaling,
            families=tuple(config["student"]["families"]),
        )
        validate_shaping_contract(metadata, config)
        # The same checkpoint against a unit-box config must not validate: that is the
        # guard against tabulating a wider student on the unit axis.
        unit = dict(config, diffusion=dict(config["diffusion"], action_bounds=1.0))
        with self.assertRaises(ValueError):
            validate_shaping_contract(metadata, unit)


class ActionMatchingRecoveryTests(unittest.TestCase):
    def test_clip_tile_selection_uses_modal_count_and_row_column_tie_break(
        self,
    ) -> None:
        occupancy = [[0] * 20 for _ in range(10)]
        occupancy[4][9] = 3
        occupancy[2][8] = 5
        occupancy[1][7] = 5
        self.assertEqual(
            select_modal_terrain_tile(occupancy),
            {"row": 1, "column": 7, "count": 5, "total": 13},
        )

    def test_monitor_resets_built_environment_once_and_closes_once(self) -> None:
        class FakeMonitorEnv:
            def __init__(self) -> None:
                self.env = object()
                self.reset_calls = 0
                self.close_calls = 0

            def reset(self):
                self.reset_calls += 1
                return object(), object()

            def close(self) -> None:
                self.close_calls += 1

        monitor_env = FakeMonitorEnv()
        evaluate = Mock()

        def evaluate_once(episodes, *, eval_env, report_filename):
            eval_env.reset()
            return {"episodes": episodes, "report_filename": report_filename}

        evaluate.side_effect = evaluate_once
        with tempfile.TemporaryDirectory() as directory:
            runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
            runner.env = SimpleNamespace(device="cpu")
            runner.config = {
                "monitor_current": {
                    "enabled": True,
                    "population": 4,
                    "grid_rows": 10,
                    "grid_columns": 20,
                    "seed": 3,
                },
                "terrain": {
                    "num_rows": 10,
                    "num_cols": 20,
                    "difficulty_range": [0.0, 1.0],
                    "restrict_to_teacher_subterrains": True,
                },
                "evaluation": {"terrain_seed": 17},
            }
            runner.families = ("stairs", "slopes", "rough", "waves")
            runner.trainer = SimpleNamespace(global_transitions=12)
            runner.log_dir = Path(directory)
            runner.logger = SimpleNamespace(log=Mock())
            runner.evaluate = evaluate
            occupancy = [[0] * 20 for _ in range(10)]
            for row, column in ((1, 2), (3, 4), (5, 6), (7, 8)):
                occupancy[row][column] = 1
            allocation = {
                "pairs": [(1, 2), (3, 4), (5, 6), (7, 8)],
                "occupancy": occupancy,
            }
            with (
                patch(
                    "scaldp.training_eval.monitor.snapshot_monitor_current_occupancy",
                    return_value={"occupancy": occupancy},
                ),
                patch(
                    "scaldp.training_eval.monitor.allocate_monitor_current_pairs",
                    return_value=allocation,
                ),
                patch(
                    "scaldp.training_eval.monitor.build_mixed_family_env",
                    return_value=monitor_env,
                ) as build,
                patch("scaldp.training_eval.monitor._pin_terrain_tiles") as pin,
            ):
                report = runner._monitor_current()

        self.assertEqual(monitor_env.reset_calls, 1)
        self.assertEqual(monitor_env.close_calls, 1)
        evaluate.assert_called_once_with(
            4,
            eval_env=monitor_env,
            report_filename="monitor_current_12.json",
        )
        pin.assert_called_once_with(monitor_env.env, [1, 3, 5, 7], [2, 4, 6, 8])
        build.assert_called_once_with(
            4,
            "cpu",
            17,
            # The stub runner has no task row, so task_contract reads as G1: the
            # G1 mixed grid, the builder's own default (S-T-GO2-STUDENT-AM).
            task_id="Unitree-G1-Rough",
            families=runner.families,
            num_rows=10,
            num_cols=20,
            difficulty_range=(0.0, 1.0),
            restrict_to_teacher_subterrains=True,
            terrain_levels_curriculum=False,
            capture_twist_snapshot=True,
        )
        assert report is not None
        self.assertTrue(report["monitor_current"])

    def test_monitor_override_is_per_run_only(self) -> None:
        config = {
            "monitor_current": {"enabled": True, "interval_transitions": 10_000_000}
        }
        apply_runtime_config_overrides(config, disable_monitor_current=True)
        self.assertFalse(config["monitor_current"]["enabled"])
        self.assertEqual(config["monitor_current"]["interval_transitions"], 10_000_000)

    @patch("scaldp.runs.launch_action_matching.load_checkpoint")
    def test_resume_wandb_id_is_extracted_with_cpu_load(
        self, load_checkpoint_mock
    ) -> None:
        load_checkpoint_mock.return_value = {"metadata": {"wandb_run_id": "run-123"}}
        self.assertEqual(
            checkpoint_wandb_run_id("/workspace/logs/run/model_1.pt"), "run-123"
        )
        load_checkpoint_mock.assert_called_once_with(
            "/workspace/logs/run/model_1.pt", map_location="cpu"
        )

    def test_recovery_sentinels_and_cpu_marker_validation_are_present(self) -> None:
        source = "\n".join(
            (ROOT / path).read_text(encoding="utf-8")
            for path in (
                "src/scaldp/runs/action_matching_runner.py",
                "src/scaldp/training_eval/common.py",
                "src/scaldp/training_eval/monitor.py",
                "src/scaldp/media/schedule.py",
            )
        )
        calls = [
            node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
        ]
        for phase in (
            "checkpoint_save",
            "fixed_evaluation",
            "clip_recording",
            "monitor_current",
        ):
            self.assertTrue(
                any(
                    isinstance(node.func, ast.Name)
                    and node.func.id == "_phase_sentinel"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == phase
                    for node in calls
                ),
                f"missing _phase_sentinel call for {phase}",
            )
        self.assertIn("BEGIN {name}", source)
        self.assertIn("END {name}", source)
        self.assertIn(
            ast.dump(
                ast.parse('load_checkpoint(path, map_location="cpu")', mode="eval").body
            ),
            [ast.dump(node) for node in calls],
        )
        self.assertNotIn("record_action_matching_clip", source)


class ActionMatchingVideoHelperTests(unittest.TestCase):
    def _config(self) -> dict:
        return {
            "diffusion": {"deployment_seed": 7, "deployment_sampler": "ode"},
            "terrain": {
                "num_rows": 10,
                "num_cols": 20,
                "difficulty_range": [0.0, 1.0],
                "restrict_to_teacher_subterrains": True,
            },
        }

    def _trainer(self, events: list[str], *, policy_failure: bool = False) -> Any:
        class Actor:
            def __init__(self) -> None:
                self.grad_enabled: list[bool] = []

            def normalizer(self, observation):
                return observation

            def sample(self, observation, *, sampler, generator):
                events.append("policy")
                self.grad_enabled.append(torch.is_grad_enabled())
                if policy_failure:
                    raise RuntimeError("policy failure")
                return torch.zeros(1, 1)

        actor = Actor()
        return SimpleNamespace(
            families=("stairs", "slopes", "rough", "waves"),
            base=SimpleNamespace(actor=actor, actor_normalizer=actor.normalizer),
            actor=actor,
            support=None,
            global_transitions=0,
        )

    def test_capture_orders_cleanup_before_wandb_and_disables_gradients(self) -> None:
        events: list[str] = []

        class FakeEnv:
            def __init__(self) -> None:
                self.env = SimpleNamespace(step_dt=1.0, render=lambda: [[[0, 0, 0]]])
                self.close_calls = 0

            def reset(self):
                events.append("reset")
                return torch.zeros(1, 3), {}

            def step(self, action):
                events.append("final step")
                return torch.zeros(1, 3), None, None, None, None, {}

            def close(self) -> None:
                events.append("env close")
                self.close_calls += 1

        class FakeWriter:
            def __enter__(self):
                events.append("writer enter")
                return self

            def append_data(self, frame) -> None:
                events.append("final append")

            def __exit__(self, exc_type, exc_value, traceback) -> bool:
                events.append("writer exit")
                return False

        class FakeGenerator:
            def manual_seed(self, seed):
                return self

        monitor_env = FakeEnv()
        trainer = self._trainer(events)
        build_call: dict[str, Any] = {}

        def capture_and_mark_return(*args, **kwargs):
            result = record_action_matching_clip(*args, **kwargs)
            events.append("capture return")
            return result

        def record_print(message, *args, **kwargs):
            if isinstance(message, str) and message.startswith("[action-matching]"):
                events.append(message)

        logger = SimpleNamespace(
            enabled=True,
            log_video=lambda path, step: events.append("W&B log"),
        )
        with tempfile.TemporaryDirectory() as directory:
            runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
            runner.env = SimpleNamespace(device="cuda:0")
            runner.config = self._config()
            runner.trainer = trainer
            runner.families = trainer.families
            runner.video_seconds = 1.0
            runner.log_dir = Path(directory)
            runner.logger = logger

            def build(*args, **kwargs):
                events.append("build")
                build_call["args"] = args
                build_call["kwargs"] = kwargs
                return monitor_env

            with (
                patch(
                    "scaldp.runs.action_matching_runner.release_cached_memory",
                    side_effect=lambda: events.append("release"),
                ),
                patch(
                    "scaldp.media.video._pin_terrain_tiles",
                    side_effect=lambda *args: events.append("pin"),
                ),
                patch(
                    "scaldp.media.video._patch_large_renderer",
                    side_effect=lambda: events.append("renderer patch"),
                ),
                patch(
                    "scaldp.runs.environments.build_mixed_family_env", side_effect=build
                ),
                patch("imageio.v2.get_writer", return_value=FakeWriter()),
                patch(
                    "scaldp.media.video.torch.Generator", return_value=FakeGenerator()
                ),
                patch(
                    "scaldp.media.video.torch.cuda.synchronize",
                    side_effect=lambda device: events.append("device sync"),
                ),
                patch("builtins.print", side_effect=record_print),
            ):
                result = capture_and_mark_return(
                    trainer,
                    self._config(),
                    "cuda:0",
                    Path(directory) / "videos" / "clip_0.mp4",
                    families=trainer.families,
                    terrain_row=1,
                    terrain_column=2,
                    seconds=1.0,
                )
                events.append("[action-matching] W&B log begin")
                logger.log_video(result, step=0)
                events.append("W&B log")
                events.append("[action-matching] W&B log end")

        required = [
            "renderer patch",
            "build",
            "pin",
            "reset",
            "writer enter",
            "final append",
            "writer exit",
            "[action-matching] clip writer close complete",
            "device sync",
            "[action-matching] clip device sync complete",
            "[action-matching] clip env close begin",
            "env close",
            "[action-matching] clip env close end",
            "capture return",
            "[action-matching] W&B log begin",
            "W&B log",
            "[action-matching] W&B log end",
        ]
        positions = [events.index(name) for name in required]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(monitor_env.close_calls, 1)
        self.assertEqual(result.name, "clip_0.mp4")
        self.assertEqual(trainer.base.actor.grad_enabled, [False])
        self.assertEqual(build_call["args"], (1, "cuda:0", 7))
        self.assertEqual(
            build_call["kwargs"],
            {
                # No task_id in the stub config: the builder's G1 default grid.
                "task_id": None,
                "families": runner.families,
                "num_rows": 10,
                "num_cols": 20,
                "difficulty_range": (0.0, 1.0),
                "restrict_to_teacher_subterrains": True,
                "terrain_levels_curriculum": False,
                "render_mode": "rgb_array",
                "configure_env_cfg": apply_clean_clip_disturbances,
            },
        )

    def test_capture_closes_environment_once_on_writer_and_policy_failure(self) -> None:
        for failure in ("writer", "policy"):
            with self.subTest(failure=failure):
                events: list[str] = []

                class FakeEnv:
                    def __init__(self) -> None:
                        self.env = SimpleNamespace(
                            step_dt=1.0, render=lambda: [[[0, 0, 0]]]
                        )
                        self.close_calls = 0

                    def reset(self):
                        return torch.zeros(1, 3), {}

                    def step(self, action):
                        return torch.zeros(1, 3), None, None, None, None, {}

                    def close(self) -> None:
                        self.close_calls += 1

                class FailingWriter:
                    def __enter__(self):
                        return self

                    def append_data(self, frame) -> None:
                        raise RuntimeError("writer failure")

                    def __exit__(self, exc_type, exc_value, traceback) -> bool:
                        events.append("writer exit")
                        return False

                env = FakeEnv()
                trainer = self._trainer(events, policy_failure=failure == "policy")
                with tempfile.TemporaryDirectory() as directory:
                    with (
                        patch("scaldp.media.video._patch_large_renderer"),
                        patch("scaldp.media.video._pin_terrain_tiles"),
                        patch(
                            "scaldp.runs.environments.build_mixed_family_env",
                            return_value=env,
                        ),
                        patch("imageio.v2.get_writer", return_value=FailingWriter()),
                    ):
                        with self.assertRaisesRegex(RuntimeError, f"{failure} failure"):
                            record_action_matching_clip(
                                trainer,
                                self._config(),
                                "cpu",
                                Path(directory) / "clip.mp4",
                                families=trainer.families,
                                terrain_row=1,
                                terrain_column=2,
                                seconds=1.0,
                            )
                self.assertEqual(env.close_calls, 1)

    def test_capture_checks_actions_against_the_students_own_support(self) -> None:
        # W3d smokes 6948195/6948196: the recorder rejected every boxed action past +-1.
        class FakeEnv:
            def __init__(self) -> None:
                self.env = SimpleNamespace(step_dt=1.0, render=lambda: [[[0, 0, 0]]])

            def reset(self):
                return torch.zeros(1, 3), {}

            def step(self, action):
                return torch.zeros(1, 3), None, None, None, None, {}

            def close(self) -> None:
                pass

        class FakeWriter:
            def __enter__(self):
                return self

            def append_data(self, frame) -> None:
                pass

            def __exit__(self, exc_type, exc_value, traceback) -> bool:
                return False

        for upper, accepted in ((3.0, True), (1.5, False)):
            with self.subTest(upper=upper):
                trainer = self._trainer([])
                trainer.base.actor.sample = (
                    lambda observation, *, sampler, generator: torch.full((1, 1), 2.0)
                )
                trainer.support = SimpleNamespace(
                    action_dim=1, lower=[-upper], upper=[upper]
                )
                with (
                    tempfile.TemporaryDirectory() as directory,
                    patch("scaldp.media.video._patch_large_renderer"),
                    patch("scaldp.media.video._pin_terrain_tiles"),
                    patch(
                        "scaldp.runs.environments.build_mixed_family_env",
                        return_value=FakeEnv(),
                    ),
                    patch("imageio.v2.get_writer", return_value=FakeWriter()),
                    patch("builtins.print"),
                ):
                    call = lambda: record_action_matching_clip(
                        trainer,
                        self._config(),
                        "cpu",
                        Path(directory) / "clip.mp4",
                        families=trainer.families,
                        terrain_row=1,
                        terrain_column=2,
                        seconds=1.0,
                    )
                    if accepted:
                        call()
                    else:
                        with self.assertRaisesRegex(
                            FloatingPointError, "out-of-support"
                        ):
                            call()


class ActionMatchingClipWorkerTests(unittest.TestCase):
    def _runner(self, log_dir: Path, events: list[str]) -> Any:
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.repo_root = ROOT
        runner.env = SimpleNamespace(
            device="cuda:0",
            scene=SimpleNamespace(
                terrain=SimpleNamespace(
                    terrain_levels=torch.tensor([1]), terrain_types=torch.tensor([2])
                )
            ),
        )
        runner.trainer = SimpleNamespace(global_transitions=12)
        runner.video_seconds = 10.0
        runner.logger = SimpleNamespace(
            enabled=True,
            log_video=lambda path, step: events.append("W&B log"),
        )
        runner.log_dir = log_dir
        runner.config = {"monitor_current": {"enabled": False}}
        # These doubles predate the W-0g stairs slice and test the clip path only, so the
        # slice stays out of their schedule. `tests/test_action_matching_stairs_slice.py`
        # owns the slice's own scheduling.
        runner.stairs_slice = {
            "enabled": False,
            "task_id": "Unitree-G1-Stairs",
            "episodes": 100,
            "interval_transitions": 0,
            "replaces_mixed": False,
        }
        return runner

    def test_parent_uses_fresh_worker_and_logs_only_after_final_output(self) -> None:
        events: list[str] = []
        running_status: dict[str, Any] = {}

        class Process:
            pid = 42

            def wait(self, *, timeout):
                events.append(f"wait {timeout}")
                output.touch()
                return 0

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, events)
            output = root / "videos" / "clip_12.mp4"
            status_path = output.with_suffix(".status.json")
            status_path.parent.mkdir(parents=True)
            status_path.write_text('{"status": "stale"}\n', encoding="utf-8")

            def spawn(command, *, start_new_session):
                running_status.update(
                    json.loads(status_path.read_text(encoding="utf-8"))
                )
                return Process()

            with patch(
                "scaldp.media.schedule.subprocess.Popen", side_effect=spawn
            ) as popen:
                result = runner._record_clip(checkpoint)
            self.assertTrue(output.is_file())
            status = json.loads(
                output.with_suffix(".status.json").read_text(encoding="utf-8")
            )

        command = popen.call_args.args[0]
        self.assertEqual(
            command[:3],
            [
                sys.executable,
                "-u",
                str(ROOT / "scripts/record_trudi_action_matching_clip.py"),
            ],
        )
        self.assertEqual(command[command.index("--checkpoint") + 1], str(checkpoint))
        self.assertEqual(command[command.index("--output") + 1], str(output))
        self.assertEqual(command[command.index("--expected-transitions") + 1], "12")
        self.assertEqual(command[command.index("--terrain-row") + 1], "1")
        self.assertEqual(command[command.index("--terrain-column") + 1], "2")
        self.assertEqual(command[command.index("--terrain-count") + 1], "1")
        self.assertEqual(command[command.index("--terrain-total") + 1], "1")
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertEqual(running_status["status"], "running")
        self.assertEqual(events, ["wait 180", "W&B log"])
        self.assertEqual(result, output)
        self.assertEqual(status["status"], "success")
        self.assertEqual(status["reason"], "completed")
        self.assertEqual(
            status["selected_tile"], {"row": 1, "column": 2, "count": 1, "total": 1}
        )
        self.assertEqual(
            {
                key: status[key]
                for key in (
                    "terrain_row",
                    "terrain_column",
                    "terrain_count",
                    "terrain_total",
                )
            },
            {
                "terrain_row": 1,
                "terrain_column": 2,
                "terrain_count": 1,
                "terrain_total": 1,
            },
        )

    def test_fixed_evaluation_passes_its_immediately_preceding_checkpoint_to_clip(
        self,
    ) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, events)
            runner.config = {
                "training": {
                    "total_transitions": 100,
                    "checkpoint_interval_transitions": 12,
                    "evaluation_interval_transitions": 12,
                    "video_every_n_evaluations": 1,
                    "critic_boundary_restart_threshold": 1.0,
                    "max_boundary_restarts": 0,
                },
                "evaluation": {"episodes": 0},
                "monitor_current": {"enabled": False},
            }
            runner.trainer.global_transitions = 0
            runner.trainer.iteration = 0
            runner.trainer.support_restarts = 0
            runner._stop_requested = False

            def collect():
                runner.trainer.global_transitions = 12
                runner.trainer.iteration = 1
                return {"critic_boundary_fraction": 0.0}

            runner.collect_and_update = collect
            runner.save = Mock(side_effect=[checkpoint, root / "model_final.pt"])
            runner.evaluate = Mock(return_value=None)
            runner.record_clip = Mock()
            runner.logger.log = Mock()
            runner.train(max_iterations=1)

        runner.record_clip.assert_called_once_with(checkpoint)

    def test_abort_signal_six_does_not_abort_test_parent(self) -> None:
        child = subprocess.Popen(
            expected_abort_child_argv(),
            start_new_session=True,
        )
        self.assertEqual(child.wait(timeout=5), -signal.SIGABRT)
        self.assertTrue(True, "the test parent remained alive after the child abort")

    def test_spawn_failure_is_recorded_without_wandb_upload(self) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, events)
            with patch(
                "scaldp.media.schedule.subprocess.Popen",
                side_effect=OSError("exec failure"),
            ):
                result = runner._record_clip(checkpoint)
            status = json.loads(
                (root / "videos/clip_12.status.json").read_text(encoding="utf-8")
            )

        self.assertIsNone(result)
        self.assertEqual(status["reason"], "spawn_error")
        self.assertNotIn("W&B log", events)

    def test_timeout_terminates_and_reaps_the_worker_process_group(self) -> None:
        events: list[str] = []

        class Process:
            pid = 99

            def __init__(self) -> None:
                self.waits: list[Any] = []

            def wait(self, *, timeout=None):
                self.waits.append(timeout)
                if timeout in (180, 5):
                    raise subprocess.TimeoutExpired("clip-worker", timeout)
                return -signal.SIGKILL

        process = Process()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, events)
            with (
                patch("scaldp.media.schedule.subprocess.Popen", return_value=process),
                patch("scaldp.media.schedule.os.killpg") as killpg,
            ):
                result = runner._record_clip(checkpoint)
            status = json.loads(
                (root / "videos/clip_12.status.json").read_text(encoding="utf-8")
            )

        self.assertIsNone(result)
        self.assertEqual(process.waits, [180, 5, None])
        self.assertEqual(
            killpg.call_args_list,
            [call(99, signal.SIGTERM), call(99, signal.SIGKILL)],
        )
        self.assertEqual(status["reason"], "timeout")

    def test_failed_child_leaves_monitor_after_clip_sentinel(self) -> None:
        events: list[str] = []

        def record_print(message, *args, **kwargs):
            if isinstance(message, str) and message.startswith("[action-matching]"):
                events.append(message)

        class Process:
            pid = 17

            def wait(self, *, timeout):
                return -signal.SIGABRT

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, events)
            runner.config = {
                "training": {
                    "total_transitions": 12,
                    "checkpoint_interval_transitions": 12,
                    "evaluation_interval_transitions": 12,
                    "video_every_n_evaluations": 1,
                    "critic_boundary_restart_threshold": 1.0,
                    "max_boundary_restarts": 0,
                },
                "evaluation": {"episodes": 0},
                "monitor_current": {"enabled": True, "interval_transitions": 12},
            }
            runner.trainer.global_transitions = 0
            runner.trainer.iteration = 0
            runner.trainer.support_restarts = 0
            runner._stop_requested = False

            def collect():
                runner.trainer.global_transitions = 12
                runner.trainer.iteration = 1
                return {"critic_boundary_fraction": 0.0}

            runner.collect_and_update = collect
            runner.save = Mock(side_effect=[checkpoint, root / "model_final.pt"])
            runner.evaluate = Mock(return_value=None)
            runner._monitor_current = Mock(return_value=None)
            runner.logger.log = Mock()
            with (
                patch("scaldp.media.schedule.subprocess.Popen", return_value=Process()),
                patch("scaldp.media.schedule.os.killpg") as killpg,
                patch("builtins.print", side_effect=record_print),
            ):
                runner.train(max_iterations=1)
            killpg.assert_called_once_with(17, signal.SIGTERM)

        markers = [
            "BEGIN clip_recording step=12",
            "clip worker start step=12",
            "clip worker result step=12 status=failed reason=child_exit returncode=-6",
            "END clip_recording step=12",
            "BEGIN monitor_current step=12",
            "END monitor_current step=12",
        ]
        positions = [
            next(index for index, value in enumerate(events) if marker in value)
            for marker in markers
        ]
        self.assertEqual(positions, sorted(positions))
        self.assertFalse(any(value == "W&B log" for value in events))

    def test_missing_final_output_and_wandb_failure_are_not_uploaded(self) -> None:
        for outcome in ("missing_output", "wandb_error"):
            with self.subTest(outcome=outcome):
                events: list[str] = []

                class Process:
                    pid = 23

                    def wait(self, *, timeout):
                        if outcome == "missing_output":
                            output.with_name("clip_12.partial.mp4").write_bytes(
                                b"partial"
                            )
                        else:
                            output.write_bytes(b"complete")
                        return 0

                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    checkpoint = root / "model_12.pt"
                    checkpoint.write_bytes(b"checkpoint")
                    runner = self._runner(root, events)
                    output = root / "videos" / "clip_12.mp4"
                    if outcome == "wandb_error":
                        runner.logger.log_video = lambda path, step: (
                            _ for _ in ()
                        ).throw(RuntimeError("W&B failure"))
                    with patch(
                        "scaldp.media.schedule.subprocess.Popen", return_value=Process()
                    ):
                        result = runner._record_clip(checkpoint)
                    status = json.loads(
                        output.with_suffix(".status.json").read_text(encoding="utf-8")
                    )
                self.assertIsNone(result)
                self.assertEqual(status["reason"], outcome)
                self.assertNotIn("W&B log", events)

    def test_worker_rejects_wrong_transition_and_ordinary_base_without_capture(
        self,
    ) -> None:
        config = {"student": {"families": ["stairs", "slopes", "rough", "waves"]}}
        payload = {
            "global_transitions": 11,
            "resolved_config": config,
            "metadata": {
                "shaping_contract": {"teacher_families": config["student"]["families"]}
            },
        }
        capture = Mock()
        wrong_transition_args = SimpleNamespace(
            checkpoint="model.pt",
            output="clip.mp4",
            device="cpu",
            seconds=1.0,
            perturbed=False,
            expected_transitions=12,
            terrain_row=1,
            terrain_column=2,
            terrain_count=1,
            terrain_total=1,
        )
        with (
            patch.object(
                clip_worker,
                "load_action_matching_checkpoint",
                return_value=(SimpleNamespace(), payload),
            ),
            patch.object(clip_worker, "record_action_matching_clip", capture),
            patch.object(
                clip_worker,
                "parser",
                return_value=SimpleNamespace(parse_args=lambda: wrong_transition_args),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "transitions"):
                clip_worker.main()
        capture.assert_not_called()

        ordinary_base_args = SimpleNamespace(
            checkpoint="base.pt",
            output="clip.mp4",
            device="cpu",
            seconds=1.0,
            perturbed=False,
            expected_transitions=12,
            terrain_row=1,
            terrain_column=2,
            terrain_count=1,
            terrain_total=1,
        )
        with (
            patch.object(
                clip_worker,
                "load_action_matching_checkpoint",
                side_effect=ValueError("ordinary base"),
            ),
            patch.object(clip_worker, "record_action_matching_clip", capture),
        ):
            with patch.object(
                clip_worker,
                "parser",
                return_value=SimpleNamespace(parse_args=lambda: ordinary_base_args),
            ):
                with self.assertRaisesRegex(ValueError, "ordinary base"):
                    clip_worker.main()
        capture.assert_not_called()
        source = (ROOT / "scripts/record_trudi_action_matching_clip.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("load_teacher_manifest", source)
        self.assertNotIn("trudi.supervision.ppo", source)
        self.assertNotIn("scaldp.supervision.ppo", source)

    def test_worker_renames_partial_output_only_after_capture_success(self) -> None:
        payload = {
            "global_transitions": 12,
            "resolved_config": {
                "student": {"families": ["stairs", "slopes", "rough", "waves"]}
            },
            "metadata": {
                "shaping_contract": {
                    "teacher_families": ["stairs", "slopes", "rough", "waves"],
                }
            },
        }
        args = SimpleNamespace(
            checkpoint="model.pt",
            output="clip.mp4",
            device="cpu",
            seconds=1.0,
            fps=30,
            perturbed=False,
            expected_transitions=12,
            terrain_row=1,
            terrain_column=2,
            terrain_count=1,
            terrain_total=1,
        )

        def capture(
            trainer,
            config,
            device,
            partial,
            *,
            families,
            terrain_row,
            terrain_column,
            seconds,
            fps,
        ):
            self.assertEqual(families, ("stairs", "slopes", "rough", "waves"))
            self.assertEqual(fps, 30)
            self.assertEqual((terrain_row, terrain_column), (1, 2))
            self.assertTrue(str(partial).endswith("clip.partial.mp4"))
            partial.write_bytes(b"complete")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "clip.mp4"
            args.output = str(output)
            with (
                patch.object(
                    clip_worker,
                    "parser",
                    return_value=SimpleNamespace(parse_args=lambda: args),
                ),
                patch.object(
                    clip_worker,
                    "load_action_matching_checkpoint",
                    return_value=(SimpleNamespace(), payload),
                ),
                patch.object(
                    clip_worker, "record_action_matching_clip", side_effect=capture
                ),
            ):
                clip_worker.main()
            self.assertEqual(output.read_bytes(), b"complete")
            self.assertFalse(output.with_name("clip.partial.mp4").exists())


class _CapturingMediaLogger:
    """RunLogger's media surface: log, note, log_video, enabled, run_id."""

    enabled = True
    run_id = "run-abc123"

    def __init__(self, *, video_error: Exception | None = None):
        self.media: list[tuple[str, dict, int]] = []
        self.notes: list[tuple[str, dict]] = []
        self._video_error = video_error

    def log(self, metrics, *, prefix, step):
        self.media.append((prefix, dict(metrics), step))

    def note(self, name, payload):
        self.notes.append((name, dict(payload)))

    def log_video(self, path, *, step):
        if self._video_error is not None:
            raise self._video_error


class ClipMediaStatusTests(unittest.TestCase):
    """AZ WP5: every clip attempt emits the Base lane's media/clip_* counters
    and the media_clip_last_error note, and the sidecar carries wandb_run_id."""

    def _runner(self, log_dir: Path, logger) -> Any:
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.repo_root = ROOT
        runner.env = SimpleNamespace(
            device="cuda:0",
            scene=SimpleNamespace(
                terrain=SimpleNamespace(
                    terrain_levels=torch.tensor([1]), terrain_types=torch.tensor([2])
                )
            ),
        )
        runner.trainer = SimpleNamespace(global_transitions=12)
        runner.video_seconds = 10.0
        runner.logger = logger
        runner.log_dir = log_dir
        runner.config = {"monitor_current": {"enabled": False}}
        runner.stairs_slice = {
            "enabled": False,
            "task_id": "Unitree-G1-Stairs",
            "episodes": 100,
            "interval_transitions": 0,
            "replaces_mixed": False,
        }
        return runner

    @staticmethod
    def _process(returncode: int, *, touch: Path | None = None):
        class Process:
            pid = 42

            def wait(self, *, timeout):
                del timeout
                if touch is not None:
                    touch.touch()
                return returncode

        return Process

    def _status(self, output: Path) -> dict:
        return json.loads(
            output.with_suffix(".status.json").read_text(encoding="utf-8")
        )

    def _counters(self, logger) -> dict:
        self.assertTrue(logger.media)
        prefix, metrics, _step = logger.media[-1]
        self.assertEqual(prefix, "media")
        return metrics

    def test_success_counts_one_written_attempt_and_names_the_run(self) -> None:
        logger = _CapturingMediaLogger()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, logger)
            output = root / "videos" / "clip_12.mp4"
            with patch(
                "scaldp.media.schedule.subprocess.Popen",
                return_value=self._process(0, touch=output)(),
            ):
                result = runner._record_clip(checkpoint)
            status = self._status(output)
        self.assertEqual(result, output)
        self.assertEqual(
            self._counters(logger),
            {"clip_attempts": 1, "clip_written": 1, "clip_failed": 0},
        )
        self.assertEqual(
            logger.notes,
            [
                (
                    "media_clip_last_capture",
                    {"step": 12, "variant": "clean", "written": True},
                )
            ],
        )
        self.assertEqual(status["wandb_run_id"], "run-abc123")

    def test_worker_failure_counts_a_failed_attempt_with_the_reason(self) -> None:
        logger = _CapturingMediaLogger()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, logger)
            output = root / "videos" / "clip_12.mp4"
            with patch(
                "scaldp.media.schedule.subprocess.Popen",
                return_value=self._process(1)(),
            ):
                result = runner._record_clip(checkpoint)
        self.assertIsNone(result)
        self.assertEqual(
            self._counters(logger),
            {"clip_attempts": 1, "clip_written": 0, "clip_failed": 1},
        )
        self.assertEqual(logger.notes[-1][0], "media_clip_last_error")
        self.assertIn("child_exit", logger.notes[-1][1]["error"])

    def test_missing_output_counts_a_failed_attempt(self) -> None:
        logger = _CapturingMediaLogger()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, logger)
            output = root / "videos" / "clip_12.mp4"
            with patch(
                "scaldp.media.schedule.subprocess.Popen",
                return_value=self._process(0)(),
            ):
                result = runner._record_clip(checkpoint)
        self.assertIsNone(result)
        self.assertEqual(
            self._counters(logger),
            {"clip_attempts": 1, "clip_written": 0, "clip_failed": 1},
        )
        self.assertEqual(logger.notes[-1][1]["error"], "missing_output")

    def test_wandb_log_failure_counts_a_failed_attempt(self) -> None:
        logger = _CapturingMediaLogger(video_error=RuntimeError("upload down"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, logger)
            output = root / "videos" / "clip_12.mp4"
            with patch(
                "scaldp.media.schedule.subprocess.Popen",
                return_value=self._process(0, touch=output)(),
            ):
                result = runner._record_clip(checkpoint)
        self.assertIsNone(result)
        self.assertEqual(
            self._counters(logger),
            {"clip_attempts": 1, "clip_written": 0, "clip_failed": 1},
        )
        self.assertIn("upload down", logger.notes[-1][1]["error"])

    def test_counters_are_cumulative_across_attempts(self) -> None:
        logger = _CapturingMediaLogger()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model_12.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = self._runner(root, logger)
            output = root / "videos" / "clip_12.mp4"
            with patch(
                "scaldp.media.schedule.subprocess.Popen",
                return_value=self._process(0, touch=output)(),
            ):
                runner._record_clip(checkpoint)
            runner.trainer.global_transitions = 24
            with patch(
                "scaldp.media.schedule.subprocess.Popen",
                return_value=self._process(1)(),
            ):
                runner._record_clip(checkpoint)
        self.assertEqual(
            self._counters(logger),
            {"clip_attempts": 2, "clip_written": 1, "clip_failed": 1},
        )

    def test_a_skipped_attempt_counts_as_failed(self) -> None:
        logger = _CapturingMediaLogger()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = self._runner(root, logger)
            result = runner._record_clip(root / "missing.pt")
        self.assertIsNone(result)
        self.assertEqual(
            self._counters(logger),
            {"clip_attempts": 1, "clip_written": 0, "clip_failed": 1},
        )
        self.assertEqual(logger.notes[-1][1]["error"], "missing_checkpoint")


if __name__ == "__main__":
    unittest.main()
