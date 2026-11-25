"""W-0g decision D3: the fixed stairs evaluation slice for the action-matching student.

The student trains on `Unitree-G1-Rough` and every existing evaluation number it produces
is an average over stairs, slopes, rough and waves. The comparison curve for this work
package is stairs alone (W0e run 6625085). These tests exist to catch the two ways that
comparison silently breaks: a slice that reports stairs while standing on some other
grid, and a slice whose protocol drifts off the fixed one Chris ratified.

Everything here needs torch, because `trudi.runs.action_matching_runner` imports it. The one
group that reads the real registered task config also needs mjlab and skips without it.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

try:
    import torch
except ImportError as error:  # pragma: no cover - exercised by the host-side run
    raise unittest.SkipTest("PyTorch tests run in the sim image") from error

try:
    import mjlab  # noqa: F401  -- availability probe only

    HAS_MJLAB = True
except ImportError:  # pragma: no cover - exercised by the host-side run
    HAS_MJLAB = False

from scaldp.supervision.action_matching_config import (
    load_action_matching_config,
)
from scaldp.actions.bounds import resolve_action_bounds
from scaldp.training_eval.common import (
    STAIRS_SLICE_SCHEMA_VERSION,
    STAIRS_SLICE_TASK_ID,
    action_support_record,
    stairs_terrain_identity,
)
from scaldp.runs.action_matching_runner import (
    ActionMatchingMjlabRunner,
    stairs_slice_settings,
)

ROOT = Path(__file__).resolve().parents[2]


def _base_config(**evaluation: Any) -> dict[str, Any]:
    return {
        "task_id": "Unitree-G1-Rough",
        "training": {"evaluation_interval_transitions": 5_000_000},
        "evaluation": {
            "episodes": 100,
            "command_seed": 0,
            "terrain_seed": 0,
            **evaluation,
        },
    }


def _stairs_cfg(
    *,
    sub_terrains: dict[str, Any] | None = None,
    generator_curriculum: bool = False,
    curriculum: dict[str, Any] | None = None,
    num_rows: int = 10,
    num_cols: int = 20,
) -> Any:
    """A resolved env config shaped like the one `build_mjlab_env(curriculum=False)` leaves."""
    resolved_sub_terrains = (
        {
            "pyramid_stairs": SimpleNamespace(proportion=0.5),
            "pyramid_stairs_inv": SimpleNamespace(proportion=0.5),
        }
        if sub_terrains is None
        else sub_terrains
    )
    generator = SimpleNamespace(
        sub_terrains=resolved_sub_terrains,
        num_rows=num_rows,
        num_cols=num_cols,
        seed=0,
        size=(8.0, 8.0),
        border_width=20.0,
        difficulty_range=(0.0, 1.0),
        curriculum=generator_curriculum,
    )
    return SimpleNamespace(
        scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=generator)),
        curriculum={} if curriculum is None else curriculum,
    )


def _stairs_env(**kwargs: Any) -> Any:
    return SimpleNamespace(env=SimpleNamespace(cfg=_stairs_cfg(**kwargs)))


class StairsSliceSettingsTests(unittest.TestCase):
    """Catches a slice that resolves to the wrong task, cadence, or episode count.

    The protocol is fixed at 100 episodes on the registered stairs task. A typo in the
    config block would otherwise produce a number that looks like a stairs read and is
    not one, which is exactly the failure the slice was added to prevent.
    """

    def test_an_absent_block_runs_the_slice_beside_the_mixed_evaluation(self) -> None:
        settings = stairs_slice_settings(_base_config())
        self.assertTrue(settings["enabled"])
        self.assertFalse(settings["replaces_mixed"])
        self.assertEqual(settings["task_id"], STAIRS_SLICE_TASK_ID)
        self.assertEqual(settings["episodes"], 100)
        self.assertEqual(settings["interval_transitions"], 5_000_000)

    def test_the_shipped_student_config_resolves_the_ratified_protocol(self) -> None:
        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        settings = stairs_slice_settings(config)
        self.assertEqual(
            settings,
            {
                "enabled": True,
                "task_id": "Unitree-G1-Stairs",
                "episodes": 100,
                "interval_transitions": 5_000_000,
                "replaces_mixed": False,
            },
        )
        self.assertEqual(config["evaluation"]["sampler"], "ode")
        self.assertEqual(config["evaluation"]["command_seed"], 0)
        self.assertEqual(config["evaluation"]["terrain_seed"], 0)

    def test_the_episode_count_is_the_protocols_and_not_the_mixed_evaluations(
        self,
    ) -> None:
        # D3 fixes the slice at 100 episodes. Inheriting `evaluation.episodes` would let a
        # change to the mixed evaluation move the slice's population without anyone saying so.
        settings = stairs_slice_settings(_base_config(episodes=7))
        self.assertEqual(settings["episodes"], 100)
        override = stairs_slice_settings(
            _base_config(episodes=7, stairs_slice={"episodes": 50})
        )
        self.assertEqual(override["episodes"], 50)

    def test_a_disabled_block_leaves_the_slice_out_of_the_schedule(self) -> None:
        settings = stairs_slice_settings(_base_config(stairs_slice={"enabled": False}))
        self.assertFalse(settings["enabled"])

    def test_a_disabled_block_is_inert_rather_than_validated(self) -> None:
        # Turning the slice off must never be harder than leaving it on, so a stale task
        # id or episode count in a disabled block is ignored instead of refusing the run.
        settings = stairs_slice_settings(
            _base_config(
                stairs_slice={
                    "enabled": False,
                    "task_id": "Unitree-G1-Waves",
                    "episodes": 0,
                }
            )
        )
        self.assertFalse(settings["enabled"])

    def test_replaces_mixed_is_a_config_value_and_defaults_to_alongside(self) -> None:
        alongside = stairs_slice_settings(_base_config(stairs_slice={"enabled": True}))
        replacing = stairs_slice_settings(
            _base_config(stairs_slice={"replaces_mixed": True})
        )
        self.assertFalse(alongside["replaces_mixed"])
        self.assertTrue(replacing["replaces_mixed"])

    def test_a_non_stairs_task_is_refused(self) -> None:
        for task_id in ("Unitree-G1-Rough", "Unitree-G1-Waves", "Unitree-G1-Nonsense"):
            with self.subTest(task_id=task_id), self.assertRaises(ValueError):
                stairs_slice_settings(_base_config(stairs_slice={"task_id": task_id}))

    def test_a_noisy_stairs_mode_is_still_a_stairs_task(self) -> None:
        settings = stairs_slice_settings(
            _base_config(stairs_slice={"task_id": "Unitree-G1-Stairs-Clean"})
        )
        self.assertEqual(settings["task_id"], "Unitree-G1-Stairs-Clean")

    def test_a_non_positive_episode_count_or_interval_is_refused(self) -> None:
        for block in ({"episodes": 0}, {"episodes": -1}, {"interval_transitions": 0}):
            with self.subTest(block=block), self.assertRaises(ValueError):
                stairs_slice_settings(_base_config(stairs_slice=block))

    def test_an_unknown_key_is_refused_rather_than_ignored(self) -> None:
        with self.assertRaises(ValueError):
            stairs_slice_settings(_base_config(stairs_slice={"enable": True}))

    def test_a_non_mapping_block_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            stairs_slice_settings(_base_config(stairs_slice=True))


class StairsTerrainIdentityTests(unittest.TestCase):
    """Catches a slice that reports stairs while the simulator built something else.

    The identity is read from the RESOLVED config, so a task registration change, a
    filter that stopped filtering, or a curriculum that stayed on all fail here rather
    than being written into a report as a stairs number.
    """

    def test_the_identity_records_the_resolved_stairs_grid(self) -> None:
        identity = stairs_terrain_identity(_stairs_env(), STAIRS_SLICE_TASK_ID)
        self.assertEqual(identity["task_id"], STAIRS_SLICE_TASK_ID)
        self.assertEqual(identity["families"], ["stairs"])
        self.assertEqual(
            [entry["name"] for entry in identity["sub_terrains"]],
            ["pyramid_stairs", "pyramid_stairs_inv"],
        )
        self.assertEqual(identity["num_rows"], 10)
        self.assertEqual(identity["num_cols"], 20)
        self.assertEqual(identity["seed"], 0)
        self.assertEqual(identity["difficulty_range"], [0.0, 1.0])
        self.assertFalse(identity["generator_curriculum"])
        self.assertFalse(identity["terrain_levels_curriculum"])
        self.assertEqual(len(identity["sha256"]), 64)

    def test_a_different_grid_gets_a_different_digest(self) -> None:
        first = stairs_terrain_identity(_stairs_env(), STAIRS_SLICE_TASK_ID)
        same = stairs_terrain_identity(_stairs_env(), STAIRS_SLICE_TASK_ID)
        wider = stairs_terrain_identity(_stairs_env(num_cols=21), STAIRS_SLICE_TASK_ID)
        self.assertEqual(first["sha256"], same["sha256"])
        self.assertNotEqual(first["sha256"], wider["sha256"])

    def test_a_grid_carrying_a_non_stairs_cell_is_refused(self) -> None:
        env = _stairs_env(
            sub_terrains={
                "pyramid_stairs": SimpleNamespace(proportion=0.5),
                "pyramid_slope": SimpleNamespace(proportion=0.5),
            }
        )
        with self.assertRaises(ValueError) as caught:
            stairs_terrain_identity(env, STAIRS_SLICE_TASK_ID)
        self.assertIn("rather than stairs alone", str(caught.exception))

    def test_a_live_terrain_levels_curriculum_is_refused(self) -> None:
        env = _stairs_env(curriculum={"terrain_levels": object()})
        with self.assertRaises(ValueError):
            stairs_terrain_identity(env, STAIRS_SLICE_TASK_ID)

    def test_a_live_generator_curriculum_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            stairs_terrain_identity(
                _stairs_env(generator_curriculum=True), STAIRS_SLICE_TASK_ID
            )

    def test_an_empty_or_missing_generator_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            stairs_terrain_identity(_stairs_env(sub_terrains={}), STAIRS_SLICE_TASK_ID)
        bare = SimpleNamespace(
            env=SimpleNamespace(cfg=SimpleNamespace(scene=None, curriculum={}))
        )
        with self.assertRaises(ValueError):
            stairs_terrain_identity(bare, STAIRS_SLICE_TASK_ID)

    @unittest.skipUnless(HAS_MJLAB, "reading the registered stairs task needs mjlab")
    def test_the_registered_stairs_task_resolves_to_a_stairs_only_grid(self) -> None:
        # The slice runs on the registered task, so what that task resolves to is part of
        # the contract. This mirrors `build_mjlab_env(curriculum=False)`'s mutation without
        # compiling a model: drop the generator curriculum and the promotion term.
        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from mjlab.tasks.registry import list_tasks, load_env_cfg

        self.assertIn(STAIRS_SLICE_TASK_ID, list_tasks())
        config = load_env_cfg(STAIRS_SLICE_TASK_ID, play=False)
        generator = config.scene.terrain.terrain_generator
        generator.curriculum = False
        if isinstance(config.curriculum, dict):
            config.curriculum.pop("terrain_levels", None)
        identity = stairs_terrain_identity(
            SimpleNamespace(cfg=config), STAIRS_SLICE_TASK_ID
        )
        self.assertEqual(identity["families"], ["stairs"])
        self.assertTrue(identity["sub_terrains"])
        self.assertEqual(identity["difficulty_range"], [0.0, 1.0])


class ActionSupportRecordTests(unittest.TestCase):
    """Catches a slice number tabulated without the box that produced it.

    Distances, saturation fractions and returns all move when the action support moves,
    so a report that does not carry the box cannot be placed on any axis.
    """

    def test_the_record_carries_the_selected_rom_capped_box(self) -> None:
        support = resolve_action_bounds({"rule": "rom_capped", "cap": 2.0}, 29)
        record = action_support_record(support)
        self.assertEqual(record["rule"], "rom_capped")
        self.assertEqual(record["cap"], 2.0)
        self.assertFalse(record["is_unit_box"])
        self.assertEqual(record["action_dim"], 29)
        self.assertEqual(len(record["lower"]), 29)
        self.assertEqual(len(record["upper"]), 29)
        self.assertEqual(len(record["joint_order"]), 29)
        self.assertEqual(record["lower"], list(support.lower))
        self.assertEqual(record["upper"], list(support.upper))

    def test_the_unit_box_says_so(self) -> None:
        record = action_support_record(resolve_action_bounds(1.0, 29))
        self.assertTrue(record["is_unit_box"])
        self.assertEqual(record["mean_diameter"], 2.0)
        self.assertEqual(record["config"], 1.0)

    def test_the_record_is_json_serialisable(self) -> None:
        record = action_support_record(
            resolve_action_bounds({"rule": "rom_capped", "cap": 2.0}, 29)
        )
        self.assertEqual(
            json.loads(json.dumps(record, sort_keys=True))["rule"], "rom_capped"
        )


class StairsSliceEvaluationTests(unittest.TestCase):
    """Catches the slice drifting off the environment and the protocol it was fixed at.

    The slice reuses `evaluate`, so the ODE lock, the command seed, one episode per
    environment and `teacher_queries: 0` come from there. What this class pins is the
    environment it hands `evaluate`, and the identity fields the report must carry.
    """

    def _runner(
        self,
        directory: str,
        *,
        settings: dict[str, Any],
        evaluate: Mock,
        families: tuple[str, ...] = ("stairs", "slopes", "rough", "waves"),
    ) -> Any:
        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = _base_config()
        runner.families = families
        runner.support = resolve_action_bounds({"rule": "rom_capped", "cap": 2.0}, 29)
        runner.trainer = SimpleNamespace(global_transitions=12)
        runner.log_dir = Path(directory)
        runner.logger = SimpleNamespace(log=Mock(), run_id=None)
        runner.stairs_slice = settings
        runner.evaluate = evaluate
        return runner

    def _evaluate_mock(self) -> Mock:
        evaluate = Mock()

        def evaluate_once(episodes, *, eval_env, report_filename):
            return {
                "episodes": episodes,
                "evaluation_objective": "task_only",
                "teacher_queries": 0,
                "sampler": "ode",
                "terrain_curriculum": False,
                "episode_length_mean": 118.5,
                "report_filename": report_filename,
            }

        evaluate.side_effect = evaluate_once
        return evaluate

    def test_the_slice_evaluates_on_the_registered_stairs_task_with_fixed_terrain(
        self,
    ) -> None:
        evaluate = self._evaluate_mock()
        slice_env = SimpleNamespace(
            env=SimpleNamespace(cfg=_stairs_cfg()), close=Mock()
        )
        settings = stairs_slice_settings(_base_config())
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(directory, settings=settings, evaluate=evaluate)
            with (
                patch(
                    "scaldp.envs.mjlab.build_mjlab_env", return_value=slice_env
                ) as build,
                patch("scaldp.training_eval.training.release_cached_memory"),
            ):
                report = runner.evaluate_stairs_slice(Path(directory) / "model_12.pt")
            written = json.loads(
                (Path(directory) / "stairs_slice_12.json").read_text(encoding="utf-8")
            )

        build.assert_called_once_with(
            "Unitree-G1-Stairs",
            100,
            "cpu",
            0,
            curriculum=False,
            capture_twist_snapshot=True,
        )
        evaluate.assert_called_once_with(
            100, eval_env=slice_env, report_filename="stairs_slice_12.json"
        )
        slice_env.close.assert_called_once_with()
        self.assertEqual(report["schema_version"], STAIRS_SLICE_SCHEMA_VERSION)
        self.assertEqual(report["evidence_role"], "fixed_stairs_slice")
        self.assertTrue(report["stairs_slice"])
        self.assertEqual(report["task_id"], "Unitree-G1-Stairs")
        self.assertEqual(report["episodes"], 100)
        self.assertEqual(report["teacher_queries"], 0)
        self.assertEqual(report["evaluation_objective"], "task_only")
        self.assertEqual(report["sampler"], "ode")
        self.assertEqual(report["command_seed"], 0)
        self.assertEqual(report["terrain_seed"], 0)
        self.assertFalse(report["terrain_levels_curriculum"])
        self.assertEqual(written, report)

    def test_the_report_names_the_task_interpretation_and_refuses_the_stairs_only_reading(
        self,
    ) -> None:
        evaluate = self._evaluate_mock()
        slice_env = SimpleNamespace(
            env=SimpleNamespace(cfg=_stairs_cfg()), close=Mock()
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(
                directory,
                settings=stairs_slice_settings(_base_config()),
                evaluate=evaluate,
            )
            with (
                patch("scaldp.envs.mjlab.build_mjlab_env", return_value=slice_env),
                patch("scaldp.training_eval.training.release_cached_memory"),
            ):
                report = runner.evaluate_stairs_slice(None)
            written = (Path(directory) / "stairs_slice_12.json").read_text(
                encoding="utf-8"
            )

        interpretation = report["task_interpretation"]
        self.assertEqual(
            list(interpretation),
            [
                "name",
                "slice_task_id",
                "training_task_id",
                "relation",
                "student_families",
                "stairs_only_student",
            ],
        )
        self.assertEqual(
            interpretation,
            {
                "name": "registered_stairs_read_of_a_mixed_student",
                "slice_task_id": "Unitree-G1-Stairs",
                "training_task_id": "Unitree-G1-Rough",
                "relation": "the slice task is the training recipe filtered to its stairs sub-terrains",
                "student_families": ["stairs", "slopes", "rough", "waves"],
                "stairs_only_student": False,
            },
        )
        self.assertEqual(written, json.dumps(report, indent=2, sort_keys=True) + "\n")

    def test_the_report_names_a_stairs_only_student_from_the_exact_family_tuple(
        self,
    ) -> None:
        evaluate = self._evaluate_mock()
        slice_env = SimpleNamespace(
            env=SimpleNamespace(cfg=_stairs_cfg()), close=Mock()
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(
                directory,
                settings=stairs_slice_settings(_base_config()),
                evaluate=evaluate,
                families=("stairs",),
            )
            with (
                patch("scaldp.envs.mjlab.build_mjlab_env", return_value=slice_env),
                patch("scaldp.training_eval.training.release_cached_memory"),
            ):
                report = runner.evaluate_stairs_slice(None)

        self.assertEqual(
            report["task_interpretation"],
            {
                "name": "registered_stairs_read_of_a_stairs_only_student",
                "slice_task_id": "Unitree-G1-Stairs",
                "training_task_id": "Unitree-G1-Rough",
                "relation": "the slice task is the training recipe filtered to its stairs sub-terrains",
                "student_families": ["stairs"],
                "stairs_only_student": True,
            },
        )

    def test_the_report_carries_the_terrain_identity_and_the_action_support(
        self,
    ) -> None:
        evaluate = self._evaluate_mock()
        slice_env = SimpleNamespace(
            env=SimpleNamespace(cfg=_stairs_cfg()), close=Mock()
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(
                directory,
                settings=stairs_slice_settings(_base_config()),
                evaluate=evaluate,
            )
            with (
                patch("scaldp.envs.mjlab.build_mjlab_env", return_value=slice_env),
                patch("scaldp.training_eval.training.release_cached_memory"),
            ):
                report = runner.evaluate_stairs_slice(Path(directory) / "model_12.pt")

        self.assertEqual(report["terrain_identity"]["families"], ["stairs"])
        self.assertEqual(len(report["terrain_identity"]["sha256"]), 64)
        self.assertEqual(report["action_support"]["rule"], "rom_capped")
        self.assertEqual(report["action_support"]["cap"], 2.0)
        self.assertEqual(report["checkpoint"], str(Path(directory) / "model_12.pt"))
        self.assertEqual(
            report["output"], str(Path(directory) / "stairs_slice_12.json")
        )
        self.assertEqual(report["log_dir"], str(Path(directory)))

    def test_a_grid_that_is_not_stairs_refuses_before_a_number_is_produced(
        self,
    ) -> None:
        evaluate = self._evaluate_mock()
        wrong = SimpleNamespace(
            env=SimpleNamespace(
                cfg=_stairs_cfg(
                    sub_terrains={"random_rough": SimpleNamespace(proportion=1.0)}
                )
            ),
            close=Mock(),
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(
                directory,
                settings=stairs_slice_settings(_base_config()),
                evaluate=evaluate,
            )
            with (
                patch("scaldp.envs.mjlab.build_mjlab_env", return_value=wrong),
                patch("scaldp.training_eval.training.release_cached_memory"),
                self.assertRaises(ValueError),
            ):
                runner.evaluate_stairs_slice(None)
        evaluate.assert_not_called()
        wrong.close.assert_called_once_with()

    def test_a_disabled_slice_builds_nothing(self) -> None:
        evaluate = self._evaluate_mock()
        settings = stairs_slice_settings(_base_config(stairs_slice={"enabled": False}))
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(directory, settings=settings, evaluate=evaluate)
            with patch("scaldp.envs.mjlab.build_mjlab_env") as build:
                self.assertIsNone(runner.evaluate_stairs_slice(None))
        build.assert_not_called()
        evaluate.assert_not_called()


class StairsSliceScheduleTests(unittest.TestCase):
    """Catches the slice changing when or whether the mixed evaluation runs.

    The alongside-versus-replaces question is Chris's and is still open, so both answers
    have to be reachable from config alone. What must never move is the mixed evaluation
    with the slice turned off.
    """

    def _runner(self, directory: str, settings: dict[str, Any]) -> Any:
        trainer = SimpleNamespace(global_transitions=0, iteration=0, support_restarts=0)

        runner: Any = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.env = SimpleNamespace(device=torch.device("cpu"), num_envs=4)
        runner.config = {
            "task_id": "Unitree-G1-Rough",
            "training": {
                "total_transitions": 300,
                "checkpoint_interval_transitions": 100,
                "evaluation_interval_transitions": 100,
                "video_every_n_evaluations": 1,
                "critic_boundary_restart_threshold": 1.0,
                "max_boundary_restarts": 1,
            },
            "evaluation": {"episodes": 100, "command_seed": 0, "terrain_seed": 0},
        }
        runner.trainer = trainer
        runner.log_dir = Path(directory)
        runner.logger = SimpleNamespace(log=Mock())
        runner._stop_requested = False
        runner.stairs_slice = settings

        def collect_and_update() -> dict[str, float]:
            trainer.global_transitions += 100
            trainer.iteration += 1
            return {"critic_boundary_fraction": 0.0}

        runner.collect_and_update = collect_and_update

        def save(name: str | None = None) -> Path:
            checkpoint = Path(directory) / (
                name or f"model_{trainer.global_transitions}.pt"
            )
            # Final publication copies the immutable numbered checkpoint. Give it a
            # real, small torch payload rather than a mocked path that does not exist.
            with checkpoint.open("xb") as stream:
                torch.save({"transitions": trainer.global_transitions}, stream)
            return checkpoint

        runner.save = Mock(side_effect=save)
        runner.evaluate = Mock(return_value={"episodes": 100})
        runner.evaluate_stairs_slice = Mock(
            return_value={"episodes": 100, "stairs_slice": True}
        )
        runner.record_clip = Mock(return_value=None)
        return runner

    def test_alongside_runs_both_evaluations_at_every_interval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(
                directory,
                stairs_slice_settings(_base_config()) | {"interval_transitions": 100},
            )
            result = runner.train()
            log_dir = Path(directory)
            numbered = [log_dir / f"model_{step}.pt" for step in (100, 200, 300)]
            final = log_dir / "model_final.pt"
            self.assertEqual(result, final)
            self.assertTrue(all(path.is_file() for path in numbered))
            self.assertEqual(final.read_bytes(), numbered[-1].read_bytes())
            self.assertEqual(
                torch.load(final, map_location="cpu", weights_only=False),
                {"transitions": 300},
            )
            self.assertEqual(runner.save.call_count, 3)
        self.assertEqual(runner.evaluate.call_count, 3)
        self.assertEqual(runner.evaluate_stairs_slice.call_count, 3)

    def test_replaces_mixed_swaps_the_mixed_evaluation_out_without_moving_the_cadence(
        self,
    ) -> None:
        settings = stairs_slice_settings(
            _base_config(stairs_slice={"replaces_mixed": True})
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(directory, settings | {"interval_transitions": 100})
            result = runner.train()
            self.assertEqual(result, Path(directory) / "model_final.pt")
            self.assertEqual(
                result.read_bytes(),
                (Path(directory) / "model_300.pt").read_bytes(),
            )
        runner.evaluate.assert_not_called()
        self.assertEqual(runner.evaluate_stairs_slice.call_count, 3)
        self.assertEqual(runner.record_clip.call_count, 3)

    def test_a_disabled_slice_leaves_the_mixed_evaluation_exactly_as_it_was(
        self,
    ) -> None:
        settings = stairs_slice_settings(_base_config(stairs_slice={"enabled": False}))
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(directory, settings)
            result = runner.train()
            self.assertEqual(result, Path(directory) / "model_final.pt")
            self.assertEqual(
                result.read_bytes(),
                (Path(directory) / "model_300.pt").read_bytes(),
            )
        self.assertEqual(runner.evaluate.call_count, 3)
        self.assertEqual(runner.evaluate.call_args_list[0].args, (100,))
        runner.evaluate_stairs_slice.assert_not_called()
        self.assertEqual(runner.record_clip.call_count, 3)

    def test_the_slice_keeps_its_own_interval(self) -> None:
        settings = stairs_slice_settings(_base_config()) | {"interval_transitions": 300}
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(directory, settings)
            runner.train()
        self.assertEqual(runner.evaluate.call_count, 3)
        self.assertEqual(runner.evaluate_stairs_slice.call_count, 1)

    def test_the_slice_is_handed_the_checkpoint_its_numbers_belong_to(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = self._runner(
                directory,
                stairs_slice_settings(_base_config()) | {"interval_transitions": 100},
            )
            runner.train()
        for step, call_args in zip(
            (100, 200, 300), runner.evaluate_stairs_slice.call_args_list, strict=True
        ):
            self.assertEqual(call_args.args[0], Path(directory) / f"model_{step}.pt")


if __name__ == "__main__":
    unittest.main()
