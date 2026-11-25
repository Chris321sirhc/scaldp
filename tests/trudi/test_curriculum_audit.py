from __future__ import annotations

import json
import importlib.util
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "unitree_rl_mjlab"))

try:
    import torch
    from src.tasks.velocity.mdp.command_progress import (
        commanded_speed_and_progress,
        command_progress_rate,
        progress_buffers,
    )
    from src.tasks.velocity.mdp.curriculums import (
        TerrainCurriculumAudit,
        terrain_levels_progress,
        terrain_levels_vel,
    )
    from scaldp.runs.runner import CTrudiMjlabRunner
except (
    ImportError
) as error:  # Simulator dependencies are available in the sim container.
    raise unittest.SkipTest(
        "curriculum tests run in unitree-rl-mjlab:latest"
    ) from error


class _Terrain:
    def __init__(self) -> None:
        self.terrain_levels = torch.tensor([1, 2], dtype=torch.long)
        self.max_terrain_level = 3
        self.cfg = SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0)))

    def update_env_origins(self, env_ids, move_up, move_down) -> None:
        updated = self.terrain_levels[env_ids] + move_up.long() - move_down.long()
        self.terrain_levels[env_ids] = torch.where(
            updated >= self.max_terrain_level,
            torch.zeros_like(updated),
            torch.clamp(updated, min=0),
        )


class _Scene(dict):
    def __init__(self, terrain, env_origins, robot) -> None:
        super().__init__(robot=robot)
        self.terrain = terrain
        self.env_origins = env_origins


class _Environment:
    def __init__(self) -> None:
        terrain = _Terrain()
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_link_pos_w=torch.tensor([[5.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            ),
        )
        self.scene = _Scene(terrain, torch.zeros(2, 3), robot)
        self.command_manager = SimpleNamespace(
            get_command=lambda name: torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        )
        self.max_episode_length_s = 20.0
        self.episode_length_buf = torch.tensor([17, 23], dtype=torch.long)
        self.reset_terminated = torch.tensor([True, False])
        self.reset_time_outs = torch.tensor([False, True])
        self.termination_manager = SimpleNamespace(
            get_term=lambda name: {
                "fell_over": torch.tensor([True, False]),
                "time_out": torch.tensor([False, True]),
            }[name]
        )


class CurriculumAuditTests(unittest.TestCase):
    def test_cli_exposes_the_opt_in_audit_and_iteration_bound(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "train_trudi_mjlab", ROOT / "src" / "scaldp" / "runs" / "launch_base.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        args = module.parser().parse_args(
            [
                "Unitree-G1-Stairs",
                "--config",
                "configs/trudi/stairs.yaml",
                "--curriculum-audit",
                "--d1-gate",
                "--max-iterations",
                "5",
            ]
        )

        self.assertTrue(args.curriculum_audit)
        self.assertEqual(args.max_iterations, 5)

    def test_sigterm_handler_invokes_the_python_stop_callback(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "train_trudi_mjlab", ROOT / "src" / "scaldp" / "runs" / "launch_base.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        seen: list[int] = []
        with patch.object(signal, "signal") as register:
            module.install_stop_handler(seen.append)
        handler = register.call_args.args[1]
        handler(signal.SIGTERM, None)
        self.assertEqual(seen, [signal.SIGTERM])

    def test_default_path_keeps_the_existing_rule_and_writes_nothing(self) -> None:
        env = _Environment()
        result = terrain_levels_vel(env, torch.tensor([0, 1]), "twist")

        self.assertAlmostEqual(float(result), 1.5)
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [2, 1])
        self.assertFalse(hasattr(env, "_curriculum_audit"))

    def test_runner_attaches_and_closes_the_opt_in_audit(self) -> None:
        core = SimpleNamespace()
        adapter = SimpleNamespace(
            env=core,
            num_envs=1,
            device="cpu",
            reset=lambda: (torch.zeros(1, 285), torch.zeros(1, 300)),
        )

        class _Trainer:
            def __init__(self, *_args) -> None:
                pass

            @staticmethod
            def normalize_collection(actor, critic):
                return actor, critic

        reset_audit_calls = []
        adapter.reset = lambda: (
            reset_audit_calls.append(hasattr(core, "_curriculum_audit"))
            or (torch.zeros(1, 285), torch.zeros(1, 300))
        )

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scaldp.runs.runner.create_base_trainer", _Trainer),
        ):
            runner = CTrudiMjlabRunner(
                adapter,
                {"task_id": "Unitree-G1-Stairs", "terrain_family": "stairs"},
                Path(directory),
                ROOT,
                curriculum_audit=True,
            )
            self.assertIs(core._curriculum_audit, runner.curriculum_audit)
            self.assertEqual(reset_audit_calls, [False])
            runner._detach_curriculum_audit()
            adapter.reset()
            self.assertEqual(reset_audit_calls, [False, False])
            runner._attach_curriculum_audit()
            adapter.reset()
            self.assertEqual(reset_audit_calls, [False, False, True])
            runner.close()
            self.assertTrue(
                (Path(directory) / "curriculum_audit_summary.json").is_file()
            )

    def test_interrupted_iteration_saves_numbered_checkpoint_without_final(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
            runner.log_dir = Path(directory)
            runner.config = {
                "training": {
                    "total_transitions": 10,
                    "checkpoint_interval_transitions": 100,
                    "evaluation_interval_transitions": 100,
                    "critic_boundary_restart_threshold": 1.0,
                }
            }
            runner.trainer = SimpleNamespace(global_transitions=0, iteration=0)
            runner.logger = SimpleNamespace(log=lambda *args, **kwargs: None)
            runner._stop_requested = False
            events: list[str] = []

            def collect() -> dict[str, float]:
                runner.trainer.global_transitions = 1
                runner.trainer.iteration = 1
                runner._stop_requested = True
                return {"critic_boundary_fraction": 0.0}

            def save(*_args, **_kwargs) -> Path:
                checkpoint = (
                    runner.log_dir / f"model_{runner.trainer.global_transitions}.pt"
                )
                checkpoint.write_text("numbered checkpoint", encoding="utf-8")
                events.append("save")
                return checkpoint

            runner.collect_and_update = collect
            runner.close = lambda: events.append("close")
            runner.save = save

            checkpoint = runner.train()

            self.assertEqual(checkpoint, runner.log_dir / "model_1.pt")
            self.assertEqual(events, ["close", "save"])
            self.assertEqual(
                checkpoint.read_text(encoding="utf-8"), "numbered checkpoint"
            )
            self.assertFalse((runner.log_dir / "model_final.pt").exists())

    def test_iteration_cap_before_target_stays_numbered_and_target_publishes_final(
        self,
    ) -> None:
        for target, expected_name in ((10, "model_1.pt"), (1, "model_final.pt")):
            with (
                self.subTest(target=target),
                tempfile.TemporaryDirectory() as directory,
            ):
                runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
                runner.log_dir = Path(directory)
                runner.config = {
                    "training": {
                        "total_transitions": target,
                        "checkpoint_interval_transitions": 100,
                        "evaluation_interval_transitions": 100,
                        "critic_boundary_restart_threshold": 1.0,
                    }
                }
                runner.trainer = SimpleNamespace(global_transitions=0, iteration=0)
                runner.logger = SimpleNamespace(log=lambda *args, **kwargs: None)
                runner._stop_requested = False

                def collect() -> dict[str, float]:
                    runner.trainer.global_transitions = 1
                    runner.trainer.iteration = 1
                    return {"critic_boundary_fraction": 0.0}

                def save(*_args, **_kwargs) -> Path:
                    checkpoint = (
                        runner.log_dir / f"model_{runner.trainer.global_transitions}.pt"
                    )
                    checkpoint.write_text("numbered checkpoint", encoding="utf-8")
                    return checkpoint

                runner.collect_and_update = collect
                runner.save = save

                result = runner.train(max_iterations=1)

                self.assertEqual(result, runner.log_dir / expected_name)
                self.assertTrue((runner.log_dir / "model_1.pt").is_file())
                self.assertEqual(
                    (runner.log_dir / "model_1.pt").read_text(encoding="utf-8"),
                    "numbered checkpoint",
                )
                self.assertEqual(
                    (runner.log_dir / "model_final.pt").is_file(), target == 1
                )

    def test_audit_records_reset_values_and_numeric_aggregates(self) -> None:
        env = _Environment()
        with tempfile.TemporaryDirectory() as directory:
            audit = TerrainCurriculumAudit(
                Path(directory) / "curriculum_audit.jsonl",
                "Unitree-G1-Stairs",
                "stairs",
            )
            env._curriculum_audit = audit
            terrain_levels_vel(env, torch.tensor([0, 1]), "twist")
            metrics = audit.consume_metrics()
            audit.close()
            rows = [
                json.loads(line)
                for line in (Path(directory) / "curriculum_audit.jsonl")
                .read_text()
                .splitlines()
            ]
            summary = json.loads(
                (Path(directory) / "curriculum_audit_summary.json").read_text()
            )

        self.assertEqual(
            rows[0],
            {
                "task": "Unitree-G1-Stairs",
                "family": "stairs",
                "env_id": 0,
                "row_before": 1,
                "row_after": 2,
                "distance": 5.0,
                "command_distance_threshold": 10.0,
                "terrain_maximum": 3,
                "move_up": True,
                "move_down": False,
                "episode_steps": 17,
                "terminated": True,
                "truncated": False,
                "termination_cause": "fell_over",
                "replay_consistent": True,
            },
        )
        self.assertEqual(rows[1]["termination_cause"], "time_out")
        self.assertEqual(metrics["curriculum_audit/resets"], 2.0)
        self.assertEqual(metrics["curriculum_audit/terrain_maximum"], 3.0)
        self.assertEqual(metrics["curriculum_audit/move_up"], 1.0)
        self.assertEqual(metrics["curriculum_audit/move_down"], 1.0)
        self.assertEqual(metrics["curriculum_audit/terminated"], 1.0)
        self.assertEqual(metrics["curriculum_audit/truncated"], 1.0)
        self.assertEqual(metrics["curriculum_audit/termination_cause/fell_over"], 1.0)
        self.assertEqual(metrics["curriculum_audit/termination_cause/time_out"], 1.0)
        self.assertEqual(metrics["curriculum_audit/replay_consistency"], 2.0)
        self.assertEqual(metrics["curriculum_audit/row_before/1"], 1.0)
        self.assertEqual(metrics["curriculum_audit/row_after/2"], 1.0)
        self.assertEqual(summary["reset_count"], 2)
        self.assertEqual(summary["terrain_maximum"], 3)
        self.assertEqual(summary["move_up_count"], 1)
        self.assertEqual(summary["move_down_count"], 1)
        self.assertEqual(summary["row_before_occupancy"], {"1": 1, "2": 1})
        self.assertEqual(summary["row_after_occupancy"], {"1": 1, "2": 1})
        self.assertEqual(summary["replay_consistency_count"], 2)

    def test_top_row_promotion_randomization_is_replay_valid(self) -> None:
        env = _Environment()
        env.scene.terrain.terrain_levels[:] = 2
        env.scene["robot"].data.root_link_pos_w[:, :2] = torch.tensor(
            [[5.0, 0.0], [5.0, 0.0]]
        )
        with tempfile.TemporaryDirectory() as directory:
            audit = TerrainCurriculumAudit(
                Path(directory) / "curriculum_audit.jsonl",
                "Unitree-G1-Stairs",
                "stairs",
            )
            env._curriculum_audit = audit
            terrain_levels_vel(env, torch.tensor([0, 1]), "twist")
            audit.close()
            rows = [
                json.loads(line)
                for line in (Path(directory) / "curriculum_audit.jsonl")
                .read_text()
                .splitlines()
            ]

        self.assertEqual([row["row_after"] for row in rows], [0, 0])
        self.assertTrue(all(row["replay_consistent"] for row in rows))

    def test_invalid_ordinary_transition_is_not_replay_valid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            audit = TerrainCurriculumAudit(
                Path(directory) / "curriculum_audit.jsonl",
                "Unitree-G1-Stairs",
                "stairs",
            )
            audit.record(
                env_ids=torch.tensor([0]),
                row_before=torch.tensor([1]),
                row_after=torch.tensor([0]),
                distance=torch.tensor([0.0]),
                command_distance_threshold=torch.tensor([1.0]),
                terrain_maximum=3,
                move_up=torch.tensor([True]),
                move_down=torch.tensor([False]),
                episode_steps=torch.tensor([1]),
                terminated=torch.tensor([True]),
                truncated=torch.tensor([False]),
                termination_cause=["fell_over"],
            )
            audit.close()
            row = json.loads(
                (Path(directory) / "curriculum_audit.jsonl").read_text().splitlines()[0]
            )

        self.assertFalse(row["replay_consistent"])

    def test_campaign_env_maps_the_four_terrains_to_their_task_defaults(self) -> None:
        # Batch D (plan 06-code) migrated the one-off kit-trudi-audit.sbatch to the
        # 2026-08-21-trudi-audit campaign: the launcher's closed TRUDI_AUDIT_TASK
        # selector is now the .env's four array cells, run through the shared
        # containers/kit/train.sbatch. The old launcher's fail-closed task guard is now
        # train.sbatch's fail-closed campaign validation, checked in
        # tests/test_kit_campaign_launchers.py.
        env_file = ROOT / "containers/kit/campaigns/2026-08-21-trudi-audit.env"
        self.assertFalse((ROOT / "containers/kit-trudi-audit.sbatch").exists())
        self.assertIn('export RUN_ALGO="trudi-base"', env_file.read_text())

        values: dict[str, str] = {}
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            key, _, val = stripped.partition("=")
            values[key.removeprefix("export ").strip()] = val.strip().strip('"')

        self.assertRegex(values["CAMPAIGN"], r"^\d{4}-\d{2}-\d{2}-[a-z0-9-]+$")
        self.assertEqual(values["ENTRY_POINT"], "train_trudi_mjlab.py")
        self.assertEqual(values["NUM_ENVS"], "2048")
        self.assertIn("--curriculum-audit", values["ARGS"])
        self.assertIn("--max-iterations 5", values["ARGS"])

        expected = {
            "0": ("Unitree-G1-Stairs", "configs/trudi/stairs.yaml"),
            "1": ("Unitree-G1-Slopes", "configs/trudi/slopes.yaml"),
            "2": ("Unitree-G1-RandomRough", "configs/trudi/rough.yaml"),
            "3": ("Unitree-G1-Waves", "configs/trudi/waves.yaml"),
        }
        for cell, (task, config) in expected.items():
            task_key = "TASK" if cell == "0" else f"CELL_{cell}_TASK"
            config_key = "CONFIG" if cell == "0" else f"CELL_{cell}_CONFIG"
            self.assertEqual(values[task_key], task)
            self.assertEqual(values[config_key], config)
            self.assertTrue((ROOT / config).is_file())

    def test_shared_launcher_initializes_its_site_from_another_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            scripts = repo / "containers"
            scripts.mkdir(parents=True)
            for name in ("kit-launch-common.sh", "site-profile.sh", "kit-env.sh"):
                shutil.copy2(ROOT / "containers" / name, scripts / name)
            (scripts / "kit-preflight.sh").write_text("exit 0\n")
            scratch = root / "scratch"
            (repo / "site.env").write_text(f'SITE_SCRATCH="{scratch}"\nWANDB_MODE=offline\n')
            result = subprocess.run(
                ["bash", "-c", '. "$REPO/containers/kit-launch-common.sh"; kit_launch_init'],
                cwd=root,
                env={"REPO": str(repo), "SITE": "external", "HOME": tmp, "PATH": "/usr/bin:/bin"},
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((scratch / "scaldp-logs").is_dir())
            self.assertTrue((scratch / "cache").is_dir())


class _ProgressTerrain:
    """Terrain fake whose row bound is high enough to see ±1 moves."""

    def __init__(self, levels: list[int]) -> None:
        self.terrain_levels = torch.tensor(levels, dtype=torch.long)
        self.max_terrain_level = max(levels) + 2
        self.cfg = SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0)))

    def update_env_origins(self, env_ids, move_up, move_down) -> None:
        updated = self.terrain_levels[env_ids] + move_up.long() - move_down.long()
        self.terrain_levels[env_ids] = torch.clamp(updated, min=0)


class _ProgressEnvironment:
    """ManagerBasedRlEnv fake for `terrain_levels_progress` and its metric.

    Each episode quantity is set directly through the accumulator state the
    metric term owns (`progress_buffers`), the way a real run integrates them
    step by step before `_reset_idx` calls the curriculum.
    """

    def __init__(
        self,
        levels: list[int],
        *,
        terminated: list[bool],
        timed_out: list[bool],
        progress: list[float],
        path: list[float],
        lin_vel: torch.Tensor | None = None,
        term_masks: dict[str, list[bool]] | None = None,
    ) -> None:
        count = len(levels)
        self.scene = _Scene(
            _ProgressTerrain(levels),
            torch.zeros(count, 3),
            SimpleNamespace(
                data=SimpleNamespace(
                    root_link_pos_w=torch.zeros(count, 3),
                    root_link_lin_vel_b=(
                        lin_vel if lin_vel is not None else torch.zeros(count, 6)
                    ),
                )
            ),
        )
        self.command_manager = SimpleNamespace(
            get_command=lambda name: torch.tensor([[1.0, 0.0, 0.0]] * count)
        )
        self.num_envs = count
        self.device = "cpu"
        self.step_dt = 0.02
        self.max_episode_length_s = 20.0
        self.episode_length_buf = torch.full((count,), 999, dtype=torch.long)
        self.reset_terminated = torch.tensor(terminated)
        self.reset_time_outs = torch.tensor(timed_out)
        masks = (
            dict(term_masks)
            if term_masks is not None
            else {"fell_over": terminated, "time_out": timed_out}
        )
        self.termination_manager = SimpleNamespace(
            get_term=lambda name: torch.tensor(masks[name])
        )
        state = progress_buffers(self)
        state["command_progress"] = torch.tensor(progress)
        state["commanded_path"] = torch.tensor(path)


class TerrainLevelsProgressTests(unittest.TestCase):
    """The slopes rule of scaldp plan 2026-10-27 §1, on fake envs.

    `terrain_levels_progress` replaces the 4 m displacement test for slopes
    only; every table row is checked here, plus the accumulator contract the
    metric term and the first-episode guard rely on.
    """

    def test_projection_helper_covers_forward_sideways_backward_and_zero(self) -> None:
        command = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [3.0, 4.0]]
        )
        velocity = torch.tensor(
            [[2.0, 0.0], [0.0, 3.0], [-1.5, 0.0], [5.0, 5.0], [3.0, 4.0]]
        )
        speed, rate = commanded_speed_and_progress(command, velocity)

        self.assertTrue(torch.allclose(speed, torch.tensor([1.0, 1.0, 1.0, 0.0, 5.0])))
        # Forward tracking doubles the projection; sideways contributes none;
        # backward is signed negative; a zero command defines no direction, so
        # the rate is exactly zero, never NaN; a 3-4-5 command projects onto 5.
        self.assertTrue(
            torch.allclose(rate, torch.tensor([2.0, 0.0, -1.5, 0.0, 5.0]))
        )

    def test_rule_truth_table_moves_each_row_exactly_once(self) -> None:
        path = 10.0
        env = _ProgressEnvironment(
            levels=[4] * 9,
            terminated=[True, True, False, False, False, False, False, False, False],
            timed_out=[False, True, True, True, True, True, True, True, False],
            progress=[
                10.0,  # 0: fell over at efficiency 1.0 -> demote anyway
                10.0,  # 1: illegal contact at efficiency 1.0 -> demote anyway
                0.0,  # 2: commanded path below the 1e-3 floor -> stay, null
                8.3,  # 3: time-out at exactly 0.83 -> promote
                8.29,  # 4: time-out just below -> stay
                3.0,  # 5: time-out at exactly 0.30 -> stay (not < 0.30)
                2.99,  # 6: just below -> demote
                -4.0,  # 7: walked backwards -> demote
                5.0,  # 8: no time-out, mid band -> stay
            ],
            path=[10.0, 10.0, 0.0005] + [path] * 6,
            term_masks={
                "fell_over": [True, False, False, False, False, False, False, False, False],
                "illegal_contact": [False, True, False, False, False, False, False, False, False],
                "time_out": [False, True, True, True, True, True, True, True, False],
            },
        )
        before = env.scene.terrain.terrain_levels.clone()
        with tempfile.TemporaryDirectory() as directory:
            audit = TerrainCurriculumAudit(
                Path(directory) / "curriculum_audit.jsonl",
                "Unitree-Go2-Slopes-G1Cmd-FwdScan",
                "slopes",
            )
            env._curriculum_audit = audit
            terrain_levels_progress(env, torch.arange(env.num_envs), "twist")
            audit.close()
            rows = [
                json.loads(line)
                for line in (Path(directory) / "curriculum_audit.jsonl")
                .read_text()
                .splitlines()
            ]

        after = env.scene.terrain.terrain_levels
        expected_up = [False] * 9
        expected_up[3] = True
        expected_down = [True, True] + [False] * 4 + [True, True, False]
        self.assertTrue(
            torch.equal(after > before, torch.tensor(expected_up)),
            f"promotions: {(after > before).tolist()}",
        )
        self.assertTrue(
            torch.equal(after < before, torch.tensor(expected_down)),
            f"demotions: {(after < before).tolist()}",
        )
        for row in rows:
            self.assertFalse(row["move_up"] and row["move_down"])
            self.assertIn(row["row_after"] - row["row_before"], (-1, 0, 1))
        # The null-efficiency row records null, not zero.
        self.assertIsNone(rows[2]["command_progress_efficiency"])
        self.assertAlmostEqual(rows[2]["commanded_path"], 0.0005, places=9)

    def test_promotion_requires_a_time_out(self) -> None:
        high = _ProgressEnvironment(
            levels=[4, 4],
            terminated=[False, False],
            timed_out=[True, False],
            progress=[10.0, 10.0],
            path=[10.0, 10.0],
        )
        terrain_levels_progress(high, torch.arange(2), "twist")
        self.assertEqual(
            high.scene.terrain.terrain_levels.tolist(), [5, 4],
            "efficiency 1.0 without a time-out must stay",
        )

    def test_metric_integrates_once_per_step_and_reset_clears_only_selected(
        self,
    ) -> None:
        env = _ProgressEnvironment(
            levels=[4, 4],
            terminated=[False, True],
            timed_out=[True, False],
            progress=[0.0, 0.0],
            path=[0.0, 0.0],
            lin_vel=torch.tensor(
                [[2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
            ),
        )
        state = progress_buffers(env)

        rate = command_progress_rate(env, "twist")
        # One call is one step: dt-scaled speed and rate enter each accumulator
        # exactly once, and the instantaneous rate is returned for the manager.
        self.assertTrue(torch.allclose(rate, torch.tensor([2.0, 1.0])))
        self.assertTrue(
            torch.allclose(state["command_progress"], torch.tensor([0.04, 0.02]))
        )
        self.assertTrue(
            torch.allclose(state["commanded_path"], torch.tensor([0.02, 0.02]))
        )

        command_progress_rate(env, "twist")
        terrain_levels_progress(env, torch.tensor([0]), "twist")
        # Env 0 was read and cleared; env 1 keeps its episode integral.
        self.assertTrue(
            torch.equal(state["command_progress"], torch.tensor([0.0, 0.04]))
        )
        self.assertTrue(
            torch.equal(state["commanded_path"], torch.tensor([0.0, 0.04]))
        )

        # The next episode of env 0 starts from zero, not from a leak.
        command_progress_rate(env, "twist")
        self.assertTrue(
            torch.allclose(state["command_progress"], torch.tensor([0.04, 0.06]))
        )

    def test_zero_command_aggregates_count_only_valid_episodes(self) -> None:
        env = _ProgressEnvironment(
            levels=[4, 4],
            terminated=[False, False],
            timed_out=[True, True],
            progress=[9.0, 0.0],
            path=[10.0, 0.0],
        )
        with tempfile.TemporaryDirectory() as directory:
            audit = TerrainCurriculumAudit(
                Path(directory) / "curriculum_audit.jsonl",
                "Unitree-Go2-Slopes-G1Cmd-FwdScan",
                "slopes",
            )
            env._curriculum_audit = audit
            terrain_levels_progress(env, torch.arange(2), "twist")
            metrics = audit.consume_metrics()
            audit.close()
            rows = [
                json.loads(line)
                for line in (Path(directory) / "curriculum_audit.jsonl")
                .read_text()
                .splitlines()
            ]

        self.assertAlmostEqual(rows[0]["command_progress_efficiency"], 0.9, places=6)
        self.assertIsNone(rows[1]["command_progress_efficiency"])
        self.assertEqual(rows[1]["command_progress"], 0.0)
        self.assertEqual(rows[1]["commanded_path"], 0.0)
        # Progress rows carry no displacement threshold; that key belongs to
        # the old rule's records.
        self.assertNotIn("command_distance_threshold", rows[0])
        self.assertEqual(metrics["curriculum_audit/command_progress_efficiency_valid"], 1.0)
        self.assertAlmostEqual(
            metrics["curriculum_audit/command_progress_efficiency_mean"], 0.9, places=6
        )
        self.assertEqual(metrics["curriculum_audit/command_progress_mean"], 4.5)
        self.assertEqual(metrics["curriculum_audit/commanded_path_mean"], 5.0)
        self.assertNotIn("curriculum_audit/command_distance_threshold_mean", metrics)

    def test_all_zero_command_episodes_publish_count_without_a_mean(self) -> None:
        env = _ProgressEnvironment(
            levels=[4, 4],
            terminated=[False, False],
            timed_out=[True, True],
            progress=[0.0, 0.0],
            path=[0.0, 0.0],
        )
        with tempfile.TemporaryDirectory() as directory:
            audit = TerrainCurriculumAudit(
                Path(directory) / "curriculum_audit.jsonl",
                "Unitree-Go2-Slopes-G1Cmd-FwdScan",
                "slopes",
            )
            env._curriculum_audit = audit
            terrain_levels_progress(env, torch.arange(2), "twist")
            metrics = audit.consume_metrics()
            audit.close()

        self.assertEqual(metrics["curriculum_audit/command_progress_efficiency_valid"], 0.0)
        # With no valid episode there is no efficiency mean; a zero here would
        # read as "perfect loitering", which is exactly the wrong story.
        self.assertNotIn("curriculum_audit/command_progress_efficiency_mean", metrics)

    def test_terrain_levels_vel_stays_displacement_based(self) -> None:
        # The 4 m rule keeps its shape, termination and all: env 0 of the
        # module fake walked 5 m and promotes even though it fell over.
        env = _Environment()
        result = terrain_levels_vel(env, torch.tensor([0, 1]), "twist")

        self.assertAlmostEqual(float(result), 1.5)
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [2, 1])

    def test_evaluation_metric_and_reward_share_the_one_projection(self) -> None:
        # Plan §2: the curriculum accumulator, the reward and the evaluation
        # adapter call one helper; none of them copies the formula.
        from src.tasks.velocity.mdp import command_progress as owner
        from src.tasks.velocity.mdp.rewards import command_progress_deficit
        from scaldp.envs.instrumentation import _raw_travel

        env = _ProgressEnvironment(
            [0, 0],
            terminated=[False, False],
            timed_out=[False, False],
            progress=[0.0, 0.0],
            path=[0.0, 0.0],
        )
        command = env.command_manager.get_command("twist")
        velocity = env.scene["robot"].data.root_link_lin_vel_b
        with patch.object(
            owner,
            "commanded_speed_and_progress",
            wraps=owner.commanded_speed_and_progress,
        ) as helper:
            owner.command_progress_rate(env, "twist")
            command_progress_deficit(env, "twist")
            _raw_travel(env, command, velocity)

        self.assertEqual(helper.call_count, 3)


class StudentCurriculumAuditTests(unittest.TestCase):
    """AZ WP10: the action-matching student carries the same opt-in audit.

    The mixed-family training env runs the submodule's terrain-levels
    curriculum term (the one reading `env._curriculum_audit`), so the student
    runner attaches, detaches (seeded resume) and closes the recorder exactly
    like the Base lane. A gridless task refuses: it runs no curriculum to
    audit.
    """

    def _runner(self, directory: Path):
        from scaldp.runs.action_matching_runner import (
            ActionMatchingMjlabRunner,
        )

        runner = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        core = SimpleNamespace()
        runner.env = SimpleNamespace(env=core)
        runner.config = {"task_id": "Unitree-G1-Rough", "terrain_family": "mixed"}
        runner.task = SimpleNamespace(gridless=False, task_id="Unitree-G1-Rough")
        runner.log_dir = directory
        runner._audit_target = None
        runner.curriculum_audit = None
        return runner, core

    def test_the_student_attaches_the_audit_to_the_underlying_env(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner, core = self._runner(Path(directory))
            runner._start_curriculum_audit()
            self.assertIs(core._curriculum_audit, runner.curriculum_audit)
            runner._detach_curriculum_audit()
            self.assertFalse(hasattr(core, "_curriculum_audit"))
            runner._attach_curriculum_audit()
            self.assertIs(core._curriculum_audit, runner.curriculum_audit)
            runner.close()
            self.assertTrue(
                (Path(directory) / "curriculum_audit_summary.json").is_file()
            )

    def test_a_gridless_task_refuses_the_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner, core = self._runner(Path(directory))
            runner.task = SimpleNamespace(gridless=True, task_id="Unitree-G1-Ant")
            with self.assertRaisesRegex(ValueError, "nothing to audit"):
                runner._start_curriculum_audit()
            self.assertIsNone(runner.curriculum_audit)
            self.assertFalse(hasattr(core, "_curriculum_audit"))

    def test_consume_metrics_join_the_train_loop_and_route_to_diag(self) -> None:
        from scaldp.runs.telemetry import split_metric_namespaces

        metrics = {
            "actor_loss": 0.1,
            "curriculum_audit/resets": 3.0,
            "curriculum_audit/replay_consistency": 3.0,
        }
        train, diag = split_metric_namespaces(metrics)
        self.assertEqual(train, {"actor_loss": 0.1})
        self.assertEqual(
            diag,
            {
                "curriculum_audit/resets": 3.0,
                "curriculum_audit/replay_consistency": 3.0,
            },
        )


if __name__ == "__main__":
    unittest.main()
