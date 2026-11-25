"""Seeded resume in the action-matching lane (docs/stale/resume-seed-fix.action-matching-port.md).

The action-matching trainer reuses the Base coordinator in ``trudi/runs/startup.py``
unchanged. These tests cover what the port adds: the trainer's flag and early refusals,
the runner surface the coordinator needs, a fake-env relocation through the real
``ActionMatchingMjlabRunner.seeded_startup``, and the two committed 500M seed files. The
fakes are the Base module's, so both lanes run against one model of mjlab's reset order.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from scaldp.runs import launch_action_matching as trainer_script
from .test_trudi_training_start import (
    DEFAULT_OCCUPANCY,
    FAKE_MAX_EPISODE_LENGTH,
    NUM_ENVS,
    OBS_PHASE,
    FakeMjEnv,
    FakeRunner,
    _seed_file,
)
from scaldp.runs.action_matching_runner import (
    ActionMatchingMjlabRunner,
)
from scaldp.envs.curriculum_seed import (
    KNOB,
    SEED_SCHEMA_VERSION,
    SeedWithoutResumeError,
    load_curriculum_seed,
    occupancy_assignments,
)
from scaldp.runs.startup import (
    CLOCK_MODE_RANDOMIZED,
    DIAGNOSTICS_KNOB,
    GUARD_EVIDENCE_FILENAME,
    GUARD_REASON,
    INITIAL_EPISODE_CLOCKS_CONFIG_FIELD,
    STARTUP_VERSION,
    InitialEpisodeClocksError,
    StartupCompatibilityError,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "src/scaldp/runs/launch_action_matching.py"
SEED_DIR = ROOT / "configs/trudi/curriculum-seed"
STAIRS_CONFIG = "configs/trudi/action_matching_stairs_kneeankle_box250m.yaml"
LEG_END = 250_085_376
MAIN_CHECKOUT_KIT_LOGS = ROOT.parent / "scaldp/logs/kit"


def _action_matching_runner(
    env: FakeMjEnv, *, seed: int = 0
) -> ActionMatchingMjlabRunner:
    """A real ActionMatchingMjlabRunner instance carrying the Base fake state.

    The constructor builds a trainer, teachers and an mjlab env, none of which the
    relocation reads. Bypassing it keeps every method under test the runner's own:
    the audit hooks, ``seeded_startup`` and the attribute layout the coordinator reads.
    """
    fake = FakeRunner(env)
    runner = object.__new__(ActionMatchingMjlabRunner)
    runner.env = fake.env
    runner.trainer = fake.trainer
    runner.config = dict(fake.config, seed=seed)
    for name in (
        "actor_raw",
        "critic_raw",
        "actor_obs",
        "critic_obs",
        "episode_return",
        "episode_length",
    ):
        setattr(runner, name, getattr(fake, name))
    runner.task_episode_return = torch.full((NUM_ENVS,), 3.0)
    runner.previous_labels = torch.ones(NUM_ENVS, dtype=torch.long)
    runner.curriculum_audit = None
    runner._stop_requested = False
    return runner


def _write_seed(directory: Path, occupancy: list[list[int]]) -> Path:
    path = directory / "seed.json"
    path.write_text(
        json.dumps(_seed_file(occupancy) | {"path": str(path)}), encoding="utf-8"
    )
    return path


class RunnerSurfaceTests(unittest.TestCase):
    def test_the_runner_owns_the_hooks_the_coordinator_calls(self) -> None:
        for name in (
            "_attach_curriculum_audit",
            "_detach_curriculum_audit",
            "seeded_startup",
        ):
            self.assertTrue(
                callable(getattr(ActionMatchingMjlabRunner, name, None)), name
            )
        runner = _action_matching_runner(FakeMjEnv(occupancy=DEFAULT_OCCUPANCY))
        self.assertIsNone(runner._detach_curriculum_audit())
        self.assertIsNone(runner._attach_curriculum_audit())

    def test_the_constructor_declares_no_curriculum_audit(self) -> None:
        source = (ROOT / "src/scaldp/runs/action_matching_runner.py").read_text(
            encoding="utf-8"
        )
        init = source.split("    def __init__(", 1)[1].split("\n    def ", 1)[0]
        self.assertIn("self.curriculum_audit = None", init)


class ActionMatchingRelocationTests(unittest.TestCase):
    """Fix A and Fix B through the action-matching runner, against the Base fakes."""

    def test_seeded_resume_relocates_staggers_and_resets_lane_state(self) -> None:
        env = FakeMjEnv(occupancy=DEFAULT_OCCUPANCY)
        runner = _action_matching_runner(env)
        runner.config[INITIAL_EPISODE_CLOCKS_CONFIG_FIELD] = CLOCK_MODE_RANDOMIZED
        clock_tensor = env.episode_length_buf
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = _write_seed(Path(tmp), env.occupancy)
            diagnostics = Path(tmp) / "run" / "training_start.json"
            record = runner.seeded_startup(
                environ={KNOB: str(seed_path), DIAGNOSTICS_KNOB: str(diagnostics)}
            )
            saved = json.loads(diagnostics.read_text(encoding="utf-8"))
            guard_path = diagnostics.parent / GUARD_EVIDENCE_FILENAME

            # Fix A: the curriculum term never ran, the assignment is the seed, and
            # every root stands on its seeded tile inside the reset_base range.
            self.assertEqual(env.curriculum_manager.compute_calls, 0)
            self.assertEqual(env.terrain.terrain_levels.tolist(), [0, 0, 0, 1])
            self.assertEqual(env.terrain.terrain_types.tolist(), [1, 1, 3, 2])
            data = env.scene.robot.data
            offsets = data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
            self.assertTrue(bool((offsets.abs() <= 0.5 + 1e-6).all()))
            # Relocation and observation refresh all happen here, before any action.
            self.assertEqual(
                env.order,
                ["reset_idx", "write", "forward", "update_command", "sense", "obs"],
            )
            self.assertEqual(saved["version"], STARTUP_VERSION)
            self.assertEqual(saved["measured"]["suppression_wrapper_invocations"], 1)
            self.assertTrue(saved["measured"]["normalizer_state_unchanged"])
            self.assertIn("curriculum seed applied", record["seed_note"])

            # Fix B: clocks written in place, inside the horizon, visible to the phase
            # observation, and the guard armed on the live terrain_levels term.
            clocks = record["initial_episode_clocks"]
            self.assertEqual(clocks["mode"], CLOCK_MODE_RANDOMIZED)
            self.assertIs(env.episode_length_buf, clock_tensor)
            self.assertEqual(env.episode_length_buf.tolist(), clocks["offsets"])
            self.assertTrue(
                all(0 <= value < FAKE_MAX_EPISODE_LENGTH for value in clocks["offsets"])
            )
            self.assertTrue(
                torch.equal(
                    runner.actor_raw[:, OBS_PHASE],
                    torch.tensor(clocks["offsets"], dtype=torch.float),
                )
            )
            pending = clocks["pending_envs"]
            self.assertTrue(
                pending, "the fixed startup seed should leave at least one pending env"
            )
            self.assertEqual(clocks["guard"]["evidence_path"], str(guard_path))
            guarded = env.curriculum_manager.get_term_cfg("terrain_levels").func
            guarded(env, torch.tensor(pending), command_name="twist")
            rows = [
                json.loads(line)
                for line in guard_path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(sorted(row["env"] for row in rows), sorted(pending))
        self.assertTrue(all(row["reason"] == GUARD_REASON for row in rows))

        # Lane state: the coordinator zeroes the shared accumulators, the runner zeroes
        # the two it alone keeps.
        self.assertTrue(torch.equal(runner.episode_return, torch.zeros(NUM_ENVS)))
        self.assertTrue(torch.equal(runner.episode_length, torch.zeros(NUM_ENVS)))
        self.assertTrue(torch.equal(runner.task_episode_return, torch.zeros(NUM_ENVS)))
        self.assertIsNone(runner.previous_labels)

    def test_no_knob_and_no_clocks_touches_nothing(self) -> None:
        env = FakeMjEnv(occupancy=DEFAULT_OCCUPANCY)
        runner = _action_matching_runner(env)
        before = runner.task_episode_return.clone()
        labels = runner.previous_labels
        self.assertIsNone(runner.seeded_startup(environ={}))
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(env.order, [])
        self.assertTrue(torch.equal(runner.task_episode_return, before))
        self.assertIs(runner.previous_labels, labels)

    def test_randomized_clocks_on_a_zero_transition_runner_refuse(self) -> None:
        env = FakeMjEnv(occupancy=DEFAULT_OCCUPANCY)
        runner = _action_matching_runner(env)
        runner.config[INITIAL_EPISODE_CLOCKS_CONFIG_FIELD] = CLOCK_MODE_RANDOMIZED
        runner.trainer.global_transitions = 0
        with self.assertRaisesRegex(InitialEpisodeClocksError, "fresh run"):
            runner.seeded_startup(environ={})
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(runner.task_episode_return.tolist(), [3.0] * NUM_ENVS)

    def test_a_layout_refusal_leaves_lane_state_untouched(self) -> None:
        env = FakeMjEnv(occupancy=DEFAULT_OCCUPANCY)
        runner = _action_matching_runner(env)
        runner.trainer.storage.cursor = 5
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = _write_seed(Path(tmp), env.occupancy)
            with self.assertRaisesRegex(StartupCompatibilityError, "cursor"):
                runner.seeded_startup(environ={KNOB: str(seed_path)})
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(runner.task_episode_return.tolist(), [3.0] * NUM_ENVS)
        self.assertIsNotNone(runner.previous_labels)

    def test_startup_is_deterministic_per_training_seed(self) -> None:
        offsets = []
        for seed in (0, 0, 1):
            env = FakeMjEnv(occupancy=DEFAULT_OCCUPANCY)
            runner = _action_matching_runner(env, seed=seed)
            runner.config[INITIAL_EPISODE_CLOCKS_CONFIG_FIELD] = CLOCK_MODE_RANDOMIZED
            offsets.append(
                runner.seeded_startup(environ={})["initial_episode_clocks"]["offsets"]
            )
        self.assertEqual(offsets[0], offsets[1])
        self.assertNotEqual(offsets[0], offsets[2])


class TrainerFlagTests(unittest.TestCase):
    """The trainer's flag and refusals match scripts/train_trudi_mjlab.py."""

    def _main(self, *argv: str, environ: dict[str, str] | None = None) -> str:
        environment = {key: value for key, value in os.environ.items() if key != KNOB}
        environment.update(environ or {})
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["train_trudi_action_matching.py", *argv]),
            patch.dict(os.environ, environment, clear=True),
            redirect_stdout(output),
        ):
            trainer_script.main()
        return output.getvalue()

    def test_parser_accepts_exactly_off_and_randomized(self) -> None:
        parser = trainer_script.parser()
        self.assertIsNone(parser.parse_args([]).initial_episode_clocks)
        for mode in ("off", "randomized"):
            self.assertEqual(
                parser.parse_args(
                    ["--initial-episode-clocks", mode]
                ).initial_episode_clocks,
                mode,
            )
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--initial-episode-clocks", "chaotic"])

    def test_randomized_clocks_without_resume_refuse_before_the_config_is_read(
        self,
    ) -> None:
        # A missing config path proves the order: the refusal fires, not the file error.
        with self.assertRaisesRegex(InitialEpisodeClocksError, "--resume"):
            self._main(
                "--config",
                "/nonexistent/config.yaml",
                "--initial-episode-clocks",
                "randomized",
            )

    def test_seed_knob_without_resume_refuses_before_the_config_is_read(self) -> None:
        with self.assertRaises(SeedWithoutResumeError):
            self._main(
                "--config", "/nonexistent/config.yaml", environ={KNOB: "seed.json"}
            )

    def test_off_without_resume_is_unchanged(self) -> None:
        out = self._main(
            "--config",
            str(ROOT / STAIRS_CONFIG),
            "--initial-episode-clocks",
            "off",
            "--dry-run",
        )
        self.assertIn("mode: action_matching", out)

    def test_seed_and_clocks_with_resume_pass_the_refusals(self) -> None:
        out = self._main(
            "--config",
            str(ROOT / STAIRS_CONFIG),
            "--resume",
            "model_final.pt",
            "--initial-episode-clocks",
            "randomized",
            "--dry-run",
            environ={KNOB: "seed.json"},
        )
        self.assertIn("mode: action_matching", out)

    def test_source_order_and_explicit_only_config_field(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        main = source.split("def main() -> None:", 1)[1]
        seed_at = main.index("refuse_seed_without_resume(args.resume)")
        clocks_at = main.index(
            "refuse_clocks_without_resume(args.initial_episode_clocks, args.resume)"
        )
        config_at = main.index("load_action_matching_config(args.config)")
        # The BG merge wraps the student env build in the BA training-video helper;
        # the first env construction is now the build_training_env call.
        build_at = main.index("build_training_env(")
        self.assertLess(seed_at, config_at)
        self.assertLess(clocks_at, config_at)
        self.assertLess(config_at, build_at)
        self.assertIn("if args.initial_episode_clocks is not None:", main)
        self.assertIn(
            'config["initial_episode_clocks"] = args.initial_episode_clocks', main
        )
        # The field lands before resolved_config.yaml is written.
        self.assertLess(
            main.index(
                'config["initial_episode_clocks"] = args.initial_episode_clocks'
            ),
            main.index('"resolved_config.yaml"'),
        )
        # Relocation sits between the checkpoint load and the first rollout, exactly once.
        load_at = main.index("runner.load(args.resume)")
        startup_at = main.index("runner.seeded_startup()")
        train_at = main.index("runner.train(")
        self.assertLess(load_at, startup_at)
        self.assertLess(startup_at, train_at)
        self.assertEqual(main.count("seeded_startup("), 1)
        # The knob literal stays inside trudi/.
        self.assertFalse(
            KNOB in source, "the seed knob literal must stay inside trudi/"
        )


class CommittedSeedFileTests(unittest.TestCase):
    """The two W3d 500M seeds come from each run's terminal monitor_current snapshot."""

    CELLS = {
        "kneeankle": (
            "kd-kneeankle-250m-6948951",
            [4093, 3, 0, 0, 0, 0, 0, 0, 0, 0],
            "k152etxn",
        ),
        "hiproll": (
            "kd-hiproll-250m-6948952",
            [3837, 238, 19, 2, 0, 0, 0, 0, 0, 0],
            "jne7w4f6",
        ),
    }

    def test_seed_files_load_strictly_and_expand_to_4096(self) -> None:
        for arm, (local, rows, wandb_id) in self.CELLS.items():
            with self.subTest(arm=arm):
                path = SEED_DIR / f"action_matching_stairs_{arm}_box500m_seed.json"
                seed = load_curriculum_seed(path)
                self.assertEqual(seed["schema_version"], SEED_SCHEMA_VERSION)
                self.assertEqual(seed["task_id"], "Unitree-G1-Rough")
                self.assertEqual(seed["grid_shape"], [10, 20])
                self.assertEqual(seed["num_envs"], 4096)
                self.assertEqual([sum(row) for row in seed["occupancy"]], rows)
                levels, types = occupancy_assignments(seed["occupancy"], 4096)
                self.assertEqual(len(levels), 4096)
                self.assertLess(max(types), 20)
                source = seed["source"]
                self.assertEqual(source["kind"], "monitor_current_source_occupancy")
                self.assertEqual(source["transition"], LEG_END)
                self.assertEqual(source["wandb_run_id"], wandb_id)
                self.assertEqual(
                    source["path"], f"logs/kit/{local}/monitor_current_{LEG_END}.json"
                )

    def test_seed_files_match_the_local_evidence_when_it_is_mounted(self) -> None:
        checked = 0
        for arm, (local, _rows, _wandb_id) in self.CELLS.items():
            evidence = (
                MAIN_CHECKOUT_KIT_LOGS / local / f"monitor_current_{LEG_END}.json"
            )
            if not evidence.is_file():
                continue
            import hashlib  # noqa: PLC0415

            raw = evidence.read_bytes()
            monitor = json.loads(raw)
            seed = load_curriculum_seed(
                SEED_DIR / f"action_matching_stairs_{arm}_box500m_seed.json"
            )
            self.assertEqual(seed["occupancy"], monitor["source_occupancy"])
            self.assertEqual(seed["source"]["sha256"], hashlib.sha256(raw).hexdigest())
            checked += 1
        if checked == 0:
            self.skipTest(f"local evidence not mounted under {MAIN_CHECKOUT_KIT_LOGS}")


if __name__ == "__main__":
    unittest.main()
