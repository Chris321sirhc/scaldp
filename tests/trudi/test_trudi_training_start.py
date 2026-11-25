"""Fix A startup relocation against fakes (docs/stale/resume-seed-fix.md §3).

The fakes mirror the installed mjlab 1.2.0 surface the coordinator relies on.
``_reset_idx`` calls ``curriculum_manager.compute(env_ids=...)`` BEFORE
placement, and the fake compute promotes every environment and rewrites its
origin when it is not suppressed: the same stale-root evaluation against seeded
origins that the suppression exists to prevent. Reset events have observable
root and joint effects, the robot starts from a sentinel pose, commands resample
at reset and are postprocessed from the post-reset heading, the observation
manager clears its history at reset, and every observation is derived from that
live state. The behaviour under test is the coordinator's: suppression,
ordering, RNG scope, cache refresh without statistics updates, fail-closed
validation, and the live postconditions.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from mjlab.envs.mdp import events as mdp_events

from scaldp.checkpoints.io import (
    capture_rng_state,
)
from scaldp.envs.curriculum_seed import SEED_SCHEMA_VERSION
from scaldp.runs.startup import (
    CLOCK_MODE_OFF,
    CLOCK_MODE_RANDOMIZED,
    DIAGNOSTICS_KNOB,
    GUARD_REASON,
    INITIAL_EPISODE_CLOCKS_CONFIG_FIELD,
    KNOB,
    STARTUP_VERSION,
    InitialEpisodeClocksError,
    StartupCompatibilityError,
    StartupPostconditionError,
    _install_first_episode_guard,
    apply_seeded_startup,
    maybe_seeded_startup,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "unitree_rl_mjlab"))

from src.tasks.velocity.mdp.command_progress import progress_buffers  # noqa: E402
from src.tasks.velocity.mdp.rewards import command_progress_deficit  # noqa: E402

NUM_ENVS = 4
ROWS = 3
COLUMNS = 4
ACTOR_DIM = 285
CRITIC_DIM = 300
TILE = 8.0
SENTINEL_QUAT = torch.tensor([1.0, 0.0, 0.0, 0.0])
# Actor observation layout of the fake: root xy, command (3), root yaw, a
# gait-phase column read off the live episode clock (mirroring the real
# phase observation), filler.
OBS_ROOT = slice(0, 2)
OBS_COMMAND = slice(2, 5)
OBS_YAW = 5
OBS_PHASE = 6
FAKE_MAX_EPISODE_LENGTH = 1000


def _seed_file(occupancy: list[list[int]]) -> dict:
    return {
        "schema_version": SEED_SCHEMA_VERSION,
        "source": {"kind": "test"},
        "occupancy": occupancy,
        "path": "test-seed",
    }


def _rng_state() -> list:
    return torch.get_rng_state().tolist()


def _yaw(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class FakeTerrain:
    """A ROWS x COLUMNS grid of tiles TILE metres apart; construction puts every env on (0, 0)."""

    def __init__(self) -> None:
        self.terrain_levels = torch.zeros(NUM_ENVS, dtype=torch.long)
        self.terrain_types = torch.zeros(NUM_ENVS, dtype=torch.long)
        rows = torch.arange(ROWS, dtype=torch.float).view(ROWS, 1).expand(ROWS, COLUMNS)
        columns = (
            torch.arange(COLUMNS, dtype=torch.float)
            .view(1, COLUMNS)
            .expand(ROWS, COLUMNS)
        )
        self.terrain_origins = torch.stack(
            [rows * TILE, columns * TILE, rows * 0.1], dim=-1
        ).contiguous()
        self.env_origins = self.terrain_origins[
            self.terrain_levels, self.terrain_types
        ].clone()


class FakeRobotData:
    def __init__(self) -> None:
        # Sentinel pose: the robot stands exactly on its construction origin with
        # the identity quaternion. A reset event that did not run leaves it here.
        self.root_link_pos_w = torch.zeros(NUM_ENVS, 3)
        self.root_link_quat_w = SENTINEL_QUAT.repeat(NUM_ENVS, 1)
        self.joint_pos = torch.zeros(NUM_ENVS, 29)
        self.joint_vel = torch.zeros(NUM_ENVS, 29)
        self.root_link_lin_vel_b = torch.zeros(NUM_ENVS, 6)


class FakeRobot:
    def __init__(self) -> None:
        self.data = FakeRobotData()


class FakeScene:
    def __init__(self, env: "FakeMjEnv", terrain: FakeTerrain) -> None:
        self._env = env
        self.terrain = terrain
        self.robot = FakeRobot()
        self.written = 0

    def __getitem__(self, name: str) -> FakeRobot:
        assert name == "robot"
        return self.robot

    @property
    def env_origins(self) -> torch.Tensor:
        return self.terrain.env_origins

    def write_data_to_sim(self) -> None:
        self.written += 1
        self._env.order.append("write")


class FakeSim:
    def __init__(self, env: "FakeMjEnv") -> None:
        self._env = env

    def forward(self) -> None:
        self._env.order.append("forward")
        self._env.forwarded = True

    def sense(self) -> None:
        self._env.order.append("sense")


class FakeObservationManager:
    """Observations derived from the live root pose and command, with a history buffer."""

    def __init__(self, env: "FakeMjEnv") -> None:
        self._env = env
        self.history: list[torch.Tensor] = [torch.full((NUM_ENVS, ACTOR_DIM), -1.0)]
        self.history_updates = 0
        self.resets = 0
        self.computes = 0

    def reset(self, env_ids=None):  # noqa: ANN001 - fake signature
        self.resets += 1
        self.history = []
        return {}

    def compute(self, update_history: bool = False):  # noqa: ANN001
        env = self._env
        self.computes += 1
        self._env.order.append("obs")
        data = env.scene.robot.data
        twist = env.command_manager.get_term("twist")
        actor = torch.zeros(NUM_ENVS, ACTOR_DIM)
        actor[:, OBS_ROOT] = data.root_link_pos_w[:, :2]
        actor[:, OBS_COMMAND] = twist.command
        actor[:, OBS_YAW] = _yaw(data.root_link_quat_w)
        actor[:, OBS_PHASE] = env.episode_length_buf.to(torch.float)
        if update_history:
            self.history_updates += 1
            self.history.append(actor.clone())
        critic = torch.cat(
            [actor, torch.zeros(NUM_ENVS, CRITIC_DIM - ACTOR_DIM)], dim=1
        )
        return {"actor": actor, "critic": critic}


class FakeCurriculumManager:
    """The installed operation the coordinator must suppress.

    Run inside a reset, the terrain-levels term evaluates stale roots against the
    seeded origins, finds a tile-sized displacement, and promotes every
    environment one row, rewriting its origin from the grid.
    """

    def __init__(self, env: "FakeMjEnv") -> None:
        self._env = env
        self.compute_calls = 0
        # mjlab calls term cfg funcs as func(env, env_ids, **term_cfg.params);
        # the fake term mirrors that accepting signature.
        self._term_cfgs = {
            "terrain_levels": SimpleNamespace(func=lambda env, ids, **params: None)
        }

    def compute(self, env_ids=None):  # noqa: ANN001
        self.compute_calls += 1
        terrain = self._env.terrain
        terrain.terrain_levels[:] = torch.clamp(
            terrain.terrain_levels + 1, max=ROWS - 1
        )
        terrain.env_origins[:] = terrain.terrain_origins[
            terrain.terrain_levels, terrain.terrain_types
        ]
        return {}

    def get_term_cfg(self, name: str):  # noqa: ANN001
        return self._term_cfgs[name]

    def reset(self, env_ids=None):  # noqa: ANN001
        return {}


class FakeEventManager:
    def __init__(self, num_envs: int) -> None:
        self._mode_term_names = {
            "interval": ["push_robot"],
            "reset": ["reset_base", "reset_robot_joints"],
        }
        self._mode_term_cfgs = {
            "interval": [
                SimpleNamespace(
                    mode="interval",
                    func=mdp_events.push_by_setting_velocity,
                    is_global_time=False,
                    interval_range_s=(5.0, 6.0),
                    min_step_count_between_reset=0,
                    params={},
                )
            ],
            "reset": [
                SimpleNamespace(
                    mode="reset",
                    func=mdp_events.reset_root_state_uniform,
                    min_step_count_between_reset=0,
                    params={
                        "pose_range": {
                            "x": (-0.5, 0.5),
                            "y": (-0.5, 0.5),
                            "z": (0.0, 0.0),
                            "yaw": (-3.14, 3.14),
                        },
                        "velocity_range": {},
                    },
                ),
                SimpleNamespace(
                    mode="reset",
                    func=mdp_events.reset_joints_by_offset,
                    min_step_count_between_reset=0,
                    params={
                        "position_range": (-0.0, 0.0),
                        "velocity_range": (-0.0, 0.0),
                    },
                ),
            ],
        }
        self._mode_class_term_cfgs = {"interval": [], "reset": []}
        self._interval_term_time_left = [torch.full((num_envs,), 2.5)]

    def get_term_cfg(self, term_name: str):  # noqa: ANN001
        for mode, names in self._mode_term_names.items():
            if term_name in names:
                return self._mode_term_cfgs[mode][names.index(term_name)]
        raise ValueError(f"Event term '{term_name}' not found in active terms.")

    def apply_reset(self, env: "FakeMjEnv") -> None:
        """reset_base then reset_robot_joints, with their configured ranges."""
        data = env.scene.robot.data
        pose = self.get_term_cfg("reset_base").params["pose_range"]
        x = torch.empty(NUM_ENVS).uniform_(*pose["x"])
        y = torch.empty(NUM_ENVS).uniform_(*pose["y"])
        yaw = torch.empty(NUM_ENVS).uniform_(*pose["yaw"])
        data.root_link_pos_w[:, 0] = env.scene.env_origins[:, 0] + x
        data.root_link_pos_w[:, 1] = env.scene.env_origins[:, 1] + y
        data.root_link_pos_w[:, 2] = env.scene.env_origins[:, 2] + 0.8
        data.root_link_quat_w[:] = torch.stack(
            [
                torch.cos(yaw / 2),
                torch.zeros(NUM_ENVS),
                torch.zeros(NUM_ENVS),
                torch.sin(yaw / 2),
            ],
            dim=1,
        )
        data.joint_pos = torch.full((NUM_ENVS, 29), 0.25)  # the default pose, offset 0
        data.joint_vel = torch.zeros(NUM_ENVS, 29)


class FakeCommandTerm:
    def __init__(self, env: "FakeMjEnv", init_velocity_prob: float = 0.0) -> None:
        self.cfg = SimpleNamespace(init_velocity_prob=init_velocity_prob)
        self._env = env
        self.resamples = 0
        self.postprocess_calls = 0
        self.command = torch.full((NUM_ENVS, 3), float("nan"))

    def reset(self, env_ids=None):  # noqa: ANN001 - resamples like CommandTerm.reset
        self.resamples += 1
        self.command = torch.rand(NUM_ENVS, 3)
        return {}

    def _update_command(self) -> None:
        # Heading command from the live, forwarded root yaw, as in mjlab.
        assert self._env.forwarded, (
            "the command was postprocessed before forward kinematics"
        )
        self.postprocess_calls += 1
        self._env.order.append("update_command")
        self.command[:, 2] = _yaw(self._env.scene.robot.data.root_link_quat_w)


class FakeCommandManager:
    """The public get_term accessor the coordinator uses (mjlab 1.2.0)."""

    def __init__(self, term: FakeCommandTerm) -> None:
        self._terms = {"twist": term}

    def get_term(self, name: str) -> FakeCommandTerm:
        return self._terms[name]

    def reset(self, env_ids=None) -> dict:  # noqa: ANN001
        return self._terms["twist"].reset(env_ids=env_ids)


class FakeMjEnv:
    """_reset_idx mirrors the installed order: curriculum compute FIRST, then the
    reset events, then manager resets (observation history, commands) and the
    episode clocks."""

    def __init__(
        self, *, occupancy: list[list[int]], init_velocity_prob: float = 0.0
    ) -> None:
        self.num_envs = NUM_ENVS
        self.device = torch.device("cpu")
        self.order: list[str] = []
        self.forwarded = False
        self.terrain = FakeTerrain()
        self.scene = FakeScene(self, self.terrain)
        self.sim = FakeSim(self)
        self.curriculum_manager = FakeCurriculumManager(self)
        self.event_manager = FakeEventManager(NUM_ENVS)
        self.observation_manager = FakeObservationManager(self)
        self.command_manager = FakeCommandManager(
            FakeCommandTerm(self, init_velocity_prob)
        )
        self.reset_calls: list = []
        self.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.long)
        self.max_episode_length = FAKE_MAX_EPISODE_LENGTH
        self.extras: dict = {}
        self.occupancy = occupancy

    def _reset_idx(self, env_ids) -> None:  # noqa: ANN001
        self.order.append("reset_idx")
        self.curriculum_manager.compute(env_ids=env_ids)
        self.reset_calls.append(env_ids.clone())
        self.forwarded = False
        self.event_manager.apply_reset(self)
        self.extras["log"] = {}
        self.observation_manager.reset(env_ids)
        self.extras["log"].update(self.command_manager.reset(env_ids))
        self.extras["log"]["Metrics/twist/speed"] = 0.0
        self.episode_length_buf[env_ids] = 0


class RecordingNormalizer:
    def __init__(self) -> None:
        self.forwards = 0
        self.updates = 0
        self.mean = torch.zeros(1)

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:
        self.forwards += 1
        return observation * 2.0

    def update(self, observation: torch.Tensor) -> None:
        self.updates += 1
        self.mean += 1.0

    def state_dict(self) -> dict:
        return {"mean": self.mean}


class FakeTrainer:
    def __init__(self) -> None:
        self.actor_normalizer = RecordingNormalizer()
        self.critic_normalizer = RecordingNormalizer()
        self.storage = SimpleNamespace(cursor=0)
        self.per_environment_generators = [torch.Generator().manual_seed(7)]
        self.global_transitions = 250_085_376


class FakeRunner:
    def __init__(self, env: FakeMjEnv) -> None:
        self.env = SimpleNamespace(env=env)
        self.trainer = FakeTrainer()
        self.config = {
            "seed": 0,
            "contract": {
                "actor_observation_dim": ACTOR_DIM,
                "critic_observation_dim": CRITIC_DIM,
            },
        }
        self.actor_raw = torch.zeros(NUM_ENVS, ACTOR_DIM)
        self.critic_raw = torch.zeros(NUM_ENVS, CRITIC_DIM)
        self.actor_obs = torch.zeros(NUM_ENVS, ACTOR_DIM)
        self.critic_obs = torch.zeros(NUM_ENVS, CRITIC_DIM)
        self.episode_return = torch.ones(NUM_ENVS)
        self.episode_length = torch.ones(NUM_ENVS)
        self.curriculum_audit: object = object()
        self.audit_events: list[str] = []
        self.mj_env = env

    def _underlying_env(self) -> FakeMjEnv:
        return self.mj_env

    def _detach_curriculum_audit(self) -> None:
        self.audit_events.append("detach")

    def _attach_curriculum_audit(self) -> None:
        self.audit_events.append("attach")


# Row 0: two envs on column 1 (the construction tile is column 0), one on column 3;
# row 1: one env on column 2. Every seeded tile differs from the construction tile.
DEFAULT_OCCUPANCY = [[0, 2, 0, 1], [0, 0, 1, 0], [0, 0, 0, 0]]


def _make(
    seed_occupancy: list[list[int]] | None = None,
) -> tuple[FakeRunner, FakeMjEnv]:
    env = FakeMjEnv(occupancy=seed_occupancy or DEFAULT_OCCUPANCY)
    return FakeRunner(env), env


class StartupRelocationTests(unittest.TestCase):
    def test_relocates_roots_refreshes_caches_and_suppresses_curriculum(self) -> None:
        runner, env = _make()
        seed = _seed_file(env.occupancy)
        pre_reset_history = env.observation_manager.history
        with tempfile.TemporaryDirectory() as tmp:
            diagnostics = Path(tmp) / "training_start.json"
            record = apply_seeded_startup(runner, seed, diagnostics_path=diagnostics)
            saved = json.loads(diagnostics.read_text(encoding="utf-8"))

        # The live assignment is the seed, and the curriculum term never ran.
        terrain = env.terrain
        self.assertEqual(env.curriculum_manager.compute_calls, 0)
        self.assertEqual(terrain.terrain_levels.tolist(), [0, 0, 0, 1])
        self.assertEqual(terrain.terrain_types.tolist(), [1, 1, 3, 2])
        expected_origins = terrain.terrain_origins[
            terrain.terrain_levels, terrain.terrain_types
        ]
        self.assertTrue(torch.equal(env.scene.env_origins, expected_origins))

        # Roots sit on the seeded tiles within the reset_base x/y range. The reset
        # event replaced the sentinel pose for every environment, and set joints.
        data = env.scene.robot.data
        offsets = data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        self.assertTrue(bool((offsets.abs() <= 0.5 + 1e-6).all()))
        self.assertTrue(
            bool(((data.root_link_quat_w - SENTINEL_QUAT).abs().amax(dim=1) > 0).all())
        )
        self.assertTrue(
            bool((data.root_link_pos_w[:, :2].abs().amax(dim=1) > 1.0).all())
        )
        self.assertTrue(torch.equal(data.joint_pos, torch.full((NUM_ENVS, 29), 0.25)))

        # The whole reset and completion order, exactly once each.
        self.assertEqual(
            env.order,
            ["reset_idx", "write", "forward", "update_command", "sense", "obs"],
        )
        self.assertEqual(env.observation_manager.history_updates, 1)
        self.assertEqual(env.command_manager.get_term("twist").resamples, 1)

        # Commands were resampled at reset and postprocessed from the post-reset heading.
        twist = env.command_manager.get_term("twist")
        self.assertTrue(bool(torch.isfinite(twist.command).all()))
        self.assertTrue(
            torch.allclose(twist.command[:, 2], _yaw(data.root_link_quat_w))
        )

        # History was invalidated by the reset and holds only the refreshed observation.
        self.assertIsNot(env.observation_manager.history, pre_reset_history)
        self.assertEqual(len(env.observation_manager.history), 1)
        self.assertTrue(
            torch.equal(env.observation_manager.history[0], runner.actor_raw)
        )

        # Caches: refreshed observations derive from the relocated root, the
        # postprocessed command and the fresh yaw; forward-only normalizer calls.
        self.assertTrue(
            torch.equal(runner.actor_raw[:, OBS_ROOT], data.root_link_pos_w[:, :2])
        )
        self.assertTrue(torch.equal(runner.actor_raw[:, OBS_COMMAND], twist.command))
        self.assertTrue(
            torch.allclose(runner.actor_raw[:, OBS_YAW], _yaw(data.root_link_quat_w))
        )
        self.assertTrue(torch.equal(runner.actor_obs, runner.actor_raw * 2.0))
        self.assertTrue(torch.equal(runner.critic_obs, runner.critic_raw * 2.0))
        self.assertEqual(runner.trainer.actor_normalizer.updates, 0)
        self.assertEqual(runner.trainer.critic_normalizer.updates, 0)
        self.assertEqual(runner.trainer.actor_normalizer.forwards, 1)
        self.assertEqual(runner.trainer.critic_normalizer.forwards, 1)

        # The push timer was rewritten into the configured window (hygiene).
        timer = env.event_manager._interval_term_time_left[0]
        self.assertTrue(bool((timer >= 5.0).all()) and bool((timer <= 6.0).all()))

        # Accumulators zeroed; initialization log extras cleared; audit detached
        # before and reattached after.
        self.assertTrue(torch.equal(runner.episode_return, torch.zeros(NUM_ENVS)))
        self.assertTrue(torch.equal(runner.episode_length, torch.zeros(NUM_ENVS)))
        self.assertEqual(env.extras["log"], {})
        self.assertEqual(runner.audit_events, ["detach", "attach"])

        # Diagnostics carry live and measured evidence, not declared flags.
        self.assertEqual(saved["version"], STARTUP_VERSION)
        self.assertNotIn("curriculum_suppressed_during_reset", saved)
        self.assertEqual(saved["live_levels"], [0, 0, 0, 1])
        self.assertEqual(saved["live_types"], [1, 1, 3, 2])
        self.assertEqual(saved["live_env_origins"], expected_origins.double().tolist())
        self.assertEqual(
            saved["construction_assignment"], {"levels": [0] * 4, "types": [0] * 4}
        )
        self.assertEqual(saved["pre_reset_root_yaw"], [0.0] * NUM_ENVS)
        self.assertEqual(len(saved["post_reset_root_yaw"]), NUM_ENVS)
        self.assertEqual(
            saved["measured"],
            {
                "suppression_wrapper_invocations": 1,
                "assignment_changed_by_reset": False,
                "postprocess_calls": 1,
                "history_updates": 1,
                "episode_clock_max": 0,
                "root_state_replaced_envs": NUM_ENVS,
                "normalizer_state_unchanged": True,
            },
        )
        self.assertEqual(saved["reset_base_pose_range"]["yaw"], [-3.14, 3.14])
        self.assertEqual(
            saved["command"],
            {"init_velocity_prob": 0.0, "shape": [NUM_ENVS, 3], "finite": True},
        )
        self.assertEqual(record["seed_note"], saved["seed_note"])
        self.assertIn("curriculum seed applied", record["seed_note"])

        # The instance overrides are gone: the class methods are live again.
        self.assertNotIn("compute", env.curriculum_manager.__dict__)
        self.assertNotIn("compute", env.observation_manager.__dict__)
        self.assertNotIn("_update_command", twist.__dict__)
        env.curriculum_manager.compute()
        self.assertEqual(env.curriculum_manager.compute_calls, 1)

    def test_learner_rng_is_restored_and_startup_is_deterministic(self) -> None:
        runner, env = _make()
        torch.manual_seed(123)
        runner.trainer.per_environment_generators[0].manual_seed(99)
        entry = capture_rng_state(runner.trainer.per_environment_generators)

        first = apply_seeded_startup(runner, _seed_file(env.occupancy))
        exit_state = capture_rng_state(runner.trainer.per_environment_generators)
        self.assertTrue(torch.equal(entry["torch"], exit_state["torch"]))
        self.assertEqual(entry["python"], exit_state["python"])
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(
                    entry["per_environment"], exit_state["per_environment"], strict=True
                )
            )
        )

        runner2, env2 = _make()
        second = apply_seeded_startup(runner2, _seed_file(env2.occupancy))
        self.assertEqual(first["startup_seed"], second["startup_seed"])
        self.assertEqual(first["post_reset_root_pos"], second["post_reset_root_pos"])
        self.assertEqual(first["post_reset_root_yaw"], second["post_reset_root_yaw"])


class DiscardingCurriculumManager(FakeCurriculumManager):
    """Codex's mutation probe: every assignment to ``compute`` is discarded."""

    def __setattr__(self, name: str, value) -> None:  # noqa: ANN001
        if name == "compute":
            object.__setattr__(
                self,
                "discarded_assignments",
                getattr(self, "discarded_assignments", 0) + 1,
            )
            return
        object.__setattr__(self, name, value)


class SuppressionIsLoadBearingTests(unittest.TestCase):
    def test_discarded_suppression_assignment_refuses_before_the_reset(self) -> None:
        runner, env = _make()
        env.curriculum_manager = DiscardingCurriculumManager(env)
        runner.trainer.per_environment_generators[0].manual_seed(99)
        generator_state = runner.trainer.per_environment_generators[0].get_state()
        rng_before = _rng_state()
        with self.assertRaisesRegex(
            StartupCompatibilityError, "suppression did not install"
        ):
            apply_seeded_startup(runner, _seed_file(env.occupancy))
        self.assertEqual(env.curriculum_manager.discarded_assignments, 1)
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(env.curriculum_manager.compute_calls, 0)
        self.assertEqual(runner.audit_events, ["detach", "attach"])
        self.assertEqual(rng_before, _rng_state())
        self.assertTrue(
            torch.equal(
                runner.trainer.per_environment_generators[0].get_state(),
                generator_state,
            )
        )

    def test_reset_that_bypasses_the_instance_override_fails_the_postconditions(
        self,
    ) -> None:
        # A reset path that reaches the class method directly executes the real
        # curriculum term despite a correctly installed override. The clobber is
        # visible and the live postconditions must refuse the startup.
        runner, env = _make()

        def _bypassing_reset(env_ids):  # noqa: ANN001
            FakeCurriculumManager.compute(env.curriculum_manager, env_ids=env_ids)
            env.reset_calls.append(env_ids.clone())
            env.event_manager.apply_reset(env)
            env.observation_manager.reset(env_ids)
            env.command_manager.reset(env_ids)
            env.episode_length_buf[env_ids] = 0

        env._reset_idx = _bypassing_reset
        with self.assertRaises(StartupPostconditionError) as caught:
            apply_seeded_startup(runner, _seed_file(env.occupancy))
        message = str(caught.exception)
        self.assertIn("live terrain assignment", message)
        self.assertIn("changed the seeded terrain assignment", message)
        self.assertIn("suppression wrapper was never invoked", message)
        self.assertEqual(env.curriculum_manager.compute_calls, 1)
        self.assertEqual(env.terrain.terrain_levels.tolist(), [1, 1, 1, 2])
        self.assertEqual(runner.audit_events, ["detach", "attach"])


class StartupRefusalTests(unittest.TestCase):
    def _assert_refused_before_reset(
        self, runner: FakeRunner, env: FakeMjEnv, pattern: str, seed=None
    ) -> None:  # noqa: ANN001
        rng_before = _rng_state()
        with self.assertRaisesRegex(StartupCompatibilityError, pattern):
            apply_seeded_startup(runner, seed or _seed_file(env.occupancy))
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(runner.audit_events, [])
        self.assertEqual(rng_before, _rng_state())
        self.assertEqual(env.terrain.terrain_types.tolist(), [0] * NUM_ENVS)

    def test_nonempty_storage_cursor_refuses_before_any_mutation(self) -> None:
        runner, env = _make()
        runner.trainer.storage.cursor = 128
        self._assert_refused_before_reset(runner, env, "cursor")

    def test_missing_cursor_field_refuses(self) -> None:
        runner, env = _make()
        del runner.trainer.storage.cursor
        self._assert_refused_before_reset(runner, env, "cursor")

    def test_running_episode_clocks_refuse(self) -> None:
        runner, env = _make()
        env.episode_length_buf[2] = 3
        self._assert_refused_before_reset(runner, env, "collection has started")

    def test_mixed_negative_pre_reset_clocks_refuse(self) -> None:
        # max() == 0 would accept [-1, 0, 0, 0]; every clock must be exactly zero.
        runner, env = _make()
        env.episode_length_buf[:] = torch.tensor([-1, 0, 0, 0])
        self._assert_refused_before_reset(runner, env, "collection has started")

    def test_normalizer_without_state_dict_refuses(self) -> None:
        # Without a capturable state the "no statistics update" postcondition
        # cannot be measured; refusing beats recording null.
        runner, env = _make()
        runner.trainer.actor_normalizer = lambda observation: observation * 2.0
        runner.trainer.critic_normalizer = lambda observation: observation * 2.0
        self._assert_refused_before_reset(runner, env, "state_dict")

    def test_missing_public_get_term_refuses(self) -> None:
        runner, env = _make()
        env.command_manager = SimpleNamespace(_terms=env.command_manager._terms)
        self._assert_refused_before_reset(runner, env, "get_term")

    def test_missing_twist_term_refuses(self) -> None:
        runner, env = _make()
        del env.command_manager._terms["twist"]
        self._assert_refused_before_reset(runner, env, "'twist'")

    def test_reset_event_function_drift_refuses(self) -> None:
        runner, env = _make()
        env.event_manager._mode_term_cfgs["reset"][0].func = (
            lambda environment, ids: None
        )
        self._assert_refused_before_reset(runner, env, "reset_root_state_uniform")

    def test_same_named_function_from_another_module_refuses(self) -> None:
        runner, env = _make()

        def reset_root_state_uniform(environment, ids, **params):  # noqa: ANN001, ANN003
            return None

        env.event_manager._mode_term_cfgs["reset"][0].func = reset_root_state_uniform
        self._assert_refused_before_reset(
            runner, env, "mjlab.envs.mdp.events.reset_root_state_uniform"
        )

    def test_missing_mode_field_refuses(self) -> None:
        runner, env = _make()
        del env.event_manager._mode_term_cfgs["reset"][1].mode
        self._assert_refused_before_reset(runner, env, "explicit reset-mode")

    def test_nonzero_min_step_count_refuses(self) -> None:
        runner, env = _make()
        env.event_manager._mode_term_cfgs["reset"][1].min_step_count_between_reset = 4
        self._assert_refused_before_reset(runner, env, "min_step_count_between_reset")

    def test_pose_range_without_yaw_refuses(self) -> None:
        runner, env = _make()
        del env.event_manager._mode_term_cfgs["reset"][0].params["pose_range"]["yaw"]
        self._assert_refused_before_reset(runner, env, "x/y/yaw")

    def test_non_finite_pose_range_refuses(self) -> None:
        runner, env = _make()
        env.event_manager._mode_term_cfgs["reset"][0].params["pose_range"]["x"] = (
            float("nan"),
            0.5,
        )
        self._assert_refused_before_reset(runner, env, "pose_range x")

    def test_extra_interval_term_refuses(self) -> None:
        runner, env = _make()
        env.event_manager._mode_term_names["interval"].append("other_push")
        self._assert_refused_before_reset(runner, env, "interval events")

    def test_class_interval_term_refuses(self) -> None:
        runner, env = _make()
        env.event_manager._mode_class_term_cfgs["interval"].append(
            SimpleNamespace(mode="interval")
        )
        self._assert_refused_before_reset(runner, env, "class-based interval")

    def test_misaligned_interval_timers_refuse(self) -> None:
        runner, env = _make()
        env.event_manager._interval_term_time_left.append(torch.zeros(NUM_ENVS))
        self._assert_refused_before_reset(runner, env, "one-to-one")

    def test_global_interval_timer_refuses(self) -> None:
        runner, env = _make()
        env.event_manager._mode_term_cfgs["interval"][0].is_global_time = True
        self._assert_refused_before_reset(runner, env, "global timer")

    def test_missing_init_velocity_prob_field_refuses(self) -> None:
        runner, env = _make()
        del env.command_manager.get_term("twist").cfg.init_velocity_prob
        self._assert_refused_before_reset(runner, env, "init_velocity_prob")

    def test_nonzero_init_velocity_prob_refuses(self) -> None:
        runner, env = _make()
        env.command_manager.get_term("twist").cfg.init_velocity_prob = 0.2
        self._assert_refused_before_reset(runner, env, "init_velocity_prob")

    def test_terrain_without_origins_refuses(self) -> None:
        runner, env = _make()
        env.terrain.terrain_origins = None
        self._assert_refused_before_reset(runner, env, "terrain_origins")

    def test_wrong_root_tensor_shape_refuses(self) -> None:
        runner, env = _make()
        env.scene.robot.data.root_link_quat_w = torch.zeros(NUM_ENVS, 3)
        self._assert_refused_before_reset(runner, env, "root_link_quat_w")

    def test_seed_occupancy_mismatch_refuses(self) -> None:
        runner, env = _make()
        with self.assertRaisesRegex(RuntimeError, "totals"):
            apply_seeded_startup(
                runner, _seed_file([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
            )
        self.assertEqual(env.reset_calls, [])

    def test_fractional_occupancy_refuses(self) -> None:
        runner, env = _make()
        with self.assertRaisesRegex(ValueError, "must be integers"):
            apply_seeded_startup(
                runner, _seed_file([[4.9, -0.9, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
            )
        self.assertEqual(env.reset_calls, [])

    def test_string_occupancy_refuses(self) -> None:
        runner, env = _make()
        with self.assertRaisesRegex(ValueError, "must be integers"):
            apply_seeded_startup(
                runner, _seed_file([["2", "1", "1", 0], [0, 0, 0, 0], [0, 0, 0, 0]])
            )
        self.assertEqual(env.reset_calls, [])

    def test_boolean_occupancy_refuses(self) -> None:
        runner, env = _make()
        with self.assertRaisesRegex(ValueError, "must be integers"):
            apply_seeded_startup(
                runner,
                _seed_file([[True, True, True, True], [0, 0, 0, 0], [0, 0, 0, 0]]),
            )
        self.assertEqual(env.reset_calls, [])


class LivePostconditionTests(unittest.TestCase):
    def _wrap_reset(self, env: FakeMjEnv, after) -> None:  # noqa: ANN001
        original = env._reset_idx

        def _reset_idx(env_ids):  # noqa: ANN001
            original(env_ids)
            after()

        env._reset_idx = _reset_idx

    def test_nonzero_episode_clocks_fail_the_postcondition(self) -> None:
        runner, env = _make()
        self._wrap_reset(env, lambda: env.episode_length_buf.fill_(7))
        with self.assertRaisesRegex(StartupPostconditionError, "episode clocks"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))
        self.assertEqual(runner.audit_events, ["detach", "attach"])

    def test_mixed_negative_post_reset_clocks_fail_the_postcondition(self) -> None:
        runner, env = _make()
        self._wrap_reset(
            env, lambda: env.episode_length_buf.copy_(torch.tensor([-1, 0, 0, 0]))
        )
        with self.assertRaisesRegex(StartupPostconditionError, "episode clocks"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_yaw_outside_the_configured_range_fails_the_postcondition(self) -> None:
        # Yaw pi lies outside reset_base yaw [-3.14, 3.14]; the root is still on its tile.
        runner, env = _make()
        self._wrap_reset(
            env,
            lambda: env.scene.robot.data.root_link_quat_w[0].copy_(
                torch.tensor([0.0, 0.0, 0.0, 1.0])
            ),
        )
        with self.assertRaisesRegex(StartupPostconditionError, "env 0 root yaw"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_command_width_other_than_three_fails_the_postcondition(self) -> None:
        # A finite (num_envs, 1) command must not pass as the G1 twist contract.
        runner, env = _make()
        twist = env.command_manager.get_term("twist")

        def _narrowing_postprocess() -> None:
            env.order.append("update_command")
            twist.command = torch.zeros(NUM_ENVS, 1)

        twist._update_command = _narrowing_postprocess
        with self.assertRaisesRegex(
            StartupPostconditionError, r"twist command has shape \[4, 1\]"
        ):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_contract_dimension_mismatch_fails_the_postcondition(self) -> None:
        runner, env = _make()
        runner.config["contract"]["actor_observation_dim"] = 42
        with self.assertRaisesRegex(StartupPostconditionError, "observations are"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_root_off_its_seeded_origin_fails_the_postcondition(self) -> None:
        runner, env = _make()
        self._wrap_reset(
            env,
            lambda: env.scene.robot.data.root_link_pos_w[1].add_(
                torch.tensor([TILE, 0.0, 0.0])
            ),
        )
        with self.assertRaisesRegex(StartupPostconditionError, "env 1 root x offset"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_origin_mismatched_with_the_grid_fails_the_postcondition(self) -> None:
        # The reset placed every root correctly relative to env_origins, but env 2's
        # origin is one tile off its seeded cell: placement alone cannot see it.
        runner, env = _make()
        original_apply = env.event_manager.apply_reset

        def _apply_with_shifted_origin(target: FakeMjEnv) -> None:
            target.terrain.env_origins[2, 1] += TILE
            original_apply(target)

        env.event_manager.apply_reset = _apply_with_shifted_origin
        with self.assertRaisesRegex(StartupPostconditionError, "terrain-grid lookup"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_skipped_reset_event_fails_the_postcondition(self) -> None:
        # A reset whose root event did not fire leaves the sentinel pose in place.
        runner, env = _make()
        env.event_manager.apply_reset = lambda target: None
        with self.assertRaisesRegex(
            StartupPostconditionError, "root state was not replaced"
        ):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_normalizer_statistics_update_fails_the_postcondition(self) -> None:
        runner, env = _make()
        normalizer = runner.trainer.actor_normalizer
        forward = RecordingNormalizer.__call__

        class UpdatingNormalizer(RecordingNormalizer):
            def __call__(self, observation: torch.Tensor) -> torch.Tensor:
                self.update(observation)
                return forward(self, observation)

        normalizer.__class__ = UpdatingNormalizer
        with self.assertRaisesRegex(StartupPostconditionError, "normalizer statistics"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))

    def test_failure_restores_rng_audit_and_compute(self) -> None:
        runner, env = _make()

        def _explode(**kwargs):  # noqa: ANN003 - mirrors compute(update_history=...)
            raise RuntimeError("observation backend gone")

        rng_before = _rng_state()
        env.observation_manager.compute = _explode
        with self.assertRaisesRegex(RuntimeError, "observation backend"):
            apply_seeded_startup(runner, _seed_file(env.occupancy))
        self.assertEqual(len(env.reset_calls), 1, "the failure happens after the reset")
        self.assertEqual(rng_before, _rng_state())
        self.assertEqual(runner.audit_events, ["detach", "attach"])
        self.assertIs(env.observation_manager.__dict__["compute"], _explode)
        self.assertNotIn(
            "_update_command", env.command_manager.get_term("twist").__dict__
        )
        env.curriculum_manager.compute()
        self.assertEqual(env.curriculum_manager.compute_calls, 1)


def _seeded_b_runner(**config_extras) -> tuple[FakeRunner, FakeMjEnv]:
    """A seeded resume fake with Fix B enabled through the run config."""
    runner, env = _make()
    runner.config[INITIAL_EPISODE_CLOCKS_CONFIG_FIELD] = config_extras.pop(
        "clock_mode", CLOCK_MODE_RANDOMIZED
    )
    runner.config.update(config_extras)
    return runner, env


class InitialEpisodeClocksTests(unittest.TestCase):
    """Fix B (Decision 6): staggered episode clocks on resumed legs only.

    These tests fail without the flag's implementation: the default path
    leaves the clocks at zero, the draw only happens under ``randomized``,
    and the phase observation column mirrors the live ``episode_length_buf``
    the way the real gait-phase observation reads it.
    """

    def test_default_seeded_startup_leaves_clocks_at_zero(self) -> None:
        runner, env = _make()
        record = apply_seeded_startup(runner, _seed_file(env.occupancy))
        self.assertTrue(
            torch.equal(env.episode_length_buf, torch.zeros(NUM_ENVS, dtype=torch.long))
        )
        self.assertEqual(record["initial_episode_clocks"], {"mode": CLOCK_MODE_OFF})
        self.assertTrue(
            torch.equal(runner.actor_raw[:, OBS_PHASE], torch.zeros(NUM_ENVS))
        )

    def test_no_knob_and_no_clocks_mode_is_still_a_noop(self) -> None:
        runner, env = _make()
        self.assertIsNone(maybe_seeded_startup(runner, environ={}))
        self.assertEqual(env.reset_calls, [])
        self.assertTrue(
            torch.equal(env.episode_length_buf, torch.zeros(NUM_ENVS, dtype=torch.long))
        )

    def test_randomized_clocks_without_restored_checkpoint_refuse(self) -> None:
        runner, env = _make()
        runner.config[INITIAL_EPISODE_CLOCKS_CONFIG_FIELD] = CLOCK_MODE_RANDOMIZED
        runner.trainer.global_transitions = 0
        with self.assertRaisesRegex(InitialEpisodeClocksError, "fresh run"):
            apply_seeded_startup(
                runner,
                _seed_file(env.occupancy),
                initial_episode_clocks=CLOCK_MODE_RANDOMIZED,
            )
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(runner.audit_events, [])
        self.assertTrue(
            torch.equal(env.episode_length_buf, torch.zeros(NUM_ENVS, dtype=torch.long))
        )

    def test_randomized_clocks_draw_within_range_deterministically(self) -> None:
        runner, env = _seeded_b_runner()
        clock_tensor = env.episode_length_buf
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = Path(tmp) / "seed.json"
            seed_path.write_text(
                json.dumps(_seed_file(env.occupancy) | {"path": str(seed_path)})
            )
            record = maybe_seeded_startup(runner, environ={KNOB: str(seed_path)})
        block = record["initial_episode_clocks"]
        offsets = block["offsets"]
        horizon = block["max_episode_length"]
        self.assertEqual(horizon, FAKE_MAX_EPISODE_LENGTH)
        self.assertEqual(len(offsets), NUM_ENVS)
        self.assertTrue(all(0 <= offset < horizon for offset in offsets))
        # The live tensor was written in place, never rebound (the adapter
        # holds an alias), and equals the recorded draw.
        self.assertIs(env.episode_length_buf, clock_tensor)
        self.assertEqual(env.episode_length_buf.tolist(), offsets)
        self.assertEqual(record["measured"]["episode_clock_max"], max(offsets))
        self.assertEqual(
            block["pending_envs"], [i for i, offset in enumerate(offsets) if offset > 0]
        )

        # Deterministic per seed: the same checkpoint and training seed
        # stagger identically; a different training seed does not.
        runner2, env2 = _seeded_b_runner()
        with tempfile.TemporaryDirectory() as tmp:
            seed_path2 = Path(tmp) / "seed.json"
            seed_path2.write_text(
                json.dumps(_seed_file(env2.occupancy) | {"path": str(seed_path2)})
            )
            record2 = maybe_seeded_startup(runner2, environ={KNOB: str(seed_path2)})
        self.assertEqual(offsets, record2["initial_episode_clocks"]["offsets"])

        runner3, env3 = _seeded_b_runner(seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            seed_path3 = Path(tmp) / "seed.json"
            seed_path3.write_text(
                json.dumps(_seed_file(env3.occupancy) | {"path": str(seed_path3)})
            )
            record3 = maybe_seeded_startup(runner3, environ={KNOB: str(seed_path3)})
        self.assertNotEqual(offsets, record3["initial_episode_clocks"]["offsets"])

    def test_horizon_comes_from_the_environment(self) -> None:
        runner, env = _seeded_b_runner()
        env.max_episode_length = 10
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = Path(tmp) / "seed.json"
            seed_path.write_text(
                json.dumps(_seed_file(env.occupancy) | {"path": str(seed_path)})
            )
            record = maybe_seeded_startup(runner, environ={KNOB: str(seed_path)})
        offsets = record["initial_episode_clocks"]["offsets"]
        self.assertTrue(all(0 <= offset < 10 for offset in offsets))
        self.assertEqual(record["initial_episode_clocks"]["max_episode_length"], 10)

    def test_phase_observation_reflects_the_drawn_clocks(self) -> None:
        runner, env = _seeded_b_runner()
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = Path(tmp) / "seed.json"
            seed_path.write_text(
                json.dumps(_seed_file(env.occupancy) | {"path": str(seed_path)})
            )
            record = maybe_seeded_startup(runner, environ={KNOB: str(seed_path)})
        offsets = torch.tensor(record["initial_episode_clocks"]["offsets"])
        self.assertTrue(
            torch.equal(runner.actor_raw[:, OBS_PHASE], offsets.to(torch.float))
        )
        self.assertTrue(
            torch.equal(runner.actor_obs[:, OBS_PHASE], offsets.to(torch.float) * 2.0)
        )

    def test_nonzero_post_reset_clocks_refuse_before_randomization(self) -> None:
        runner, env = _seeded_b_runner()
        original = env._reset_idx

        def _reset_idx(env_ids):  # noqa: ANN001
            original(env_ids)
            env.episode_length_buf.fill_(7)

        env._reset_idx = _reset_idx
        with self.assertRaisesRegex(StartupPostconditionError, "zeroed clock"):
            apply_seeded_startup(
                runner,
                _seed_file(env.occupancy),
                initial_episode_clocks=CLOCK_MODE_RANDOMIZED,
            )
        self.assertEqual(runner.audit_events, ["detach", "attach"])

    def test_missing_max_episode_length_refuses(self) -> None:
        runner, env = _seeded_b_runner()
        del env.max_episode_length
        with self.assertRaisesRegex(StartupCompatibilityError, "max_episode_length"):
            apply_seeded_startup(
                runner,
                _seed_file(env.occupancy),
                initial_episode_clocks=CLOCK_MODE_RANDOMIZED,
            )
        self.assertEqual(env.reset_calls, [])

    def test_unknown_clock_mode_refuses(self) -> None:
        runner, env = _make()
        with self.assertRaisesRegex(InitialEpisodeClocksError, "unknown"):
            apply_seeded_startup(
                runner, _seed_file(env.occupancy), initial_episode_clocks="chaotic"
            )
        self.assertEqual(env.reset_calls, [])

    def test_relocation_postconditions_still_pass_with_randomized_clocks(self) -> None:
        # Fix B must not weaken Fix A: the full seeded relocation (assignment,
        # placement, command, history, normalizers) passes with the flag on.
        runner, env = _seeded_b_runner()
        with tempfile.TemporaryDirectory() as tmp:
            diagnostics = Path(tmp) / "training_start.json"
            record = apply_seeded_startup(
                runner,
                _seed_file(env.occupancy),
                initial_episode_clocks=CLOCK_MODE_RANDOMIZED,
                diagnostics_path=diagnostics,
            )
            saved = json.loads(diagnostics.read_text(encoding="utf-8"))
        terrain = env.terrain
        self.assertEqual(env.curriculum_manager.compute_calls, 0)
        self.assertEqual(terrain.terrain_levels.tolist(), [0, 0, 0, 1])
        self.assertEqual(terrain.terrain_types.tolist(), [1, 1, 3, 2])
        data = env.scene.robot.data
        offsets = data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        self.assertTrue(bool((offsets.abs() <= 0.5 + 1e-6).all()))
        self.assertEqual(
            env.order,
            ["reset_idx", "write", "forward", "update_command", "sense", "obs"],
        )
        self.assertEqual(saved["measured"]["history_updates"], 1)
        self.assertEqual(saved["measured"]["normalizer_state_unchanged"], True)
        self.assertEqual(record["version"], STARTUP_VERSION)

    def test_randomized_clocks_without_a_seed_file_stagger_the_current_assignment(
        self,
    ) -> None:
        # A resumed leg may opt into B without a terrain seed: the coordinated
        # reset runs against the entry assignment, which must survive it.
        runner, env = _seeded_b_runner()
        entry_levels = env.terrain.terrain_levels.tolist()
        entry_types = env.terrain.terrain_types.tolist()
        record = maybe_seeded_startup(runner, environ={})
        self.assertIsNone(record["seed_file"])
        self.assertIsNone(record["seed_note"])
        self.assertEqual(env.terrain.terrain_levels.tolist(), entry_levels)
        self.assertEqual(env.terrain.terrain_types.tolist(), entry_types)
        offsets = record["initial_episode_clocks"]["offsets"]
        self.assertEqual(env.episode_length_buf.tolist(), offsets)
        self.assertTrue(
            all(0 <= offset < FAKE_MAX_EPISODE_LENGTH for offset in offsets)
        )

    def test_armed_guard_suppresses_a_pending_first_episode_end(self) -> None:
        runner, env = _seeded_b_runner()
        spy_calls: list[list[int]] = []
        cfg = env.curriculum_manager.get_term_cfg("terrain_levels")
        original = cfg.func

        def _spy(env_, ids, **params):  # noqa: ANN001, ANN003
            spy_calls.append(ids.tolist() if isinstance(ids, torch.Tensor) else [])
            return original(env_, ids, **params)

        cfg.func = _spy
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = Path(tmp) / "seed.json"
            seed_path.write_text(
                json.dumps(_seed_file(env.occupancy) | {"path": str(seed_path)})
            )
            diagnostics = Path(tmp) / "training_start.json"
            record = maybe_seeded_startup(
                runner,
                environ={KNOB: str(seed_path), DIAGNOSTICS_KNOB: str(diagnostics)},
            )
            offsets = record["initial_episode_clocks"]["offsets"]
            pending = record["initial_episode_clocks"]["pending_envs"]
            self.assertTrue(pending, "an all-zero draw over 1000 has probability 1e-12")
            evidence = Path(record["initial_episode_clocks"]["guard"]["evidence_path"])
            self.assertEqual(evidence, Path(tmp) / "initial_episode_guard.jsonl")
            first = pending[0]
            env.episode_length_buf[first] = offsets[first] + 11
            env.curriculum_manager.get_term_cfg("terrain_levels").func(
                env, torch.tensor([first]), command_name="twist"
            )
            self.assertEqual(
                spy_calls, [], "the first shortened episode must not reach the term"
            )
            lines = evidence.read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(lines[0])["physical_length"], 11)
            # The same environment's next episode end is eligible again.
            env.curriculum_manager.get_term_cfg("terrain_levels").func(
                env, torch.tensor([first]), command_name="twist"
            )
            self.assertEqual(spy_calls, [[first]])


class DiscardingFuncCfg(SimpleNamespace):
    """A term cfg that silently drops every later func assignment."""

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        for name, value in kwargs.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value) -> None:  # noqa: ANN001
        if name == "func":
            object.__setattr__(
                self,
                "discarded_func_assignments",
                getattr(self, "discarded_func_assignments", 0) + 1,
            )
            return
        object.__setattr__(self, name, value)


class FirstEpisodeGuardTests(unittest.TestCase):
    """The guard's exact contract, with controlled offsets.

    The wrapper partitions incoming reset IDs; the unchanged original term
    runs only for eligible IDs; each pending ID gets exactly one suppressed
    first episode, recorded as separate startup evidence with its physical
    length read off the live clock; the wrapper dismantles once nothing is
    pending and restores the original term on exceptions.
    """

    def _armed(self, offsets: list[int], evidence_path: Path | None = None):
        runner, env = _make()
        spy_calls: list[list[int]] = []
        spy_params: list[dict] = []
        cfg = env.curriculum_manager.get_term_cfg("terrain_levels")

        def _original_term(env_: FakeMjEnv, env_ids, **params) -> torch.Tensor:  # noqa: ANN001, ANN003
            ids = (
                env_ids.tolist()
                if isinstance(env_ids, torch.Tensor)
                else list(range(NUM_ENVS))
            )
            spy_calls.append(ids)
            spy_params.append(dict(params))
            return torch.tensor(0.5)

        cfg.func = _original_term
        guard = _install_first_episode_guard(
            env, torch.tensor(offsets, dtype=torch.long), evidence_path=evidence_path
        )
        return env, guard, spy_calls, cfg, spy_params

    def test_offset_zero_environments_are_eligible_from_the_start(self) -> None:
        env, _guard, spy_calls, cfg, _spy_params = self._armed([0, 5, 0, 9])
        result = cfg.func(env, torch.tensor([0, 2]), command_name="twist")
        self.assertEqual(spy_calls, [[0, 2]])
        self.assertEqual(float(result), 0.5)

    def test_pending_first_episode_is_suppressed_once_then_eligible(self) -> None:
        env, guard, spy_calls, cfg, _spy_params = self._armed([0, 5, 5, 9])
        env.episode_length_buf[1] = 5 + 7  # the shortened episode ran 7 real steps
        result = cfg.func(env, torch.tensor([1]), command_name="twist")
        self.assertEqual(
            spy_calls, [], "the suppressed ID must not reach the original term"
        )
        # A call whose every ID is pending returns the current terrain-level
        # mean without invoking the term (plan §4.2).
        self.assertTrue(
            torch.allclose(result, env.terrain.terrain_levels.float().mean())
        )
        self.assertFalse(bool(guard["pending"][1]))
        # The second episode end of the same environment is eligible again.
        result = cfg.func(env, torch.tensor([1]), command_name="twist")
        self.assertEqual(spy_calls, [[1]])
        self.assertEqual(float(result), 0.5)

    def test_manager_params_reach_the_eligible_term_untouched(self) -> None:
        # mjlab calls term cfg funcs as func(env, env_ids, **term_cfg.params)
        # (curriculum_manager.py:116); the wrapper must forward them. This is
        # the contract the first GPU fixture caught missing.
        env, _guard, spy_calls, cfg, spy_params = self._armed([0, 5, 0, 9])
        cfg.func(env, torch.tensor([0, 2]), command_name="twist", asset_cfg="robot")
        self.assertEqual(spy_calls, [[0, 2]])
        self.assertEqual(spy_params, [{"command_name": "twist", "asset_cfg": "robot"}])

    def test_mixed_partition_calls_the_term_only_for_eligible_ids(self) -> None:
        env, guard, spy_calls, cfg, _spy_params = self._armed([0, 5, 0, 9])
        env.episode_length_buf[1] = 5 + 3
        env.episode_length_buf[3] = 9 + 4
        cfg.func(env, torch.tensor([0, 1, 2, 3]), command_name="twist")
        self.assertEqual(spy_calls, [[0, 2]])
        self.assertEqual(
            guard["records"],
            [
                {
                    "env": 1,
                    "offset": 5,
                    "physical_length": 3,
                    "row": 0,
                    "reason": GUARD_REASON,
                },
                {
                    "env": 3,
                    "offset": 9,
                    "physical_length": 4,
                    "row": 0,
                    "reason": GUARD_REASON,
                },
            ],
        )
        # Nothing is pending any more, so the wrapper has dismantled itself.
        self.assertTrue(guard["state"]["removed"])
        cfg.func(env, torch.tensor([1, 3]), command_name="twist")
        self.assertEqual(spy_calls, [[0, 2], [1, 3]], "the original term is live again")

    def test_all_pending_returns_the_current_mean_without_the_term(self) -> None:
        env, guard, spy_calls, cfg, _spy_params = self._armed([3, 3, 3, 3])
        result = cfg.func(env, None, command_name="twist")
        self.assertEqual(spy_calls, [], "an all-pending reset must not invoke the term")
        expected = env.terrain.terrain_levels.float().mean()
        self.assertTrue(torch.allclose(result, expected))
        self.assertEqual(len(guard["records"]), NUM_ENVS)

    def test_evidence_records_physical_length_as_clock_minus_offset(self) -> None:
        runner, env = _make()
        env.curriculum_manager.get_term_cfg("terrain_levels").func = (
            lambda env_, ids, **params: None
        )  # noqa: ANN001, ANN003
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp) / "initial_episode_guard.jsonl"
            _install_first_episode_guard(
                env,
                torch.tensor([5, 0, 0, 0], dtype=torch.long),
                evidence_path=evidence,
            )
            env.episode_length_buf[0] = 12
            env.curriculum_manager.get_term_cfg("terrain_levels").func(
                env, torch.tensor([0]), command_name="twist"
            )
            lines = evidence.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(
            json.loads(lines[0]),
            {
                "env": 0,
                "offset": 5,
                "physical_length": 7,
                "row": 0,
                "reason": GUARD_REASON,
            },
        )

    def test_exception_restores_the_original_term(self) -> None:
        runner, env = _make()
        cfg = env.curriculum_manager.get_term_cfg("terrain_levels")

        def _explode(env_, ids, **params):  # noqa: ANN001, ANN003
            raise RuntimeError("curriculum backend gone")

        cfg.func = _explode
        guard = _install_first_episode_guard(
            env, torch.tensor([5, 0, 0, 0], dtype=torch.long)
        )
        with self.assertRaisesRegex(RuntimeError, "curriculum backend"):
            env.curriculum_manager.get_term_cfg("terrain_levels").func(
                env, torch.tensor([0, 1]), command_name="twist"
            )
        self.assertTrue(guard["state"]["removed"])
        self.assertEqual(guard["records"], [])
        self.assertIs(
            env.curriculum_manager.get_term_cfg("terrain_levels").func, _explode
        )

    def test_guard_install_verification_refuses_a_discarding_cfg(self) -> None:
        runner, env = _make()
        env.curriculum_manager._term_cfgs["terrain_levels"] = DiscardingFuncCfg(
            func=lambda env_, ids, **params: None
        )  # noqa: ANN001, ANN003
        with self.assertRaisesRegex(StartupCompatibilityError, "did not install"):
            _install_first_episode_guard(
                env, torch.tensor([5, 0, 0, 0], dtype=torch.long)
            )

    def test_guard_suppression_leaves_rows_and_origins_untouched(self) -> None:
        env, _guard, spy_calls, cfg, _spy_params = self._armed([0, 5, 5, 9])
        levels_before = env.terrain.terrain_levels.clone()
        origins_before = env.terrain.env_origins.clone()
        cfg.func(env, torch.tensor([1, 2]), command_name="twist")
        self.assertEqual(spy_calls, [])
        self.assertTrue(torch.equal(env.terrain.terrain_levels, levels_before))
        self.assertTrue(torch.equal(env.terrain.env_origins, origins_before))

    def test_guard_suppression_clears_progress_accumulators_only(self) -> None:
        # Plan §5: the artificial shortened episode must not leak into the
        # first eligible episode's efficiency, so suppression clears the two
        # accumulators -- without touching rows and without an audit row.
        env, guard, spy_calls, cfg, _spy_params = self._armed([0, 5, 5, 9])
        state = progress_buffers(env)
        state["command_progress"] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        state["commanded_path"] = torch.tensor([5.0, 6.0, 7.0, 8.0])
        levels_before = env.terrain.terrain_levels.clone()

        cfg.func(env, torch.tensor([1, 2]), command_name="twist")

        self.assertEqual(spy_calls, [], "suppressed IDs never reach the term")
        self.assertTrue(
            torch.equal(state["command_progress"], torch.tensor([1.0, 0.0, 0.0, 4.0]))
        )
        self.assertTrue(
            torch.equal(state["commanded_path"], torch.tensor([5.0, 0.0, 0.0, 8.0]))
        )
        self.assertTrue(torch.equal(env.terrain.terrain_levels, levels_before))
        # Only startup suppression evidence exists for this reset.
        self.assertEqual([record["env"] for record in guard["records"]], [1, 2])
        self.assertFalse(hasattr(env, "_curriculum_audit"))


class CommandProgressDeficitTests(unittest.TestCase):
    """Plan §3 values of the slopes anti-loitering term, before its weight.

    The configured weight is -0.5: the raw values below are what the reward
    manager multiplies. Stationary costs 1 (0.5 per step), full backward 2
    (1.0), and tracking at or above the command is free. Overspeed earns
    nothing because the fraction is clamped, and a zero command fabricates no
    penalty.
    """

    def _reward(self, command: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        env = SimpleNamespace(
            scene={
                "robot": SimpleNamespace(
                    data=SimpleNamespace(root_link_lin_vel_b=velocity)
                )
            },
            command_manager=SimpleNamespace(get_command=lambda name: command),
        )
        return command_progress_deficit(env, "twist")

    def test_tracking_at_command_speed_costs_nothing(self) -> None:
        value = self._reward(
            torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        )
        self.assertAlmostEqual(float(value), 0.0, places=6)

    def test_overspeed_is_clamped_to_free(self) -> None:
        value = self._reward(
            torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        )
        self.assertAlmostEqual(float(value), 0.0, places=6)

    def test_stationary_under_a_command_costs_one(self) -> None:
        value = self._reward(
            torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        )
        self.assertAlmostEqual(float(value), 1.0, places=6)

    def test_half_backward_costs_one_and_a_half(self) -> None:
        value = self._reward(
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[-0.5, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        )
        self.assertAlmostEqual(float(value), 1.5, places=6)

    def test_full_backward_reaches_the_maximum_of_two(self) -> None:
        value = self._reward(
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        )
        self.assertAlmostEqual(float(value), 2.0, places=6)

    def test_zero_command_costs_nothing_at_any_speed(self) -> None:
        value = self._reward(
            torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        )
        self.assertAlmostEqual(float(value), 0.0, places=6)


class DefaultPathTests(unittest.TestCase):
    """Helper-level no-op only; full trajectory bit-equivalence is not tested here."""

    def test_no_knob_is_a_noop(self) -> None:
        runner, env = _make()
        rng_before = _rng_state()
        self.assertIsNone(maybe_seeded_startup(runner, environ={}))
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(runner.audit_events, [])
        self.assertEqual(rng_before, _rng_state())
        self.assertIsNone(maybe_seeded_startup(runner, environ={KNOB: ""}))
        self.assertEqual(env.reset_calls, [])

    def test_knob_and_diagnostics_knob_drive_the_full_path(self) -> None:
        runner, env = _make()
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = Path(tmp) / "seed.json"
            seed_path.write_text(
                json.dumps(_seed_file(env.occupancy) | {"path": str(seed_path)})
            )
            diagnostics = Path(tmp) / "training_start.json"
            record = maybe_seeded_startup(
                runner,
                environ={KNOB: str(seed_path), DIAGNOSTICS_KNOB: str(diagnostics)},
            )
            self.assertIsNotNone(record)
            self.assertTrue(diagnostics.is_file())
            self.assertEqual(runner.mj_env.terrain.terrain_types.tolist(), [1, 1, 3, 2])
            self.assertEqual(len(env.reset_calls), 1)


class DepthStartupInputTests(unittest.TestCase):
    def test_relocation_refreshes_packed_and_teacher_views_from_one_primed_result(self):
        runner, env = _make()
        runner.config.update(task_id="Unitree-Go2-Rough-G1Cmd-Depth")
        runner.config["contract"].update(
            actor_observation_dim=47,
            critic_observation_dim=261,
            teacher_observation_dim=234,
        )
        original_compute = env.observation_manager.compute

        def compute_depth(update_history=False):
            original_compute(update_history=update_history)
            return {
                "actor": torch.zeros(NUM_ENVS, 47),
                "camera": torch.full((NUM_ENVS, 1, 58, 87), 0.25),
                "critic": torch.zeros(NUM_ENVS, 261),
                "teacher": torch.full((NUM_ENVS, 234), 9.0),
            }

        env.observation_manager.compute = compute_depth
        cache, refreshes = {}, []

        def refresh(observation, info=None):
            refreshes.append(observation)
            cache["teacher"] = observation["teacher"].clone()
            return torch.cat(
                (observation["actor"], observation["camera"].flatten(1)), dim=1
            ), observation["critic"]

        runner.env.refresh_observations = refresh
        runner.env.teacher_observations = lambda: cache["teacher"]
        apply_seeded_startup(runner, _seed_file(env.occupancy))

        self.assertEqual(tuple(runner.actor_raw.shape), (NUM_ENVS, 5093))
        self.assertTrue(
            torch.equal(runner.actor_raw[:, 47:], torch.full((NUM_ENVS, 5046), 0.25))
        )
        self.assertTrue(
            torch.equal(
                runner.env.teacher_observations(), torch.full((NUM_ENVS, 234), 9.0)
            )
        )
        self.assertEqual(runner.trainer.actor_normalizer.updates, 0)
        self.assertEqual(runner.trainer.critic_normalizer.updates, 0)
        self.assertEqual(
            (
                len(refreshes),
                env.observation_manager.computes,
                env.observation_manager.resets,
                env.observation_manager.history_updates,
            ),
            (1, 1, 1, 1),
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
