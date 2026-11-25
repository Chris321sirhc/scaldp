"""H-E27 Phase B: the task registry, and every view it replaced.

Each view is compared against a frozen literal copy of the value on `main` before
the registry landed (taken from the lane's base commit's `trudi/config.py`,
`trudi/action_matching.py`, `src/scaldp/analysis/registry.py` and `src/scaldp/analysis/manifest_helper.py`),
so the refactor cannot silently move a number. The lookup, the spec-derived defaults
and the config-surface coverage sit beside the equality tests.
"""

from __future__ import annotations

import dataclasses
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from scaldp.analysis.manifest_helper import _PROFILE_BY_DIMS
from scaldp.analysis.registry import ENVIRONMENT_PROFILES
from scaldp.supervision.action_matching_config import (
    ACTION_MATCHING_TASK_CONTRACTS,
    action_matching_task_contracts,
)
from scaldp.config import (
    G1_TASK_CONTRACT,
    MODE_SUFFIXES,
    NON_G1_TASK_CONTRACTS,
    NON_G1_TASKS,
    TASKS,
    load_config_mapping,
    qualitative_profile_spec,
)
from scaldp.supervision.manifests import DEFAULT_TEACHER_MANIFEST, ManifestError
from scaldp.envs.mjlab import MjlabAdapter, build_mjlab_env
from scaldp.envs.mixed_recipe import MIXED_FAMILY_TASK_ID
from scaldp.tasks import (
    ROBOT_SPECS,
    RobotSpec,
    TASK_SPECS,
    TaskSpec,
    get_robot_spec,
    get_task_spec,
    overlay_directory,
    teacher_contract_for_task,
)


ROOT = Path(__file__).resolve().parents[2]


# Frozen literal copies of today's values, from `main` before the first edit of
# this lane. Never derive these from the registry: the comparison is the point.
FROZEN_TASKS = {
    "Unitree-G1-Stairs": "stairs",
    "Unitree-G1-Stairs-Clean": "stairs",
    "Unitree-G1-Stairs-Noisy": "stairs",
    "Unitree-G1-Stairs-Noisy2": "stairs",
    "Unitree-G1-Slopes": "slopes",
    "Unitree-G1-Slopes-Clean": "slopes",
    "Unitree-G1-Slopes-Noisy": "slopes",
    "Unitree-G1-Slopes-Noisy2": "slopes",
    "Unitree-G1-RandomRough": "rough",
    "Unitree-G1-RandomRough-Clean": "rough",
    "Unitree-G1-RandomRough-Noisy": "rough",
    "Unitree-G1-RandomRough-Noisy2": "rough",
    "Unitree-G1-Waves": "waves",
    "Unitree-G1-Waves-Clean": "waves",
    "Unitree-G1-Waves-Noisy": "waves",
    "Unitree-G1-Waves-Noisy2": "waves",
    "Unitree-G1-RoughOnly": "rough",
    "Unitree-G1-RoughOnly-Clean": "rough",
    "Unitree-G1-RoughOnly-Noisy": "rough",
    "Unitree-G1-RoughOnly-Noisy2": "rough",
    "Ant-Flat": "flat",
    "Unitree-G1-Stairs-TeacherBox": "stairs",
    # H-E27 Phase D: the four Go2 Stairs rows. Never derive.
    "Unitree-Go2-Stairs": "stairs",
    "Unitree-Go2-Stairs-Clean": "stairs",
    "Unitree-Go2-Stairs-G1Cmd": "stairs",
    "Unitree-Go2-Stairs-G1Cmd-Clean": "stairs",
    # H-E32: the recipe A env-side teacherbox (G1 arm C's pattern on Go2).
    "Unitree-Go2-Stairs-G1Cmd-TeacherBox": "stairs",
    # H-E42: recipe A on the other three families. Never derive.
    "Unitree-Go2-Slopes-G1Cmd": "slopes",
    "Unitree-Go2-Slopes-G1Cmd-Clean": "slopes",
    "Unitree-Go2-RandomRough-G1Cmd": "rough",
    "Unitree-Go2-RandomRough-G1Cmd-Clean": "rough",
    "Unitree-Go2-Waves-G1Cmd": "waves",
    "Unitree-Go2-Waves-G1Cmd-Clean": "waves",
}
FROZEN_NON_G1_TASKS = {
    "Ant-Flat": "flat",
    # H-E27 Phase D: the four Go2 Stairs rows are campaign tasks of a second
    # terrain-grid robot. Never derive: the comparison is the point.
    "Unitree-Go2-Stairs": "stairs",
    "Unitree-Go2-Stairs-Clean": "stairs",
    "Unitree-Go2-Stairs-G1Cmd": "stairs",
    "Unitree-Go2-Stairs-G1Cmd-Clean": "stairs",
    # H-E32: the recipe A env-side teacherbox.
    "Unitree-Go2-Stairs-G1Cmd-TeacherBox": "stairs",
    # H-E42: recipe A on the other three families.
    "Unitree-Go2-Slopes-G1Cmd": "slopes",
    "Unitree-Go2-Slopes-G1Cmd-Clean": "slopes",
    "Unitree-Go2-RandomRough-G1Cmd": "rough",
    "Unitree-Go2-RandomRough-G1Cmd-Clean": "rough",
    "Unitree-Go2-Waves-G1Cmd": "waves",
    "Unitree-Go2-Waves-G1Cmd-Clean": "waves",
}
FROZEN_G1_TASK_CONTRACT = (285, 300, 29, 50)
FROZEN_NON_G1_TASK_CONTRACTS = {
    "Ant-Flat": (48, 48, 8, 60),
    # H-E27 Phase D: the measured Go2 Stairs contract (build+reset in the image).
    "Unitree-Go2-Stairs": (234, 261, 12, 50),
    "Unitree-Go2-Stairs-Clean": (234, 261, 12, 50),
    "Unitree-Go2-Stairs-G1Cmd": (234, 261, 12, 50),
    "Unitree-Go2-Stairs-G1Cmd-Clean": (234, 261, 12, 50),
    # S-T-GO2-STUDENT-AM: the unfiltered Go2 rough grid, measured in the image.
    "Unitree-Go2-Rough": (234, 261, 12, 50),
    # H-E32: the recipe A env-side teacherbox, measured by build, reset and 5
    # steps on 2 envs in the image.
    "Unitree-Go2-Stairs-G1Cmd-TeacherBox": (234, 261, 12, 50),
    # H-E42: measured by build, reset and 3 steps in the image, 2026-09-28.
    "Unitree-Go2-Slopes-G1Cmd": (234, 261, 12, 50),
    "Unitree-Go2-Slopes-G1Cmd-Clean": (234, 261, 12, 50),
    "Unitree-Go2-RandomRough-G1Cmd": (234, 261, 12, 50),
    "Unitree-Go2-RandomRough-G1Cmd-Clean": (234, 261, 12, 50),
    "Unitree-Go2-Waves-G1Cmd": (234, 261, 12, 50),
    "Unitree-Go2-Waves-G1Cmd-Clean": (234, 261, 12, 50),
    # H-E47: recipe A on the whole Go2 rough grid, measured by the routed build,
    # reset and 3 steps on 2 envs in the image, 2026-09-29.
    "Unitree-Go2-Rough-G1Cmd": (234, 261, 12, 50),
}
FROZEN_ENVIRONMENT_PROFILES = {
    "g1_velocity": {
        "profile_id": "g1_velocity",
        "action_dim": 29,
        "actor_obs_dim": 285,
        "critic_obs_dim": 300,
        "terrain_grid": (10, 20),
        "terrain_families": ("stairs", "slopes", "rough", "waves"),
        "control_dt": 0.02,
        "observation_contract": "privileged_285_300",
    },
    "ant_flat": {
        "profile_id": "ant_flat",
        "action_dim": 8,
        "actor_obs_dim": 48,
        "critic_obs_dim": 48,
        "terrain_grid": None,
        "terrain_families": (),
        "control_dt": 1 / 60,
        "observation_contract": "flat_48",
    },
    # H-E27 Phase D: the measured Go2 contract (build+reset in the image), the
    # shared 10x20 grid and 50 Hz control, stairs the only family this phase.
    "go2_velocity": {
        "profile_id": "go2_velocity",
        "action_dim": 12,
        "actor_obs_dim": 234,
        "critic_obs_dim": 261,
        "terrain_grid": (10, 20),
        "terrain_families": ("stairs",),
        "control_dt": 0.02,
        "observation_contract": "privileged_234_261",
    },
}
FROZEN_PROFILE_BY_DIMS = {
    (388, 415, 12): "go2_fwdscan_velocity",
    (285, 300, 29): "g1_velocity",
    (48, 48, 8): "ant_flat",
    (234, 261, 12): "go2_velocity",
}
FROZEN_MODE_SUFFIX_TUPLE = ("-Clean", "-Noisy", "-Noisy2")


class FrozenViewEqualityTests(unittest.TestCase):
    """Every name the old code carried as a literal equals its frozen copy."""

    def test_task_view_equals_the_frozen_literal(self) -> None:
        stairs_depth = "Unitree-Go2-Stairs-G1Cmd-Depth"
        self.assertEqual(
            {key: value for key, value in TASKS.items() if key != stairs_depth and not key.endswith("-FwdScan")},
            FROZEN_TASKS,
        )
        self.assertEqual(TASKS[stairs_depth], "stairs")

    def test_non_g1_task_view_equals_the_frozen_literal(self) -> None:
        stairs_depth = "Unitree-Go2-Stairs-G1Cmd-Depth"
        self.assertEqual(
            {key: value for key, value in NON_G1_TASKS.items() if key != stairs_depth and not key.endswith("-FwdScan")},
            FROZEN_NON_G1_TASKS,
        )
        self.assertEqual(NON_G1_TASKS[stairs_depth], "stairs")

    def test_g1_task_contract_literal_is_unchanged(self) -> None:
        self.assertEqual(G1_TASK_CONTRACT, FROZEN_G1_TASK_CONTRACT)

    def test_non_g1_contract_view_equals_the_frozen_literal(self) -> None:
        # The schema-2 depth rows and the PF4b privileged teacher row carry the
        # measured 47/1222/12 contract instead of the frozen scan contract, so
        # they are asserted on their own line below.
        depth_ids = {
            "Unitree-Go2-Rough-G1Cmd-Depth",
            "Unitree-Go2-Stairs-G1Cmd-Depth",
            "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
        }
        self.assertEqual(
            {
                key: value
                for key, value in NON_G1_TASK_CONTRACTS.items()
                if key not in depth_ids and not key.endswith("-FwdScan")
            },
            FROZEN_NON_G1_TASK_CONTRACTS,
        )
        self.assertEqual(
            {key: NON_G1_TASK_CONTRACTS[key] for key in depth_ids},
            {key: (47, 1222, 12, 50) for key in depth_ids},
        )

    def test_action_matching_allowlist_is_derived_off_the_flag(self) -> None:
        # The frozen literal copy of this table is gone (Chris, 2026-10-17):
        # the per-task `action_matching` flag is the allowlist, and a test that
        # re-copied the rows would force a second edit on every new task. The
        # module table provably derives from the live registry instead, and
        # admission/refusal behaviour is checked off the flag below and in
        # tests/trudi/test_action_matching_ant_contract.py (LockTests).
        self.assertEqual(
            ACTION_MATCHING_TASK_CONTRACTS, action_matching_task_contracts()
        )
        flagged = {
            task_id
            for task_id, spec in TASK_SPECS.items()
            if spec.action_matching
        }
        self.assertEqual(set(ACTION_MATCHING_TASK_CONTRACTS), flagged)
        self.assertIn("Unitree-Go2-Rough-G1Cmd-Depth", flagged)

    def _synthetic_am_task(self, flagged: bool) -> TaskSpec:
        # A schema-2 depth row of a family the real registry does not carry as
        # depth today; only the flag varies between the two tests.
        return TaskSpec(
            task_id="Unitree-Go2-Waves-G1Cmd-Depth",
            robot="go2",
            family="waves",
            mode="",
            actor_obs_dim=47,
            critic_obs_dim=1222,
            action_dim=12,
            control_frequency_hz=50,
            action_term="joint_pos",
            has_terrain_grid=True,
            has_twist_command=True,
            analysis_profile="go2_depth_velocity_v2",
            campaign_task=True,
            action_matching=flagged,
            supports_bridged_eval=False,
            eval_lateral_command=None,
            eval_actor_scan_unoise=None,
            play_grid=None,
            train_grid=None,
            camera_shape=(1, 58, 87),
            teacher_kind="actor_camera",
            observation_schema_version=2,
        )

    def test_a_flagged_synthetic_task_is_admitted_with_no_other_edit(self) -> None:
        # Flagging a synthetic row admits it with the contract derived from the
        # row itself; nothing else in the tree is edited. This is the proof the
        # single-source rule asks for.
        synthetic = self._synthetic_am_task(True)
        table = action_matching_task_contracts(
            {**TASK_SPECS, synthetic.task_id: synthetic}
        )
        row = table[synthetic.task_id]
        self.assertEqual(
            (
                row.actor_obs_dim,
                row.critic_obs_dim,
                row.action_dim,
                row.control_frequency_hz,
                row.dt,
                row.action_term,
                row.gridless,
            ),
            (47, 1222, 12, 50, 0.02, "joint_pos", False),
        )
        # The real rows are unchanged beside it.
        self.assertEqual(
            {k: v for k, v in table.items() if k != synthetic.task_id},
            ACTION_MATCHING_TASK_CONTRACTS,
        )

    def test_an_unflagged_synthetic_task_stays_refused(self) -> None:
        unflagged = self._synthetic_am_task(False)
        table = action_matching_task_contracts(
            {**TASK_SPECS, unflagged.task_id: unflagged}
        )
        self.assertNotIn(unflagged.task_id, table)

    def test_environment_profiles_table_is_unchanged(self) -> None:
        self.assertEqual(
            {
                profile_id: dataclasses.asdict(profile)
                for profile_id, profile in ENVIRONMENT_PROFILES.items()
                if profile_id not in (
                    "go2_depth_velocity", "go2_depth_velocity_v2", "go2_fwdscan_velocity"
                )
            },
            FROZEN_ENVIRONMENT_PROFILES,
        )

    def test_profile_by_dims_view_equals_the_frozen_literal(self) -> None:
        self.assertEqual(
            {
                key: value
                for key, value in _PROFILE_BY_DIMS.items()
                if value != "go2_depth_velocity_v2"
            },
            FROZEN_PROFILE_BY_DIMS,
        )

    def test_mode_suffix_slice_equals_the_frozen_tuple(self) -> None:
        # The suffix tuples that used to be written out at two sites in
        # `trudi/config.py` are `MODE_SUFFIXES[1:]` now. The behaviour they drove
        # is pinned through `qualitative_profile_spec`, which reads the slice.
        self.assertEqual(MODE_SUFFIXES[1:], FROZEN_MODE_SUFFIX_TUPLE)
        bare = qualitative_profile_spec(
            "task-default", "Unitree-G1-Stairs", (1.0, 0.0, 0.0)
        )
        self.assertEqual(bare["observation_mode"], "bare_unoise")
        for suffix in MODE_SUFFIXES[1:]:
            with self.subTest(suffix=suffix):
                suffixed = qualitative_profile_spec(
                    "task-default", f"Unitree-G1-Stairs{suffix}", (1.0, 0.0, 0.0)
                )
                self.assertEqual(
                    suffixed["observation_mode"], "explicit_task_noise_mode"
                )
                with self.assertRaisesRegex(ValueError, "bare Unoise"):
                    qualitative_profile_spec(
                        "clean-qualitative",
                        f"Unitree-G1-Stairs{suffix}",
                        (1.0, 0.0, 0.0),
                    )


def fake_env(
    actor_dim: int, critic_dim: int, action_dim: int, step_dt: float, num_envs: int = 4
):
    """The smallest object MjlabAdapter.__init__ actually touches."""
    import torch

    observation = {
        "actor": torch.zeros(num_envs, actor_dim),
        "critic": torch.zeros(num_envs, critic_dim),
    }
    return SimpleNamespace(
        device="cpu",
        num_envs=num_envs,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
        action_manager=SimpleNamespace(total_action_dim=action_dim),
        step_dt=step_dt,
        reset=lambda: (observation, {}),
    )


class RegistryLookupTests(unittest.TestCase):
    def test_an_unknown_id_raises_and_never_falls_back(self) -> None:
        # Unitree-Go2-Flat: registered in mjlab, no TaskSpec row. It stands in for
        # Unitree-Go2-Rough, which gained a row with S-T-GO2-STUDENT-AM.
        for task_id in ("Not-A-Task", "", "Unitree-Go2-Flat", None):
            with self.subTest(task_id=task_id):
                with self.assertRaises(ValueError) as raised:
                    get_task_spec(task_id)  # type: ignore[arg-type]
                self.assertIn("unknown task", str(raised.exception))

    def test_an_explicit_contract_that_contradicts_the_spec_raises(self) -> None:
        for expected, step_dt in (
            ((285, 300, 29), 1 / 60),
            ((48, 48, 8), 0.02),
            ((285, 300, 29), 0.02),
        ):
            with self.subTest(expected=expected, step_dt=step_dt):
                with self.assertRaises(ValueError):
                    MjlabAdapter(
                        fake_env(48, 48, 8, 1 / 60),
                        "Ant-Flat",
                        expected=expected,
                        expected_step_dt=step_dt,
                    )

    def test_an_explicit_contract_that_agrees_with_the_spec_passes(self) -> None:
        adapter = MjlabAdapter(
            fake_env(48, 48, 8, 1 / 60),
            "Ant-Flat",
            expected=(48, 48, 8),
            expected_step_dt=1 / 60,
        )
        self.assertEqual(adapter.task_id, "Ant-Flat")


class RegistryAgreementTests(unittest.TestCase):
    def test_every_g1_spec_matches_the_locked_contract(self) -> None:
        for spec in TASK_SPECS.values():
            if spec.robot != "g1":
                continue
            with self.subTest(task_id=spec.task_id):
                self.assertEqual(
                    (
                        spec.actor_obs_dim,
                        spec.critic_obs_dim,
                        spec.action_dim,
                        spec.control_frequency_hz,
                    ),
                    FROZEN_G1_TASK_CONTRACT,
                )

    def test_every_analysis_profile_agrees_with_the_environment_profile(self) -> None:
        for spec in TASK_SPECS.values():
            with self.subTest(task_id=spec.task_id):
                self.assertIn(spec.analysis_profile, ENVIRONMENT_PROFILES)
                profile = ENVIRONMENT_PROFILES[spec.analysis_profile]
                self.assertEqual(
                    (profile.actor_obs_dim, profile.critic_obs_dim, profile.action_dim),
                    spec.contract,
                )
                self.assertEqual(profile.control_dt, spec.step_dt)
                self.assertEqual(
                    profile.terrain_grid is not None, spec.has_terrain_grid
                )

    def test_every_overlay_in_trudi_configs_matches_its_spec(self) -> None:
        # The historical schema-1 depth smoke deliberately stays at its recorded
        # identity: the schema-2 task refuses it for fresh training, and the
        # current depth overlay is candidate_a_go2_depth_smoke_schema2.yaml.
        historical_depth_smoke = "candidate_a_go2_depth_smoke.yaml"
        # The brief's direction and then some: every campaign spec with an
        # overlay in configs/trudi/ has a contract equal to the overlay's, and
        # no overlay there names a task the registry does not carry. The
        # overlay's contract includes shared defaults and its extends chain,
        # exactly as the per-lane loaders resolve it before validation.
        checked: set[str] = set()
        # rglob: robot overlays live in subdirectories since Phase C/D
        # (configs/trudi/<robot>/<family>.yaml); every overlay the tree ships
        # must agree with the registry.
        for path in sorted((ROOT / "configs/trudi").rglob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not ({"task_id", "extends"} & raw.keys()):
                continue
            resolved = load_config_mapping(path)
            if path.name in {"go2_depth_kd.yaml", "go2_depth_am.yaml"}:
                # These exact inherited fragments are not runnable overlays.
                self.assertNotIn("task_id", resolved)
                self.assertEqual(resolved["contract"]["teacher_kind"], "fwdscan_actor")
                continue
            task_id = str(resolved["task_id"])
            if path.name == "candidate_a_go2_depth_smoke.yaml":
                # CW-46-03: the historical schema-1 depth smoke keeps its
                # recorded identity; the schema-2 task refuses it for fresh
                # training and the current overlay is
                # candidate_a_go2_depth_smoke_schema2.yaml.
                self.assertEqual(int(raw["contract"]["observation_schema_version"]), 1)
                continue
            self.assertIn(task_id, TASK_SPECS, path.name)
            spec = get_task_spec(task_id)
            contract = resolved["contract"]
            with self.subTest(overlay=path.name):
                self.assertEqual(
                    (
                        int(contract["actor_observation_dim"]),
                        int(contract["critic_observation_dim"]),
                        int(contract["action_dim"]),
                        int(contract["control_frequency_hz"]),
                    ),
                    (
                        spec.actor_obs_dim,
                        spec.critic_obs_dim,
                        spec.action_dim,
                        spec.control_frequency_hz,
                    ),
                )
            checked.add(task_id)
        # The family and Ant overlays must be present so this test cannot pass
        # vacuously.
        self.assertTrue(
            {
                "Unitree-G1-Stairs",
                "Unitree-G1-Slopes",
                "Unitree-G1-RandomRough",
                "Unitree-G1-Waves",
                "Ant-Flat",
            }
            <= checked
        )


# ---------------------------------------------------------------------------
# H-E27 Phase C: the robot axis
# ---------------------------------------------------------------------------

# Frozen literal copies of today's robot values, taken from the G1 literals the
# code carried before this lane (gait_probe.py's joints and feet, teachers.py's
# gate pair, manifests.py's default, oracle_env.py's mixed id). Never derive
# these from ROBOT_SPECS: the comparison is the point.
FROZEN_G1_ROBOT = {
    "robot": "g1",
    "task_prefix": "Unitree-G1-",
    "name_prefix": "",
    "teacher_contract": (285, 29),
    "teacher_manifest": "configs/karam_specialists/artifacts.json",
    "mixed_task_id": "Unitree-G1-Rough",
    # S-T-GO2-STUDENT-AM: the field is new, its G1 value is the old
    # action_matching_runner.STAIRS_SLICE_TASK_ID literal.
    "stairs_slice_task_id": "Unitree-G1-Stairs",
    "foot_bodies": ("left_ankle_roll_link", "right_ankle_roll_link"),
    "leg_joints": (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_pitch",
        "ankle_roll",
    ),
}
FROZEN_ANT_ROBOT = {
    "robot": "ant",
    "task_prefix": None,
    "name_prefix": "ant",
    "teacher_contract": (48, 8),
    "teacher_manifest": None,
    "mixed_task_id": None,
    "stairs_slice_task_id": None,
    "foot_bodies": (),
    "leg_joints": (),
}
FROZEN_G1_EVAL_FIELDS = {
    "supports_bridged_eval": True,
    "eval_lateral_command": (0.0, 0.0),
    "eval_actor_scan_unoise": (-0.1, 0.1),
    "play_grid": (5, 5),
    "train_grid": (10, 20),
}
FROZEN_ANT_EVAL_FIELDS = {
    "supports_bridged_eval": False,
    "eval_lateral_command": None,
    "eval_actor_scan_unoise": None,
    "play_grid": None,
    "train_grid": None,
}
BRIDGED_LOCK_MESSAGE = (
    "bridged evaluation profiles are locked to the G1 contract and 50 Hz"
)


class RobotRegistryTests(unittest.TestCase):
    def test_the_g1_robot_row_equals_the_frozen_literal(self) -> None:
        self.assertEqual(dataclasses.asdict(ROBOT_SPECS["g1"]), FROZEN_G1_ROBOT)

    def test_the_ant_robot_row_equals_the_frozen_literal(self) -> None:
        self.assertEqual(dataclasses.asdict(ROBOT_SPECS["ant"]), FROZEN_ANT_ROBOT)

    def test_the_g1_manifest_row_equals_manifests_default(self) -> None:
        # The pin the comment in trudi/manifests.py promises: tasks.py repeats the
        # path as a literal (it must stay a stdlib-only leaf), and this test is
        # what keeps the two from drifting.
        self.assertEqual(ROBOT_SPECS["g1"].teacher_manifest, DEFAULT_TEACHER_MANIFEST)

    def test_an_unknown_robot_raises_and_never_falls_back(self) -> None:
        # go2 has a real row since Phase D; the unknown is a robot nobody has
        # registered.
        for robot in ("spot", "", "G1", None):
            with self.subTest(robot=robot):
                with self.assertRaises(ValueError) as raised:
                    get_robot_spec(robot)  # type: ignore[arg-type]
                self.assertIn("unknown robot", str(raised.exception))


class EvaluationFieldTests(unittest.TestCase):
    def test_every_g1_spec_carries_the_frozen_evaluation_fields(self) -> None:
        for spec in TASK_SPECS.values():
            if spec.robot != "g1":
                continue
            with self.subTest(task_id=spec.task_id):
                self.assertEqual(
                    {name: getattr(spec, name) for name in FROZEN_G1_EVAL_FIELDS},
                    FROZEN_G1_EVAL_FIELDS,
                )

    def test_ant_declares_no_bridged_evaluation_contract(self) -> None:
        spec = get_task_spec("Ant-Flat")
        self.assertEqual(
            {name: getattr(spec, name) for name in FROZEN_ANT_EVAL_FIELDS},
            FROZEN_ANT_EVAL_FIELDS,
        )

    def test_a_bridged_profile_on_ant_still_raises_with_todays_message(self) -> None:
        # The lock fires before any mjlab machinery runs, so the numeric
        # arguments below are never used.
        with self.assertRaises(ValueError) as raised:
            build_mjlab_env("Ant-Flat", 2, "cpu", 0, evaluation_profile="play_headline")
        self.assertEqual(str(raised.exception), BRIDGED_LOCK_MESSAGE)

    def test_an_unknown_profile_still_raises_before_the_lock(self) -> None:
        with self.assertRaises(ValueError) as raised:
            build_mjlab_env("Ant-Flat", 2, "cpu", 0, evaluation_profile="not_a_profile")
        self.assertIn("unknown evaluation profile", str(raised.exception))


class RobotKeyedLookupTests(unittest.TestCase):
    def test_teacher_manifest_for_returns_the_g1_default_and_raises_for_ant(
        self,
    ) -> None:
        from scaldp.supervision.manifests import teacher_manifest_for

        self.assertEqual(teacher_manifest_for("g1"), DEFAULT_TEACHER_MANIFEST)
        with self.assertRaises(ManifestError):
            teacher_manifest_for("ant")

    def test_mixed_task_for_returns_the_g1_mixed_id_and_raises_for_ant(self) -> None:
        from scaldp.envs.mixed_recipe import mixed_task_for

        self.assertEqual(mixed_task_for("g1"), MIXED_FAMILY_TASK_ID)
        with self.assertRaises(ValueError):
            mixed_task_for("ant")

    def test_the_teacher_contract_resolves_through_the_task_robot(self) -> None:
        self.assertEqual(teacher_contract_for_task("Unitree-G1-Stairs"), (285, 29))
        self.assertEqual(teacher_contract_for_task("Ant-Flat"), (48, 8))
        with self.assertRaises(ValueError):
            teacher_contract_for_task("Not-A-Task")

    def test_the_overlay_directory_follows_the_location_rule(self) -> None:
        self.assertEqual(overlay_directory("g1"), "configs/trudi")
        self.assertEqual(overlay_directory("ant"), "configs/trudi/ant")
        # go2 has a real row since Phase D; its overlays live under
        # configs/trudi/go2/ per the same rule.
        self.assertEqual(overlay_directory("go2"), "configs/trudi/go2")
        with self.assertRaises(ValueError):
            overlay_directory("spot")


class SyntheticThirdRobotTests(unittest.TestCase):
    """A third robot, registered only in test-local copies of the two tables,
    resolves through every key. This proves the axis without touching the real
    registries (brief AM, Tests)."""

    GO2_ROBOT = RobotSpec(
        robot="go2",
        task_prefix="Unitree-Go2-",
        name_prefix="go2",
        teacher_contract=(234, 12),
        teacher_manifest=None,
        mixed_task_id=None,
        stairs_slice_task_id=None,
        foot_bodies=(),
        leg_joints=(),
    )
    # Deliberately NOT the G1 evaluation values: if the checks below passed with
    # G1's literals, the axis would be decoration.
    GO2_EVAL = {
        "supports_bridged_eval": True,
        "eval_lateral_command": (0.0, 0.0),
        "eval_actor_scan_unoise": (0.0, 0.2),
        "play_grid": (5, 5),
        "train_grid": (10, 20),
    }

    def setUp(self) -> None:
        self.robots = {**ROBOT_SPECS, "go2": self.GO2_ROBOT}
        self.tasks = {
            **TASK_SPECS,
            "Unitree-Go2-Rough": TaskSpec(
                task_id="Unitree-Go2-Rough",
                robot="go2",
                family="mixed",
                mode="",
                actor_obs_dim=234,
                critic_obs_dim=261,
                action_dim=12,
                control_frequency_hz=50,
                action_term="joint_pos",
                has_terrain_grid=True,
                has_twist_command=True,
                # Test-local row; the profile agreement test only walks the real
                # table, so this name is never resolved.
                analysis_profile="g1_velocity",
                campaign_task=False,
                action_matching=False,
                **self.GO2_EVAL,
            ),
        }

    def test_the_teacher_contract_resolves_through_the_synthetic_robot(self) -> None:
        self.assertEqual(
            teacher_contract_for_task("Unitree-Go2-Rough", self.tasks, self.robots),
            (234, 12),
        )

    def test_the_manifest_key_raises_for_the_synthetic_robot(self) -> None:
        from scaldp.supervision.manifests import teacher_manifest_for

        with self.assertRaises(ManifestError):
            teacher_manifest_for("go2", self.robots)

    def test_the_mixed_grid_key_raises_for_the_synthetic_robot(self) -> None:
        from scaldp.envs.mixed_recipe import mixed_task_for

        with self.assertRaises(ValueError):
            mixed_task_for("go2", self.robots)

    def test_the_overlay_directory_rule_applies_to_the_synthetic_robot(self) -> None:
        self.assertEqual(overlay_directory("go2", self.robots), "configs/trudi/go2")

    def test_the_run_name_prefix_is_the_registered_one(self) -> None:
        # kit_robot_prefix mirrors this field in bash (it cannot import Python);
        # tests/containers/test_kit_naming.py pins that mirror for the real rows.
        self.assertEqual(get_robot_spec("go2", self.robots).name_prefix, "go2")
        self.assertEqual(get_robot_spec("g1").name_prefix, "")

    def test_the_evaluation_checks_key_on_the_specs_values_not_literals(self) -> None:
        from scaldp.envs.recipe import _bare_unoise_fields, _set_zero_lateral_command

        spec = get_task_spec("Unitree-Go2-Rough", self.tasks)
        self.assertEqual(
            {name: getattr(spec, name) for name in self.GO2_EVAL}, self.GO2_EVAL
        )

        def fake_config(low: float, high: float, lateral: tuple[float, float]):
            noise = SimpleNamespace(n_min=low, n_max=high)
            group = SimpleNamespace(
                terms={"height_scan": SimpleNamespace(noise=noise)},
                enable_corruption=True,
            )
            return SimpleNamespace(
                observations={"actor": group},
                commands={
                    "twist": SimpleNamespace(ranges=SimpleNamespace(lin_vel_y=lateral))
                },
            )

        go2_config = fake_config(0.0, 0.2, (0.0, 0.0))
        self.assertEqual(
            _bare_unoise_fields(go2_config, spec.eval_actor_scan_unoise),
            (True, 0.0, 0.2),
        )
        # The same config fails against G1's literal, and a G1-noise config fails
        # against the go2 spec: the expected value comes from the row.
        with self.assertRaises(ValueError):
            _bare_unoise_fields(go2_config, (-0.1, 0.1))
        with self.assertRaises(ValueError):
            _bare_unoise_fields(
                fake_config(-0.1, 0.1, (0.0, 0.0)), spec.eval_actor_scan_unoise
            )

        lateral_config = fake_config(0.0, 0.2, (-0.5, 0.5))
        _set_zero_lateral_command(lateral_config, spec.eval_lateral_command)
        self.assertEqual(
            tuple(lateral_config.commands["twist"].ranges.lin_vel_y), (0.0, 0.0)
        )
        with self.assertRaises(ValueError):
            _set_zero_lateral_command(lateral_config, None)


if __name__ == "__main__":
    unittest.main()
