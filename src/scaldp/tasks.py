"""One task registry: what each mjlab task id is, in one frozen table.

H-E27 Phase B. Before this file, four parallel contract tables (``trudi/config.py``,
``trudi/action_matching.py``, ``analysis/registry.py``'s profiles and
``analysis/manifest_helper.py``'s dim map) each re-derived the same facts per call
site, and the env builders defaulted to the G1 contract (the robot-coupling survey's
blocker 3). :data:`TASK_SPECS` is the single source; the old names become views over
it in their own modules, so no caller outside them changes.

H-E27 Phase C adds the robot axis on top: :data:`ROBOT_SPECS` holds what a robot IS
beyond its per-task rows (teacher gate pair, default manifest, run-name prefix), and
the five evaluation fields on :data:`TaskSpec` replace the G1 literals the bridged
evaluation checks compared against (survey blocker 2, made per-task).

This module is a leaf: stdlib only, no trudi imports. ``trudi/config.py`` owns the
views and re-exports the row tables below to keep every import path working.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace


# Shared family vocabulary and label order. Geometry re-exports these objects.
CANONICAL_FAMILIES = ("stairs", "slopes", "rough", "waves")
FAMILY_ALIASES = {"random_rough": "rough", "roughonly": "rough"}


def canonical_family(name: str) -> str:
    return FAMILY_ALIASES.get(name, name)


def ordered_families(names) -> tuple[str, ...]:
    """Return the locked geometry label order, appending unknown names as given."""
    canonical = [canonical_family(str(name)) for name in names]
    seen: set[str] = set()
    unique = [name for name in canonical if not (name in seen or seen.add(name))]
    known = [name for name in CANONICAL_FAMILIES if name in seen]
    extra = [name for name in unique if name not in CANONICAL_FAMILIES]
    return tuple(known + extra)


# Preserve historical function lookup paths in serialized references.
canonical_family.__module__ = "scaldp.envs.terrain"
ordered_families.__module__ = "scaldp.envs.terrain"


# Compact row tables. A new observation mode adds one suffix here and the expansion
# below derives four more specs; a new robot adds rows in :data:`TASK_SPECS`.
#
# Every observation mode maps to the same terrain family and shares its config: the
# noise model is a property of the environment, not a training hyperparameter.
TERRAIN_FAMILIES = {
    "Unitree-G1-Stairs": "stairs",
    "Unitree-G1-Slopes": "slopes",
    "Unitree-G1-RandomRough": "rough",
    "Unitree-G1-Waves": "waves",
}
# One suffix per mode. The bare id is the `Unoise` headline contract; `-Clean` is the
# noise-free reference; `-Noisy`/`-Noisy2` are the v1/v2 comparison modes. Derived
# rather than listed, so a new mode does not need a second edit here.
MODE_SUFFIXES = ("", "-Clean", "-Noisy", "-Noisy2")
# `RoughOnly` was renamed to `RandomRough` (approval item 2.1). Manifests and run
# records written before the rename still carry the old id and must keep resolving --
# forward-looking config uses the new name, history keeps the old one.
LEGACY_FAMILIES = {"Unitree-G1-RoughOnly": "rough"}
# Go2 recipe A on the three non-stairs families (H-E42). Two modes each: the bare
# `Unoise` id and `-Clean`; Go2 has no `-Noisy`/`-Noisy2` (H-E27 decision 3).
GO2_G1CMD_FAMILIES = {
    "Unitree-Go2-Slopes-G1Cmd": "slopes",
    "Unitree-Go2-RandomRough-G1Cmd": "rough",
    "Unitree-Go2-Waves-G1Cmd": "waves",
}
# Action-term variants of a family: same terrain, same contract, a different
# env action map. No observation-mode suffixes. Arm C (docs/plans/env-side-action-box.md)
# carries the teacherbox in the env, so its box lives in the task id, not the
# checkpoint. H-E32 is G1 arm C's pattern on Go2 recipe A.
ACTION_VARIANT_TASKS = {
    "Unitree-G1-Stairs-TeacherBox": "stairs",
    "Unitree-Go2-Stairs-G1Cmd-TeacherBox": "stairs",
}


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    robot: str  # "g1" | "ant" | "go2"
    family: str  # "stairs" | "slopes" | "rough" | "waves" | "mixed" | "flat"
    mode: (
        str  # "" | "-Clean" | "-Noisy" | "-Noisy2"; "" for tasks without the mode axis
    )
    actor_obs_dim: int
    critic_obs_dim: int
    action_dim: int
    control_frequency_hz: int
    action_term: str  # "joint_pos" | "joint_effort"
    has_terrain_grid: bool
    has_twist_command: bool
    analysis_profile: str  # a key of analysis.registry.ENVIRONMENT_PROFILES
    campaign_task: bool  # True = a per-family TruDi campaign task (today's TASKS)
    action_matching: bool  # True = a row of today's ACTION_MATCHING_TASK_CONTRACTS
    # Evaluation contract (H-E27 Phase C): what a bridged evaluation condition
    # asserts about the resolved environment. G1 terrain-grid tasks carry the
    # values the checks always compared against; a task without a bridged
    # evaluation contract (Ant-Flat) carries False/None and the lock refuses it.
    # No defaults on purpose: every row states its own contract.
    supports_bridged_eval: bool
    eval_lateral_command: tuple[float, float] | None
    eval_actor_scan_unoise: tuple[float, float] | None
    play_grid: tuple[int, int] | None
    train_grid: tuple[int, int] | None
    legacy: bool = False  # RoughOnly ids: resolve, never used by new configs
    camera_shape: tuple[int, int, int] | None = None
    teacher_obs_dim: int | None = None
    # CW-46-03: schema 1 is the historical packed-scan-actor contract; schema 2
    # is the depth contract (noisy delayed camera + clean forward scan, no
    # privileged scan teacher). Fresh depth training requires the spec's value.
    observation_schema_version: int = 1
    teacher_kind: str | None = None  # "actor_camera" on schema-2 depth tasks

    @property
    def contract(self) -> tuple[int, int, int]:
        return (self.actor_obs_dim, self.critic_obs_dim, self.action_dim)

    @property
    def actor_transport_dim(self) -> int:
        return self.actor_obs_dim + (
            self.camera_shape[0] * self.camera_shape[1] * self.camera_shape[2]
            if self.camera_shape is not None
            else 0
        )

    @property
    def step_dt(
        self,
    ) -> float:  # 1.0 / control_frequency_hz; must equal today's literals exactly
        return 1.0 / self.control_frequency_hz


def _g1(
    task_id: str,
    family: str,
    mode: str,
    *,
    campaign_task: bool = True,
    action_matching: bool = False,
    legacy: bool = False,
) -> TaskSpec:
    """One G1 spec: every G1 task shares the locked 285/300/29 contract at 50 Hz.

    The five evaluation fields are today's asserted literals: lateral command
    ``(0, 0)``, bare actor scan ``Unoise(-0.1, 0.1)``, play grid ``5x5``, training
    grid ``10x20`` (H-E27 Phase C).
    """
    return TaskSpec(
        task_id=task_id,
        robot="g1",
        family=family,
        mode=mode,
        actor_obs_dim=285,
        critic_obs_dim=300,
        action_dim=29,
        control_frequency_hz=50,
        action_term="joint_pos",
        has_terrain_grid=True,
        has_twist_command=True,
        analysis_profile="g1_velocity",
        campaign_task=campaign_task,
        action_matching=action_matching,
        supports_bridged_eval=True,
        eval_lateral_command=(0.0, 0.0),
        eval_actor_scan_unoise=(-0.1, 0.1),
        play_grid=(5, 5),
        train_grid=(10, 20),
        legacy=legacy,
    )


def _build_task_specs() -> dict[str, TaskSpec]:
    specs: dict[str, TaskSpec] = {}
    for base, family in TERRAIN_FAMILIES.items():
        for suffix in MODE_SUFFIXES:
            specs[f"{base}{suffix}"] = _g1(f"{base}{suffix}", family, suffix)
    for base, family in LEGACY_FAMILIES.items():
        for suffix in MODE_SUFFIXES:
            specs[f"{base}{suffix}"] = _g1(
                f"{base}{suffix}", family, suffix, campaign_task=False, legacy=True
            )
    # The unfiltered mixed grid (MIXED_FAMILY_TASK_ID): the parent of the four
    # specialist families and the action-matching G1 task. Deliberately not a
    # per-family campaign task -- TASKS is the specialist axis.
    specs["Unitree-G1-Rough"] = _g1(
        "Unitree-G1-Rough", "mixed", "", campaign_task=False, action_matching=True
    )
    # Ant-Flat: the classic MuJoCo Ant forward run (unitree_rl_mjlab `src/tasks/classic`):
    # a flat plane with no terrain generator, no observation-noise suffixes, and its own
    # contract (48/48/8 at 60 Hz -- 120 Hz sim x decimation 2). The critic vector EQUALS
    # the actor vector (same 11 observation terms), and the action term is
    # `JointEffortActionCfg` under the name `joint_effort`
    # (unitree_rl_mjlab/src/tasks/classic/ant_env_cfg.py:103-109).
    specs["Ant-Flat"] = TaskSpec(
        task_id="Ant-Flat",
        robot="ant",
        family="flat",
        mode="",
        actor_obs_dim=48,
        critic_obs_dim=48,
        action_dim=8,
        control_frequency_hz=60,
        action_term="joint_effort",
        has_terrain_grid=False,
        has_twist_command=False,
        analysis_profile="ant_flat",
        campaign_task=True,
        action_matching=True,
        supports_bridged_eval=False,
        eval_lateral_command=None,
        eval_actor_scan_unoise=None,
        play_grid=None,
        train_grid=None,
    )

    # Go2 Stairs (H-E27 Phase D): two recipes x two observation modes on the
    # submodule's four `Unitree-Go2-Stairs*` ids. The contract is the MEASURED
    # one (build+reset in the image: 234/261/12 at 50 Hz), not the survey's
    # derivation it happens to equal. Recipe C (the upstream Go2 recipe) has
    # no bridged evaluation contract: its omnidirectional commands break the
    # lateral-0 contract, so it evaluates through the play env only until an
    # eval protocol for it exists (parked). Recipe A (`-G1Cmd`) pins lateral
    # to 0 exactly like the G1 family envs, so the bridged checks hold and it
    # carries True with the G1 evaluation values. `-Clean` rows carry
    # `eval_actor_scan_unoise None` (no scan noise is the mode's contract);
    # a bridged condition on a `-Clean` id is refused by the scan check the
    # same way it is refused on the G1 `-Clean` ids.
    def _go2(
        task_id: str,
        family: str,
        mode: str,
        *,
        supports_bridged_eval: bool,
        eval_lateral_command: tuple[float, float] | None,
        eval_actor_scan_unoise: tuple[float, float] | None,
        action_matching: bool = False,
    ) -> TaskSpec:
        return TaskSpec(
            task_id=task_id,
            robot="go2",
            family=family,
            mode=mode,
            actor_obs_dim=234,
            critic_obs_dim=261,
            action_dim=12,
            control_frequency_hz=50,
            action_term="joint_pos",
            has_terrain_grid=True,
            has_twist_command=True,
            analysis_profile="go2_velocity",
            campaign_task=True,
            action_matching=action_matching,
            supports_bridged_eval=supports_bridged_eval,
            eval_lateral_command=eval_lateral_command,
            eval_actor_scan_unoise=eval_actor_scan_unoise,
            play_grid=(5, 5),
            train_grid=(10, 20),
        )

    specs["Unitree-Go2-Stairs"] = _go2(
        "Unitree-Go2-Stairs",
        "stairs",
        "",
        supports_bridged_eval=False,
        eval_lateral_command=None,
        eval_actor_scan_unoise=(-0.1, 0.1),
    )
    specs["Unitree-Go2-Stairs-Clean"] = _go2(
        "Unitree-Go2-Stairs-Clean",
        "stairs",
        "-Clean",
        supports_bridged_eval=False,
        eval_lateral_command=None,
        eval_actor_scan_unoise=None,
    )
    # S-T-GO2-STUDENT-AM: recipe A's bare id is the Go2 action-matching task
    # (the student trains on this task's own stairs grid, the grid its teacher
    # trained on; see trudi/oracle_env.build_mixed_family_env).
    specs["Unitree-Go2-Stairs-G1Cmd"] = _go2(
        "Unitree-Go2-Stairs-G1Cmd",
        "stairs",
        "",
        supports_bridged_eval=True,
        eval_lateral_command=(0.0, 0.0),
        eval_actor_scan_unoise=(-0.1, 0.1),
        action_matching=True,
    )
    specs["Unitree-Go2-Stairs-G1Cmd-Clean"] = _go2(
        "Unitree-Go2-Stairs-G1Cmd-Clean",
        "stairs",
        "-Clean",
        supports_bridged_eval=True,
        eval_lateral_command=(0.0, 0.0),
        eval_actor_scan_unoise=None,
    )
    # Recipe A on the other three families (H-E42): the Go2 expert campaign's
    # tasks, named after the G1 family ids. Same robot, scan and action map as
    # the stairs rows, so the same contract (MEASURED by build and reset in the
    # image, 2026-09-28) and the same bridged evaluation contract as the stairs
    # recipe A rows. Not action-matching tasks: that stays the stairs row.
    for base, family in GO2_G1CMD_FAMILIES.items():
        for mode, unoise in (("", (-0.1, 0.1)), ("-Clean", None)):
            specs[f"{base}{mode}"] = _go2(
                f"{base}{mode}",
                family,
                mode,
                supports_bridged_eval=True,
                eval_lateral_command=(0.0, 0.0),
                eval_actor_scan_unoise=unoise,
            )
    # Forward-scan family campaign tasks. Rough here is the random-rough
    # specialist, not the mixed grid. Existing task rows keep their contracts.
    for family_name, family in (
        ("Stairs", "stairs"), ("Slopes", "slopes"),
        ("Rough", "rough"), ("Waves", "waves"),
    ):
        task_id = f"Unitree-Go2-{family_name}-G1Cmd-FwdScan"
        specs[task_id] = replace(
            _go2(
                task_id, family, "",
                supports_bridged_eval=True,
                eval_lateral_command=(0.0, 0.0),
                eval_actor_scan_unoise=(-0.1, 0.1),
            ),
            actor_obs_dim=388,
            critic_obs_dim=415,
            analysis_profile="go2_fwdscan_velocity",
            campaign_task=True,
        )
    # The unfiltered Go2 rough grid (RobotSpec["go2"].mixed_task_id), so the
    # mixed-family adapter gates it through the registry (S-T-GO2-STUDENT-AM).
    # Every value MEASURED in the image on 2026-09-25 (build, reset, 3 steps on
    # CPU): 234/261/12, step_dt 0.02, action term `joint_pos`, training grid
    # 10x20, play grid 5x5, bare actor scan Unoise(-0.1, 0.1). It is the
    # upstream recipe (recipe C commands: lin_vel_x (-1, 2), lin_vel_y (-1, 1),
    # `command_vel` curriculum), so it breaks the lateral-0 contract and
    # carries no bridged evaluation. Not a campaign task and not an
    # action-matching task: the Go2 student trains on recipe A's own grid.
    specs["Unitree-Go2-Rough"] = TaskSpec(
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
        analysis_profile="go2_velocity",
        campaign_task=False,
        action_matching=False,
        supports_bridged_eval=False,
        eval_lateral_command=None,
        eval_actor_scan_unoise=(-0.1, 0.1),
        play_grid=(5, 5),
        train_grid=(10, 20),
    )
    # Recipe A on the whole Go2 rough grid (H-E47): the routed Candidate A grid
    # across the four recipe A experts, registered beside the H-E42 family ids.
    # Unitree-Go2-Rough plus recipe A's commands (lin_vel_x (0, 1), lateral 0,
    # no `command_vel` curriculum, start level 2), so the lateral-0 contract
    # holds. Like Unitree-G1-Rough it is family "mixed", not a campaign task,
    # and trains only a routed Base run (trudi.config.ROUTED_MIXED_TASKS); a
    # routed run refuses named conditions, so no bridged evaluation either.
    specs["Unitree-Go2-Rough-G1Cmd"] = TaskSpec(
        task_id="Unitree-Go2-Rough-G1Cmd",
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
        analysis_profile="go2_velocity",
        campaign_task=False,
        action_matching=False,
        supports_bridged_eval=False,
        eval_lateral_command=(0.0, 0.0),
        eval_actor_scan_unoise=(-0.1, 0.1),
        play_grid=(5, 5),
        train_grid=(10, 20),
    )
    specs["Unitree-Go2-Rough-G1Cmd-Depth"] = TaskSpec(
        task_id="Unitree-Go2-Rough-G1Cmd-Depth",
        robot="go2",
        family="mixed",
        mode="",
        actor_obs_dim=47,
        critic_obs_dim=1222,
        action_dim=12,
        control_frequency_hz=50,
        action_term="joint_pos",
        has_terrain_grid=True,
        has_twist_command=True,
        analysis_profile="go2_depth_velocity_v2",
        campaign_task=False,
        action_matching=True,
        supports_bridged_eval=False,
        eval_lateral_command=(0.0, 0.0),
        eval_actor_scan_unoise=None,
        play_grid=(5, 5),
        train_grid=(10, 20),
        camera_shape=(1, 58, 87),
        teacher_obs_dim=5093,
        observation_schema_version=2,
        teacher_kind="actor_camera",
    )
    # Teacher-free mixed geometry admission is owned by explicit run recipes;
    # the depth sensor and schema-2 observation contract remain native here.
    specs["Unitree-Go2-Stairs-G1Cmd-Depth"] = TaskSpec(
        task_id="Unitree-Go2-Stairs-G1Cmd-Depth",
        robot="go2",
        family="stairs",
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
        action_matching=True,
        supports_bridged_eval=True,
        eval_lateral_command=(0.0, 0.0),
        eval_actor_scan_unoise=None,
        play_grid=(5, 5),
        train_grid=(10, 20),
        camera_shape=(1, 58, 87),
        teacher_obs_dim=5093,
        observation_schema_version=2,
        teacher_kind="actor_camera",
    )
    # PF4b (privfb): the privileged teacher PPO route (ruling PF4 item 4). Same
    # depth env and the same measured contract as the row above -- its actor is a
    # plain MLP over the critic group (unitree_rl_mjlab .../go2/depth_rl_cfg.py
    # `unitree_go2_depth_privileged_ppo_runner_cfg`), so the row mirrors the
    # depth task and the managed preflight (eval/preflight.py `prepare_ppo`)
    # describes the same training env interface and the same suite reconstruction.
    # Training only: it produces a KD teacher
    # (trudi/supervision/privileged_teacher.py), so it is not a campaign task and
    # never runs a bridged evaluation.
    specs["Unitree-Go2-Stairs-G1Cmd-Depth-Privileged"] = TaskSpec(
        task_id="Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
        robot="go2",
        family="stairs",
        mode="",
        actor_obs_dim=47,
        critic_obs_dim=1222,
        action_dim=12,
        control_frequency_hz=50,
        action_term="joint_pos",
        has_terrain_grid=True,
        has_twist_command=True,
        analysis_profile="go2_depth_velocity_v2",
        campaign_task=False,
        action_matching=False,
        supports_bridged_eval=False,
        eval_lateral_command=(0.0, 0.0),
        eval_actor_scan_unoise=None,
        play_grid=(5, 5),
        train_grid=(10, 20),
        camera_shape=(1, 58, 87),
        teacher_obs_dim=5093,
        observation_schema_version=2,
        teacher_kind="actor_camera",
    )
    # Action-term variants expand last, through one dispatch: the Go2 ones need
    # `_go2`, so one loop after both robot blocks is smaller than two
    # loops in two places (H-E32).
    for base, family in ACTION_VARIANT_TASKS.items():
        if base.startswith("Unitree-Go2-"):
            # The env-side teacherbox on recipe A. Contract MEASURED by build,
            # reset and 5 steps on 2 envs in the image (234/261/12 at 50 Hz);
            # the evaluation contract and `action_matching` are the bare recipe
            # A row's values, since the box is an action map and nothing else.
            specs[base] = _go2(
                base,
                family,
                "",
                supports_bridged_eval=True,
                eval_lateral_command=(0.0, 0.0),
                eval_actor_scan_unoise=(-0.1, 0.1),
                action_matching=True,
            )
        else:
            specs[base] = _g1(base, family, "")
    return specs


TASK_SPECS: dict[str, TaskSpec] = _build_task_specs()


def get_task_spec(
    task_id: str, task_specs: Mapping[str, TaskSpec] | None = None
) -> TaskSpec:
    """The one task record. An unknown id raises; it never falls back to G1.

    ``task_specs`` defaults to :data:`TASK_SPECS`; a test-local copy of the table
    can be passed instead so the lookup rule is exercised without registering
    anything (H-E27 Phase C).
    """
    table = TASK_SPECS if task_specs is None else task_specs
    try:
        return table[task_id]
    except KeyError:
        raise ValueError(f"unknown task {task_id!r}") from None


# ---------------------------------------------------------------------------
# The robot axis (H-E27 Phase C)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobotSpec:
    """What a robot IS beyond its per-task rows: the keys that gain the robot."""

    robot: str  # "g1" | "ant"; the key of ROBOT_SPECS
    task_prefix: str | None  # "Unitree-G1-"; None for Ant-Flat (no prefix)
    name_prefix: str  # run-name prefix (run-naming-convention.md section 4.1):
    # "" for g1, "ant" for ant -- present for every robot
    # except G1, the same mark-only-the-exception rule as
    # `brokenenv` (section 4.3)
    teacher_contract: (
        tuple[int, int] | None
    )  # (obs, action) the PPO teacher gate checks:
    # g1 (285, 29), ant (48, 8); None = no teacher gate known
    teacher_manifest: str | None  # g1: DEFAULT_TEACHER_MANIFEST (trudi/manifests.py,
    # equal by test); go2: GO2_TEACHER_MANIFEST (same pin);
    # ant: None (its teacher is passed explicitly)
    mixed_task_id: str | None  # g1: "Unitree-G1-Rough"; ant: None
    stairs_slice_task_id: str | None  # the registered stairs task the action-matching
    # student's fixed stairs slice reads (W-0g D3):
    # g1 "Unitree-G1-Stairs", go2 recipe A's bare id
    # (its teacher's task); ant None (no terrain grid)
    foot_bodies: tuple[str, ...]  # g1: analysis/gait_probe.py FOOT_BODIES; ant: ()
    leg_joints: tuple[str, ...]  # g1: analysis/gait_probe.py LEG_JOINTS; ant: ()


ROBOT_SPECS: dict[str, RobotSpec] = {
    "g1": RobotSpec(
        robot="g1",
        task_prefix="Unitree-G1-",
        name_prefix="",
        teacher_contract=(285, 29),
        teacher_manifest="configs/karam_specialists/artifacts.json",
        mixed_task_id="Unitree-G1-Rough",
        stairs_slice_task_id="Unitree-G1-Stairs",
        foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
        leg_joints=(
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        ),
    ),
    "ant": RobotSpec(
        robot="ant",
        task_prefix=None,
        name_prefix="ant",
        teacher_contract=(48, 8),
        teacher_manifest=None,
        mixed_task_id=None,
        stairs_slice_task_id=None,
        foot_bodies=(),
        leg_joints=(),
    ),
    # Go2 (H-E27 Phase D). teacher_contract is the MEASURED actor/action pair;
    # teacher_manifest (H-E29) is the Go2 expert manifest mirroring
    # trudi/manifests.GO2_TEACHER_MANIFEST (same pin): the H-E24 recipe A
    # PPO expert (cell 4 / seed 1), ratified by Chris on 2026-09-25.
    # mixed_task_id names the unfiltered Go2 rough grid; its TaskSpec row came
    # with S-T-GO2-STUDENT-AM (measured). foot_bodies
    # are the four calf bodies that carry the `<LEG>_foot_collision` geom and
    # the `<LEG>` contact site, MJCF order; leg_joints are the twelve joints,
    # MJCF order (unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml).
    "go2": RobotSpec(
        robot="go2",
        task_prefix="Unitree-Go2-",
        name_prefix="go2",
        teacher_contract=(234, 12),
        teacher_manifest="configs/go2_teachers/artifacts.json",
        mixed_task_id="Unitree-Go2-Rough",
        stairs_slice_task_id="Unitree-Go2-Stairs-G1Cmd",
        foot_bodies=("FL_calf", "FR_calf", "RL_calf", "RR_calf"),
        leg_joints=(
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
        ),
    ),
}


def get_robot_spec(
    robot: str, robot_specs: Mapping[str, RobotSpec] | None = None
) -> RobotSpec:
    """The one robot record. An unknown robot raises; it never falls back to G1.

    ``robot_specs`` defaults to :data:`ROBOT_SPECS`; a test-local copy of the table
    can be passed instead, as for :func:`get_task_spec`.
    """
    table = ROBOT_SPECS if robot_specs is None else robot_specs
    try:
        return table[robot]
    except KeyError:
        raise ValueError(f"unknown robot {robot!r}") from None


# Overlay location rule (H-E27 Phase C): G1 overlays stay at
# `configs/trudi/<family>.yaml`; overlays for any other robot go to
# `configs/trudi/<robot>/<family>.yaml`. No file moves.
def overlay_directory(
    robot: str, robot_specs: Mapping[str, RobotSpec] | None = None
) -> str:
    """Where this robot's TruDi config overlays live, per the rule above.

    ``robot_specs`` defaults to :data:`ROBOT_SPECS`; a test-local copy of the
    table can be passed instead, as for :func:`get_robot_spec`.
    """
    get_robot_spec(
        robot, robot_specs
    )  # unknown robots raise here, like every other key
    return "configs/trudi" if robot == "g1" else f"configs/trudi/{robot}"


def teacher_contract_for_task(
    task_id: str,
    task_specs: Mapping[str, TaskSpec] | None = None,
    robot_specs: Mapping[str, RobotSpec] | None = None,
) -> tuple[int, int]:
    """The PPO teacher gate pair for one task id (H-E27 Phase C).

    Forward-scan expert tasks use their registered actor width. Historical tasks
    retain the robot default teacher contract.

    The historical resolution the teacher gate keys on:
    ``get_robot_spec(get_task_spec(task_id).robot).teacher_contract``. A robot
    that declares no pair raises; it never falls back to G1. The two table
    arguments default to :data:`TASK_SPECS` / :data:`ROBOT_SPECS`; test-local
    copies can be passed instead, as for :func:`get_task_spec`.
    """
    task = get_task_spec(task_id, task_specs)
    if task.robot == "go2" and task.analysis_profile == "go2_fwdscan_velocity":
        return task.actor_obs_dim, task.action_dim
    contract = get_robot_spec(task.robot, robot_specs).teacher_contract
    if contract is None:
        raise ValueError(
            f"robot {task.robot!r} declares no teacher contract for {task_id!r}"
        )
    return contract
