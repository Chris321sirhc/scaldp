"""Existing native factories, row bands and E3 pre-reset snapshots; no trainer."""

from __future__ import annotations
import copy
import math
from collections.abc import Mapping
from typing import Any
from ..interfaces import EvalCell, ObservationBatch, StepResult, StepSnapshot
from scaldp.inference.contracts import facts
from scaldp.observations.contracts import actor_observation_signature


def config_facts(cfg: Any) -> dict[str, Any]:
    """Record all manager and physics recipes, including observation/sensor facts."""
    return facts(cfg)


def build_native_config(cell: EvalCell) -> Any:
    """CPU configuration resolution only. Never instantiates a simulation or actor."""
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from scaldp.tasks import get_task_spec
    from scaldp.envs.stratified import stratified_difficulty_band, TRAIN_TERRAIN_ROWS
    from scaldp.envs.recipe import _restore_bare_actor_unoise

    c = cell.condition
    task = c.observation_profiles[cell.policy.observation_profile]["task_id"]
    spec = get_task_spec(task)
    if spec.robot != c.robot or spec.control_frequency_hz != c.control_hz:
        raise ValueError("registered robot/rate contradicts suite")
    cfg = copy.deepcopy(load_env_cfg(task, play=True))
    cfg.scene.num_envs = min(cell.episodes, c.batch_envs)
    cfg.seed = c.seeds["terrain"]
    cfg.episode_length_s = c.horizon_steps / c.control_hz
    cfg.curriculum = {}
    if spec.has_twist_command:
        cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
    if cell.policy.observation_profile == "scan":
        _restore_bare_actor_unoise(cfg, load_env_cfg(task, play=False))
    terrain = cfg.scene.terrain
    generator = getattr(terrain, "terrain_generator", None) if terrain else None
    if c.protocol == "native_stratified_v2":
        if generator is None or cell.row is None:
            raise ValueError("native strata require terrain and row")
        from src.tasks.velocity.config.g1.env_cfgs import (
            TRAIN_TERRAIN_ROWS as actual_rows,
        )

        if actual_rows != TRAIN_TERRAIN_ROWS:
            raise ValueError("native row axis drift")
        generator.curriculum = False
        generator.difficulty_range = stratified_difficulty_band(
            cell.row, generator.difficulty_range, actual_rows
        )
    elif c.protocol == "plain_episode_v1":
        if cell.row is not None:
            raise ValueError("plain episodes forbid rows")
        if generator is not None:
            generator.curriculum = False
    else:
        raise ValueError("unsupported native protocol")
    if abs(cfg.sim.mujoco.timestep * cfg.decimation - 1 / c.control_hz) > 1e-9:
        raise ValueError("resolved control rate drift")
    return cfg


def describe_config(cfg: Any, cell: EvalCell) -> tuple[dict, dict, dict]:
    from scaldp.tasks import get_task_spec

    task = cell.condition.observation_profiles[cell.policy.observation_profile][
        "task_id"
    ]
    spec = get_task_spec(task)
    complete = config_facts(cfg)["fields"]
    # All config fields live in world or observation. Viewer is recorded too.
    world = {k: v for k, v in complete.items() if k not in {"observations", "scene"}}
    scene = complete["scene"]["fields"]
    world["scene"] = {k: v for k, v in scene.items() if k != "sensors"}
    observation = {
        "profile": cell.policy.observation_profile,
        "schema_version": spec.observation_schema_version,
        "groups": {
            "actor": [spec.actor_obs_dim],
            **({"camera": list(spec.camera_shape)} if spec.camera_shape else {}),
        },
        "manager": complete["observations"],
        "sensors": scene["sensors"],
    }
    robot_cfg = cfg.scene.entities["robot"]
    term = cfg.actions[spec.action_term]
    action = _describe_joint_action(
        robot_cfg, term, spec.action_dim, spec.action_term, complete["actions"]
    )
    return world, observation, action


def _resolve_action_values(
    value: Any, joint_names: list[str], default: float, label: str
) -> list[float]:
    """Mirror BaseAction's scalar/dict rules against its resolved joint names."""
    from mjlab.utils.lab_api.string import resolve_matching_names_values

    if isinstance(value, (float, int)):
        values = [float(value)] * len(joint_names)
    elif isinstance(value, dict):
        values = [default] * len(joint_names)
        indices, _, matches = resolve_matching_names_values(value, joint_names)
        if len(set(indices)) != len(indices):
            raise ValueError(f"duplicate {label} action selector matches")
        for index, match in zip(indices, matches):
            values[index] = float(match)
    else:
        raise ValueError(
            f"unsupported {label} action value type: {type(value).__name__}"
        )
    if len(values) != len(joint_names) or any(not math.isfinite(x) for x in values):
        raise ValueError(f"invalid resolved {label} action values")
    return values


def _describe_joint_action(
    robot_cfg: Any, term: Any, action_dim: int, term_name: str, execution: dict
) -> dict:
    """Resolve action coordinates with the pinned mjlab JOINT action resolver."""
    transmission = getattr(term.transmission_type, "value", term.transmission_type)
    if transmission != "joint" or type(term).__name__ not in {
        "JointPositionActionCfg",
        "JointEffortActionCfg",
    }:
        raise ValueError(
            f"unsupported action transmission/config: {transmission}/{type(term).__name__}"
        )

    selectors = term.actuator_names
    if isinstance(selectors, str):
        selector_keys = [selectors]
    elif isinstance(selectors, (list, tuple)) and all(
        isinstance(key, str) for key in selectors
    ):
        selector_keys = list(selectors)
    else:
        raise ValueError("unsupported joint action selector type")
    if not selector_keys or len(set(selector_keys)) != len(selector_keys):
        raise ValueError("empty or duplicate joint action selectors")

    # Entity parses the MjSpec only. This is the same resolver called by
    # BaseAction._find_targets for a JOINT transmission; it preserves natural
    # entity joint order in the pinned mjlab source for either preserve_order.
    from mjlab.entity import Entity

    entity = Entity(robot_cfg)
    joint_ids, joint_names = entity.find_joints_by_actuator_names(selectors)
    if (
        len(joint_ids) != action_dim
        or len(joint_names) != action_dim
        or len(set(joint_ids)) != action_dim
        or len(set(joint_names)) != action_dim
    ):
        raise ValueError(
            "CPU joint action resolver cannot establish unique registered coordinates"
        )

    robot_spec = entity.spec
    actuator_order = []
    for joint_name in joint_names:
        matches = [
            actuator
            for actuator in robot_spec.actuators
            if getattr(actuator, "target", None) == joint_name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"joint action coordinate has {len(matches)} matching actuators: {joint_name}"
            )
        actuator = matches[0]
        identity = getattr(actuator, "name", "") or getattr(actuator, "target", "")
        if not identity:
            raise ValueError(
                f"joint action actuator has no stable identity: {joint_name}"
            )
        actuator_order.append(identity)
    if len(set(actuator_order)) != action_dim:
        raise ValueError("joint action actuator identities are not unique")

    scale = _resolve_action_values(term.scale, joint_names, 1.0, "scale")
    # BaseAction resolves offset even when JointPositionAction later replaces
    # it with default joint positions, so validate both paths in the same order.
    resolved_offset = _resolve_action_values(
        getattr(term, "offset", 0.0), joint_names, 0.0, "offset"
    )
    if getattr(term, "use_default_offset", False):
        keyframes = [key for key in robot_spec.keys if key.name == "init_state"]
        if len(keyframes) != 1:
            raise ValueError("CPU action order cannot identify one init_state keyframe")
        all_joint_names = list(entity.joint_names)
        if len(set(all_joint_names)) != len(all_joint_names) or len(
            keyframes[0].qpos
        ) < len(all_joint_names):
            raise ValueError("CPU action order cannot map default joint positions")
        default_by_name = dict(
            zip(all_joint_names, list(keyframes[0].qpos)[-len(all_joint_names) :])
        )
        if any(name not in default_by_name for name in joint_names):
            raise ValueError("CPU action order cannot resolve a default joint position")
        resolved_offset = [float(default_by_name[name]) for name in joint_names]
        if any(not math.isfinite(x) for x in resolved_offset):
            raise ValueError("nonfinite default joint action offset")

    return {
        "dimension": action_dim,
        "representation": "manager_input",
        "term": term_name,
        "transmission_type": transmission,
        "joint_order": list(joint_names),
        "actuator_order": actuator_order,
        "resolved_scale": scale,
        "resolved_offset": resolved_offset,
        "preserve_order": bool(term.preserve_order),
        "execution": execution,
        "controller": facts(robot_cfg.articulation),
        "initial_state": facts(robot_cfg.init_state),
    }


class NativeRuntime:
    """One batch, one scored episode per env; snapshots reuse the existing E3 hook."""

    def __init__(
        self,
        cfg: Any,
        task_id: str,
        expected_config: dict,
        *,
        env_type: Any,
        device: str,
        privileged: bool = False,
    ):
        # Check every recipe field on the exact object passed to construction.
        # mjlab fills terrain fields in place; env.cfg is no longer a recipe
        # snapshot after construction. No configured fields are excluded here.
        if config_facts(cfg) != expected_config:
            raise ValueError("actual environment config drift")
        self.privileged = privileged
        self.task_id = task_id
        from scaldp.tasks import get_task_spec

        self.task_spec = get_task_spec(task_id)
        from scaldp.envs.scan_teacher import ScanTeacherObservation

        self._scan_teacher = (
            ScanTeacherObservation(cfg) if "teacher_scan" in cfg.observations else None
        )
        env = env_type(cfg, device=device)
        try:
            if env.cfg is not cfg:
                raise ValueError("actual environment config object drift")
            self.num_envs = int(env.num_envs)
            if abs(float(env.step_dt) - self.task_spec.step_dt) > 1e-9:
                raise ValueError("actual environment rate drift")
        except BaseException:
            env.close()
            raise
        self.env = env

    def _observations(self, raw: Any, info: dict) -> ObservationBatch:
        from scaldp.observations.extract import (
            extract_depth_observation_groups,
            extract_observation_groups,
        )

        if self._scan_teacher is not None:
            import torch

            self._scan_teacher.refresh(
                raw, info, batch_size=self.num_envs, device=torch.device(self.env.device)
            )
        if self.privileged:
            from collections.abc import Mapping

            groups = dict(raw) if isinstance(raw, Mapping) else {}
            groups.update(
                {
                    k: v
                    for k, v in info.get("observations", {}).items()
                    if k not in groups
                }
            )
            actor = groups.get("critic")
            import torch

            if (
                not torch.is_tensor(actor)
                or tuple(actor.shape) != (self.num_envs, 1222)
                or not torch.isfinite(actor).all()
            ):
                raise ValueError("privileged PPO requires finite critic input (B,1222)")
            return ObservationBatch(
                {"critic": actor.float()}, tuple(range(self.num_envs))
            )
        if self.task_spec.camera_shape:
            actor, camera, _, _ = extract_depth_observation_groups(
                raw, info, task_id=self.task_id
            )
            groups = {"actor": actor, "camera": camera}
        else:
            actor, _ = extract_observation_groups(raw, info)
            groups = {"actor": actor}
        if tuple(actor.shape) != (self.num_envs, self.task_spec.actor_obs_dim):
            raise ValueError("actual actor input drift")
        return ObservationBatch(groups, tuple(range(self.num_envs)))

    def reset(self, seed: int) -> ObservationBatch:
        raw, info = self.env.reset(seed=seed)
        return self._observations(raw, info)

    def snapshot(self) -> StepSnapshot:
        if not self.task_spec.has_twist_command:
            return StepSnapshot({})
        from scaldp.envs.instrumentation import (
            _raw_body_twist,
            _raw_posture,
            _raw_travel,
        )

        command = self.env.command_manager.get_term("twist").command.clone()
        linear, _ = _raw_body_twist(self.env)
        return StepSnapshot(
            {**_raw_posture(self.env), **_raw_travel(self.env, command, linear)}
        )

    def step(self, actions: Any) -> StepResult:
        import torch
        from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_KEY

        if (
            not isinstance(actions, torch.Tensor)
            or tuple(actions.shape) != (self.num_envs, self.task_spec.action_dim)
            or not torch.isfinite(actions).all()
        ):
            raise ValueError("actor produced invalid action batch")
        raw, reward, terminated, truncated, info = self.env.step(
            actions.to(self.env.device)
        )
        if self.task_spec.has_twist_command:
            values = info.get(E3_TWIST_SNAPSHOT_KEY)
            if not isinstance(values, dict):
                raise RuntimeError("missing pre-reset E3 snapshot")
            snap = StepSnapshot({k: v.detach().clone() for k, v in values.items()})
        else:
            # Gridless Ant exposes no physical E3 metrics. Never read reset state
            # and call it terminal physics. Return/end flags remain usable.
            snap = StepSnapshot({})
        t, u = tuple(terminated.bool().tolist()), tuple(truncated.bool().tolist())
        return StepResult(
            self._observations(raw, info),
            tuple(reward.tolist()),
            t,
            u,
            tuple(i for i in range(self.num_envs) if t[i] or u[i]),
            snap,
        )

    def actor_inputs(self, required_capabilities: tuple[str, ...]) -> Mapping[str, Any]:
        return {}  # native actors consume observation groups, no privileged route inputs

    def diagnostic_teacher_observation(self):
        if self._scan_teacher is None:
            raise RuntimeError("scan_actor teacher requires an admitted teacher_scan group")
        return self._scan_teacher.observation()

    def close(self) -> None:
        self.env.close()



def policy_observation_signature(observation, loader):
    """Privileged PPO consumes the registered clean critic, without camera input."""
    if loader != "go2_depth_privileged_ppo":
        return observation
    if observation["profile"] != "depth" or "critic" not in observation["manager"]:
        raise ValueError("privileged PPO requires the Go2 depth critic group")
    result = copy.deepcopy(observation)
    result["groups"] = {"critic": [1222]}
    return result
