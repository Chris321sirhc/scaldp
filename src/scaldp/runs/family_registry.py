"""Read-only policy-family navigation over the existing runtime registries.

Family names here are navigation keys, never checkpoint or run-identity keys.
References remain lazy: resolving/describing a row requires only the stdlib.
The existing launchers still own config merging, validation and construction.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib
import json
from pathlib import Path

from scaldp.tasks import TASK_SPECS, TaskSpec, get_task_spec


def get_base_profile(name: str):
    """Resolve the enriched trainer profile only on explicit descriptor access."""
    from scaldp.trainers.base.registry import get_base_profile as resolve_profile

    return resolve_profile(name)


@dataclass(frozen=True)
class SymbolRef:
    module: str
    name: str

    def resolve(self):
        """Import an existing definition only when explicitly requested."""
        return getattr(importlib.import_module(self.module), self.name)

    @property
    def qualified_name(self) -> str:
        return f"{self.module}.{self.name}"


@dataclass(frozen=True)
class FamilySpec:
    name: str
    tasks: tuple[str, ...]
    supervision: tuple[str, ...]
    policy: SymbolRef
    trainer: SymbolRef
    launch_script: str
    loader: str | None
    base_profile: str | None = None
    status: str = "current"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObservationSpec:
    schema: int
    actor_groups: tuple[str, ...]
    critic_groups: tuple[str, ...]
    teacher_groups: tuple[str, ...]
    teacher_dim: int | None
    teacher_kind: str | None
    source: SymbolRef
    history_owner: str = "mjlab.managers.observation_manager.ObservationGroupCfg"


@dataclass(frozen=True)
class FamilyDescriptor:
    family: FamilySpec
    task: TaskSpec
    supervision: str
    observations: ObservationSpec
    env_builder: SymbolRef
    env_recipe: SymbolRef
    reward_recipe: SymbolRef
    action_recipe: SymbolRef
    policy_bounds: SymbolRef | None
    teacher_factory: SymbolRef | None
    launch_config: str | None
    ppo_config: SymbolRef | None

    def as_dict(self) -> dict:
        """Fresh JSON-compatible data; no imported factories or allocated envs."""
        value = asdict(self)
        value["task"]["actor_transport_dim"] = self.task.actor_transport_dim
        value["task"]["step_dt"] = self.task.step_dt
        value["checkpoint_loader"] = (
            {
                "entrypoint": "scaldp.training_eval.policy_adapters.load_policy",
                "key": self.family.loader,
            }
            if self.family.loader
            else None
        )
        profile = (
            get_base_profile(self.family.base_profile)
            if self.family.base_profile
            else None
        )
        value["base_profile"] = (
            {
                "name": profile.name,
                "format_version": profile.format_version,
                "trainer_factory": f"{profile.trainer_factory.__module__}.{profile.trainer_factory.__name__}",
            }
            if profile
            else None
        )
        if profile and self.task.camera_shape:
            value["base_profile"]["format_version"] = 5
        value["recipe_scope"] = (
            "Native task recipe. Launch config and existing launcher apply experiment "
            "reward/action/terrain overrides; this descriptor does not merge YAML."
        )
        value["recipe_selectors"] = {
            "env_recipe": "load_env_cfg(task_id, play=False)",
            "observations": "env_cfg.observations",
            "reward_recipe": "env_cfg.rewards",
            "action_recipe": "env_cfg.actions",
            "policy_bounds": "resolved_config.diffusion.action_bounds"
            if self.policy_bounds
            else None,
        }
        value["override_owners"] = {
            "rewards": "scaldp.rewards.specs.apply_action_rate_route"
            if self.family.base_profile
            else None,
            "actions": "scaldp.actions.projection.resolve_action_contract"
            if self.family.name == "action_matching"
            else "scaldp.actions.bounds.resolve_action_bounds"
            if self.family.base_profile
            else None,
            "supervision": "scaldp.supervision.guided_kd.TeacherGate"
            if (
                self.supervision == "guided_kd"
                or (
                    self.supervision == "zero_kd"
                    and self.task.task_id != "Unitree-Go2-Rough-G1Cmd-Depth"
                )
            )
            else None,
        }
        config_root = (
            "src/tasks/classic/config"
            if self.task.robot == "ant"
            else f"src/tasks/velocity/config/{self.task.robot}"
        )
        recipe_file = (
            "depth_env_cfg.py"
            if self.task.camera_shape
            else "envside_box.py"
            if self.task.task_id.endswith("-TeacherBox")
            else "env_cfgs.py"
        )
        value["source_files"] = {
            "task_contract": "src/scaldp/tasks.py",
            "task_registration": f"unitree_rl_mjlab/{config_root}/__init__.py",
            "native_observations_rewards_actions": f"unitree_rl_mjlab/{config_root}/{recipe_file}",
            "ppo_network_and_algorithm": f"unitree_rl_mjlab/{config_root}/"
            + ("depth_rl_cfg.py" if self.task.camera_shape else "rl_cfg.py"),
            "policy": (
                ("src/" if self.family.policy.module.startswith("scaldp.") else "")
                + self.family.policy.module.replace(".", "/")
                + ".py"
                if self.family.policy.module.startswith(("trudi.", "scaldp."))
                else None
            ),
            "trainer": (
                "unitree_rl_mjlab/"
                if self.family.trainer.module.startswith("src.")
                else "src/"
                if self.family.trainer.module.startswith("scaldp.")
                else ""
            )
            + self.family.trainer.module.replace(".", "/")
            + ".py",
            "checkpoint_dispatch": "src/scaldp/training_eval/policy_adapters.py",
        }
        if self.family.base_profile:
            value["network_components"] = (
                (
                    ["scaldp.policies.gaussian.GaussianActor"]
                    if self.family.name == "gaussian"
                    else ["scaldp.policies.score.TimeConditionedScore"]
                )
                + ["scaldp.policies.critic.DistributionalCritic"]
                + (
                    ["scaldp.policies.depth.DepthEncoder"]
                    if self.task.camera_shape
                    else []
                )
            )
        else:
            value["network_components"] = [self.family.policy.qualified_name]
        return json.loads(json.dumps(value))


def _ref(path: str) -> SymbolRef:
    module, name = path.rsplit(".", 1)
    return SymbolRef(module, name)


_SCAN = tuple(
    sorted(
        key
        for key, spec in TASK_SPECS.items()
        if not spec.legacy and spec.camera_shape is None
    )
)
_DEPTH = tuple(
    sorted(
        key
        for key, spec in TASK_SPECS.items()
        if spec.camera_shape is not None and not key.endswith("-Privileged")
    )
)
_CANDIDATE = (
    "Ant-Flat",
    "Unitree-G1-Rough",
    "Unitree-Go2-Rough-G1Cmd",
    "Unitree-Go2-Stairs-G1Cmd",
    "Unitree-Go2-Rough-G1Cmd-Depth",
)


def _families() -> tuple[FamilySpec, ...]:
    # Policy references name P2 owners; persisted loader/profile identities stay unchanged.
    rows = (
        (
            "scan_ppo",
            _SCAN,
            ("none",),
            "rsl_rl.models.MLPModel",
            "src.tasks.velocity.rl.runner.VelocityOnPolicyRunner",
            "unitree_rl_mjlab/scripts/train.py",
            "ppo_rsl_rl",
            None,
        ),
        (
            "depth_ppo",
            _DEPTH,
            ("none",),
            "rsl_rl.models.CNNModel",
            "src.tasks.velocity.rl.runner.VelocityOnPolicyRunner",
            "unitree_rl_mjlab/scripts/train.py",
            "go2_depth_ppo",
            None,
        ),
        (
            "privileged_depth_ppo",
            ("Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",),
            ("none",),
            "rsl_rl.models.MLPModel",
            "src.tasks.velocity.rl.runner.VelocityOnPolicyRunner",
            "unitree_rl_mjlab/scripts/train.py",
            None,
            None,
        ),
        (
            "trudi",
            _SCAN,
            ("none",),
            "scaldp.policies.diffusion.DiffusionActor",
            "scaldp.trainers.base.registry.create_base_trainer",
            "scripts/train_trudi_mjlab.py",
            "ctrudi",
            "canonical_reverse_base",
        ),
        (
            "forward_trudi",
            ("Unitree-G1-Stairs",),
            ("none",),
            "scaldp.policies.diffusion.DiffusionActor",
            "scaldp.trainers.base.registry.create_base_trainer",
            "scripts/train_trudi_mjlab.py",
            "ctrudi",
            "forward_trajectory_kl_base",
        ),
        (
            "candidate_a",
            _CANDIDATE,
            ("guided_kd", "zero_kd"),
            "scaldp.policies.diffusion.DiffusionActor",
            "scaldp.trainers.base.registry.create_base_trainer",
            "scripts/train_trudi_mjlab.py",
            "ctrudi",
            "canonical_reverse_base",
        ),
        (
            "gaussian",
            ("Ant-Flat", "Unitree-Go2-Rough-G1Cmd", "Unitree-Go2-Rough-G1Cmd-Depth"),
            ("guided_kd", "zero_kd"),
            "scaldp.policies.gaussian.GaussianActor",
            "scaldp.trainers.base.registry.create_base_trainer",
            "scripts/train_trudi_mjlab.py",
            "trudi_gaussian",
            "gaussian_reverse_base",
        ),
        (
            "action_matching",
            tuple(
                sorted(key for key, spec in TASK_SPECS.items() if spec.action_matching)
            ),
            ("action_matching",),
            "scaldp.policies.diffusion.DiffusionActor",
            "scaldp.trainers.action_matching.ActionMatchingTrainer",
            "scripts/train_trudi_action_matching.py",
            "trudi_student",
            "canonical_reverse_base",
        ),
        (
            "depth_student",
            ("Unitree-Go2-Stairs-G1Cmd-Depth",),
            ("guided_kd", "zero_kd"),
            "scaldp.policies.diffusion.DiffusionActor",
            "scaldp.trainers.base.registry.create_base_trainer",
            "scripts/train_trudi_mjlab.py",
            "ctrudi",
            "canonical_reverse_base",
        ),
    )
    result = [
        FamilySpec(
            name,
            tasks,
            supervision,
            _ref(policy),
            _ref(trainer),
            script,
            loader,
            profile,
        )
        for name, tasks, supervision, policy, trainer, script, loader, profile in rows
    ]
    result.extend(
        (
            FamilySpec(
                "depth_dagger",
                (),
                ("dagger",),
                _ref("rsl_rl.models.CNNModel"),
                _ref("scaldp.trainers.depth_dagger.DepthDaggerRunner"),
                "scripts/train_go2_depth_dagger.py",
                "go2_depth_dagger",
                status="blocked_current_contract",
                notes=(
                    "RoutedDepthTargets requires 234 scan inputs; current schema-2 env supplies 5093 actor_camera inputs. Historical checkpoints still use go2_depth_dagger.",
                ),
            ),
            FamilySpec(
                "dppo",
                ("Unitree-G1-Stairs",),
                ("none",),
                _ref("scaldp.policies.diffusion.DiffusionActor"),
                _ref("scaldp.trainers.dppo.DiffusionPPO"),
                "scripts/smoke_dppo_mjlab.py",
                None,
                status="correctness_smoke",
                notes=(
                    "The persisted dppo loader is a fail-closed stub; no checkpoint loader is advertised.",
                ),
            ),
            FamilySpec(
                "multihead_student",
                ("Unitree-G1-Rough",),
                ("multihead_kd",),
                _ref("scaldp.policies.multihead.MultiTeacherStudent"),
                _ref("scaldp.trainers.multihead.MultiTeacherStudentTrainer"),
                "scripts/train_trudi_student.py",
                None,
                status="retained_candidate",
                notes=(
                    "Exploratory multi-head graph; not Base TruDi or action matching.",
                ),
            ),
        )
    )
    return tuple(result)


# A tuple prevents callers from replacing rows in the shared navigation table.
FAMILIES = _families()


def list_families() -> tuple[FamilySpec, ...]:
    return FAMILIES


def _launch_config(family: str, task: TaskSpec, supervision: str) -> str | None:
    suffix = "zero_kd" if supervision == "zero_kd" else "kd"
    names = {
        ("candidate_a", "Ant-Flat"): f"candidate_a_ant_flat_{suffix}",
        ("candidate_a", "Unitree-Go2-Rough-G1Cmd"): f"candidate_a_go2_mixed_{suffix}",
        (
            "candidate_a",
            "Unitree-Go2-Rough-G1Cmd-Depth",
        ): "candidate_a_go2_depth_mixed_zero_kd" if supervision == "zero_kd" else None,
        ("candidate_a", "Unitree-Go2-Stairs-G1Cmd"): f"candidate_a_go2_stairs_{suffix}",
        ("candidate_a", "Unitree-G1-Rough"): "candidate_a_g1_mixed_kd"
        if supervision == "guided_kd"
        else None,
        (
            "gaussian",
            "Unitree-Go2-Rough-G1Cmd",
        ): f"candidate_a_go2_mixed_gaussian_{suffix}",
        (
            "gaussian",
            "Unitree-Go2-Rough-G1Cmd-Depth",
        ): "candidate_a_go2_depth_mixed_gaussian_zero_kd"
        if supervision == "zero_kd"
        else None,
        ("action_matching", "Ant-Flat"): "action_matching_ant_flat",
        ("action_matching", "Unitree-G1-Rough"): "action_matching_student",
        (
            "action_matching",
            "Unitree-Go2-Stairs-G1Cmd",
        ): "go2/action_matching_stairs_g1cmd",
        (
            "action_matching",
            "Unitree-Go2-Stairs-G1Cmd-TeacherBox",
        ): "go2/action_matching_stairs_g1cmd_teacherbox",
        ("forward_trudi", "Unitree-G1-Stairs"): "forward",
        ("multihead_student", "Unitree-G1-Rough"): "student",
        (
            "depth_student",
            "Unitree-Go2-Stairs-G1Cmd-Depth",
        ): "candidate_a_go2_depth_stairs_kd0"
        if supervision == "zero_kd"
        else "candidate_a_go2_depth_stairs_kd001",
    }
    name = names.get((family, task.task_id))
    if family == "trudi":
        if task.robot == "ant":
            name = "ant_flat"
        elif task.robot == "g1" and task.campaign_task:
            name = (
                task.family
                if not task.mode and task.task_id != "Unitree-G1-Stairs-TeacherBox"
                else None
            )
        elif task.robot == "go2":
            name = {
                "Unitree-Go2-Stairs": "go2/stairs_upstream",
                "Unitree-Go2-Stairs-G1Cmd": "go2/stairs_g1cmd",
                "Unitree-Go2-Stairs-G1Cmd-TeacherBox": "go2/stairs_g1cmd_teacherbox",
                "Unitree-Go2-Slopes-G1Cmd": "go2/slopes_g1cmd",
                "Unitree-Go2-RandomRough-G1Cmd": "go2/rough_g1cmd",
                "Unitree-Go2-Waves-G1Cmd": "go2/waves_g1cmd",
            }.get(task.task_id)
    # No exact shipped overlay means an explicit caller config is required.
    return f"configs/trudi/{name}.yaml" if name else None


def resolve_family(
    family: str,
    task_id: str,
    observation_schema: int | None = None,
    supervision: str | None = None,
) -> FamilyDescriptor:
    """Resolve a supported navigation row, rejecting mismatches before imports.

    This describes current contracts. Historical checkpoint schema dispatch stays
    in base.registry/depth_policy_adapters; schema 1 depth is not fresh training.
    """
    spec = next((item for item in FAMILIES if item.name == family), None)
    if spec is None:
        raise ValueError(
            f"unknown family {family!r}; choose from {[row.name for row in FAMILIES]}"
        )
    task = get_task_spec(task_id)
    if task_id not in spec.tasks:
        raise ValueError(
            f"family {family!r} does not support task {task_id!r}"
            + (f": {' '.join(spec.notes)}" if spec.notes else "")
        )
    schema = (
        task.observation_schema_version
        if observation_schema is None
        else observation_schema
    )
    if type(schema) is not int or schema != task.observation_schema_version:
        raise ValueError(
            f"task {task_id!r} requires current observation schema {task.observation_schema_version}"
        )
    selected = spec.supervision[0] if supervision is None else supervision
    mixed_depth = task.task_id == "Unitree-Go2-Rough-G1Cmd-Depth" and family in (
        "candidate_a",
        "gaussian",
    )
    if mixed_depth and supervision is None:
        selected = "zero_kd"
    if mixed_depth and selected != "zero_kd":
        raise ValueError("mixed Go2 depth geometry supports teacher-free zero_kd only")
    if selected not in spec.supervision:
        raise ValueError(
            f"family {family!r} supports supervision {spec.supervision}, got {selected!r}"
        )
    depth = task.camera_shape is not None
    recipe = _ref("mjlab.tasks.registry.load_env_cfg")
    teacher = None
    teacher_groups: tuple[str, ...] = ()
    teacher_dim = None
    teacher_kind = None
    if selected != "none" and not mixed_depth:
        # The admitted depth student uses the native actor_camera teacher.
        # Current mixed-depth scan-teacher rows are refused above.
        teacher_groups = ("actor", "camera") if depth else ("actor",)
        teacher_dim = task.teacher_obs_dim if depth else task.actor_obs_dim
        teacher_kind = "actor_camera" if depth else "actor"
        teacher = _ref(
            "scaldp.supervision.depth_teacher.load_depth_ppo_teacher"
            if depth
            else "scaldp.supervision.ppo.load_ppo_teacher"
        )
    observations = ObservationSpec(
        schema,
        ("critic",)
        if family == "privileged_depth_ppo"
        else ("actor", "camera")
        if depth
        else ("actor",),
        ("critic",),
        teacher_groups,
        teacher_dim,
        teacher_kind,
        recipe,
    )
    builder = "scaldp.envs.mjlab.build_mjlab_env"
    if mixed_depth:
        builder = "scaldp.runs.environments.build_mixed_run_env"
    elif family in ("candidate_a", "gaussian") and task.family == "mixed":
        builder = "scaldp.runs.environments.build_routed_mixed_env"
    elif family in ("action_matching", "multihead_student"):
        builder = (
            "scaldp.runs.environments.build_flat_task_env"
            if task.family == "flat"
            else "scaldp.runs.environments.build_mixed_family_env"
        )
    return FamilyDescriptor(
        spec,
        task,
        selected,
        observations,
        _ref(builder),
        recipe,
        recipe,
        recipe,
        _ref("scaldp.actions.bounds.resolve_action_bounds")
        if spec.base_profile
        else None,
        teacher,
        _launch_config(family, task, selected),
        _ref("mjlab.tasks.registry.load_rl_cfg") if family.endswith("ppo") else None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "list", help="list families and their supported task/supervision rows"
    )
    describe = commands.add_parser(
        "describe", help="print one resolved descriptor as JSON"
    )
    describe.add_argument("--family")
    describe.add_argument("--task")
    describe.add_argument("--observation-schema", type=int)
    describe.add_argument("--supervision")
    describe.add_argument(
        "--config", type=Path, help="JSON descriptor axes (not a training YAML)"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            value = [asdict(row) for row in list_families()]
        else:
            if args.config:
                if any(
                    value is not None
                    for value in (
                        args.family,
                        args.task,
                        args.observation_schema,
                        args.supervision,
                    )
                ):
                    raise ValueError("use either --config or explicit descriptor axes")
                axes = json.loads(args.config.read_text())
                if not isinstance(axes, dict) or set(axes) - {
                    "family",
                    "task_id",
                    "observation_schema",
                    "supervision",
                }:
                    raise ValueError(
                        "descriptor JSON accepts only family, task_id, observation_schema and supervision"
                    )
                if not isinstance(axes.get("family"), str) or not isinstance(
                    axes.get("task_id"), str
                ):
                    raise ValueError(
                        "descriptor JSON requires string family and task_id"
                    )
                value = resolve_family(**axes).as_dict()
            else:
                if not args.family or not args.task:
                    raise ValueError(
                        "describe requires --family and --task, or --config"
                    )
                value = resolve_family(
                    args.family, args.task, args.observation_schema, args.supervision
                ).as_dict()
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(value, indent=2, sort_keys=True))
    return 0


# Preserve historical lookup paths for pickles and introspection.
get_base_profile.__module__ = "scaldp.registry"
SymbolRef.__module__ = "scaldp.registry"
FamilySpec.__module__ = "scaldp.registry"
ObservationSpec.__module__ = "scaldp.registry"
FamilyDescriptor.__module__ = "scaldp.registry"
_ref.__module__ = "scaldp.registry"
_families.__module__ = "scaldp.registry"
list_families.__module__ = "scaldp.registry"
_launch_config.__module__ = "scaldp.registry"
resolve_family.__module__ = "scaldp.registry"
main.__module__ = "scaldp.registry"


if __name__ == "__main__":
    raise SystemExit(main())
