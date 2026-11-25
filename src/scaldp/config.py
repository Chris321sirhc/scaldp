from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

from scaldp.actions.bounds import resolve_action_bounds
from scaldp.config_action_boxes import (
    action_box_config_root,
    resolve_action_box_reference,
)
from scaldp.tasks import CANONICAL_FAMILIES, ordered_families
from scaldp.tasks import (
    ACTION_VARIANT_TASKS,
    LEGACY_FAMILIES,
    MODE_SUFFIXES,
    TERRAIN_FAMILIES,
    TASK_SPECS,
    get_task_spec,
)

# The task registry (trudi/tasks.py) is the single source for what a task id is.
# Everything below is a view over TASK_SPECS (or a frozen literal tests compare the
# views against), re-exported at its historical import path so no caller changes.
# `TERRAIN_FAMILIES`, `MODE_SUFFIXES`, `LEGACY_FAMILIES` and `ACTION_VARIANT_TASKS`
# are the registry's row tables, imported unchanged.

# Today's TASKS: the per-family campaign tasks plus the historical ids that must
# keep resolving.
TASKS = {
    task_id: spec.family
    for task_id, spec in TASK_SPECS.items()
    if spec.campaign_task or spec.legacy
}
# Non-G1 campaign tasks. Ant-Flat is the classic MuJoCo Ant forward run
# (unitree_rl_mjlab `src/tasks/classic`): a flat plane with no terrain generator,
# no observation-noise suffixes, and its own contract below. Merged into TASKS so
# every lookup keeps one vocabulary; the G1 expansion is untouched.
NON_G1_TASKS = {
    task_id: spec.family
    for task_id, spec in TASK_SPECS.items()
    if spec.campaign_task and spec.robot != "g1"
}

# Per-task training contracts: (actor_obs, critic_obs, action, control_hz). Every
# G1 task shares the locked 285/300/29 contract at 50 Hz; Ant-Flat carries its own
# (48/48/8 at 60 Hz -- 120 Hz sim x decimation 2). The check in
# `_validate_shared_blocks` resolves through `get_task_spec` now; these two names
# stay because tests pin them to the registry rows.
G1_TASK_CONTRACT = (285, 300, 29, 50)
NON_G1_TASK_CONTRACTS = {
    task_id: (
        spec.actor_obs_dim,
        spec.critic_obs_dim,
        spec.action_dim,
        spec.control_frequency_hz,
    )
    for task_id, spec in TASK_SPECS.items()
    if spec.robot != "g1"
}

QUALITATIVE_PROFILES = ("task-default", "clean-qualitative", "stress-qualitative")
PUBLIC_QUALITATIVE_PROFILES = ("clean-qualitative", "stress-qualitative")
QUALITATIVE_MEDIA_KEYS = {
    "clean-qualitative": "media/qualitative_clean_level",
    "stress-qualitative": "media/qualitative_stress_level",
}
DEFAULT_QUALITATIVE_LEVEL_ROWS = {"low": 0, "middle": 5, "high": 9}


def qualitative_profile_spec(
    profile: str,
    task_id: str,
    command: tuple[float, float, float],
) -> dict[str, Any]:
    """Validate an explicit post-hoc media profile without changing a task config."""
    if profile not in QUALITATIVE_PROFILES:
        raise ValueError(f"unknown qualitative profile {profile!r}")
    if task_id not in TASKS:
        raise ValueError(f"unsupported qualitative task {task_id!r}")
    if profile != "task-default" and task_id.endswith(MODE_SUFFIXES[1:]):
        raise ValueError(
            "qualitative media retains bare Unoise; select the bare task id"
        )
    if len(command) != 3 or not all(math.isfinite(float(value)) for value in command):
        raise ValueError("qualitative command must contain three finite values")
    return {
        "profile": profile,
        "task_id": task_id,
        "command": {
            "lin_vel_x": float(command[0]),
            "lin_vel_y": float(command[1]),
            "ang_vel_z": float(command[2]),
        },
        "observation_mode": "bare_unoise"
        if not any(task_id.endswith(suffix) for suffix in MODE_SUFFIXES[1:])
        else "explicit_task_noise_mode",
        "removed_disturbances": (
            [
                "push_robot",
                "foot_friction",
                "encoder_bias",
                "base_com",
                "reset_base_xy_yaw",
            ]
            if profile == "clean-qualitative"
            else []
        ),
        "retained_disturbances": (
            ["push_robot", "foot_friction", "encoder_bias", "base_com", "reset_base"]
            if profile in {"task-default", "stress-qualitative"}
            else ["reset_robot_joints"]
        ),
        "evidence_role": "qualitative_only",
    }


def validate_monitor_current(block: Any) -> None:
    """Validate the opt-in live-terrain diagnostic without enabling it."""
    if block is None:
        return
    if not isinstance(block, dict):
        raise ValueError("monitor_current must be a mapping")
    if not isinstance(block.get("enabled", False), bool):
        raise ValueError("monitor_current.enabled must be boolean")
    if int(block.get("interval_transitions", 0)) != 10_000_000:
        raise ValueError("monitor_current.interval_transitions is locked to 10000000")
    if int(block.get("population", 0)) != 100:
        raise ValueError("monitor_current.population is locked to 100")
    if int(block.get("grid_rows", 0)) != 10 or int(block.get("grid_columns", 0)) != 20:
        raise ValueError("monitor_current grid is locked to 10x20")
    seed = block.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("monitor_current.seed must be a non-negative integer")


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def default_shared_path(path: str | Path) -> Path:
    """The shared block an overlay merges onto when the caller names none.

    A sibling ``shared.yaml`` wins. Campaign overlays live in ``configs/campaigns/``
    (Plan 6) and robot overlays live in ``configs/trudi/<robot>/`` (H-E27 Phase C/D);
    neither has a sibling by design, so both fall back to
    ``configs/trudi/shared.yaml``. Any other directory keeps today's behaviour:
    the sibling path is returned as-is, and a missing file surfaces at load time.
    """
    path = Path(path)
    sibling = path.with_name("shared.yaml")
    if sibling.exists():
        return sibling
    if path.parent.parent.name == "trudi":
        # Robot subdirectory (configs/trudi/<robot>/): the shared block is the
        # one the family overlays merge onto, one level up.
        return path.parent.parent / "shared.yaml"
    if path.parent.name == "campaigns":
        return path.parent.parent / "trudi" / "shared.yaml"
    return sibling


def load_config(
    path: str | Path, shared: str | Path | None = None, *, config_root=None
) -> dict[str, Any]:
    path = Path(path).resolve()
    config, overlay = _load_config_sources(path, shared)
    box_spec = (config.get("diffusion") or {}).get("action_bounds")
    if isinstance(box_spec, Mapping) and (
        "record" in box_spec or "sha256" in box_spec
    ):
        resolve_action_box_reference(
            config, config_root=action_box_config_root(path, config_root)
        )
    resolve_required_recipe_parameters(config)
    from scaldp.config_logging import resolve_logging

    resolve_logging(config, overlay=overlay, config_root=config_root)
    validate_config(config)
    return config


def load_config_mapping(
    path: str | Path, shared: str | Path | None = None
) -> dict[str, Any]:
    """Merge shared defaults and a YAML extends chain without resolving or validating."""
    config, _ = _load_config_sources(Path(path).resolve(), shared)
    return config


def load_config_sources(
    path: str | Path, shared: str | Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return resolved source YAML plus its merged overlay, excluding shared defaults."""
    return _load_config_sources(Path(path).resolve(), shared)


def _load_config_sources(
    path: Path, shared: str | Path | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    shared_path = Path(shared) if shared else default_shared_path(path)
    with shared_path.open(encoding="utf-8") as stream:
        base = yaml.safe_load(stream) or {}
    overlays = _load_config_chain(path)
    overlay: dict[str, Any] = {}
    config = base
    for item in overlays:
        overlay = _merge(overlay, item)
        config = _merge(config, item)
    config.pop("extends", None)
    return config, overlay


def _load_config_chain(path: Path) -> list[dict[str, Any]]:
    """Load extends parents before the named leaf, with cycle detection."""
    chain: list[dict[str, Any]] = []
    active: list[Path] = []
    loaded: set[Path] = set()

    def visit(current: Path) -> None:
        current = current.resolve()
        if current in active:
            cycle = " -> ".join(str(item) for item in (*active, current))
            raise ValueError(f"config extends cycle: {cycle}")
        if not current.is_file():
            raise FileNotFoundError(f"config extends parent does not exist: {current}")
        if current in loaded:
            return
        active.append(current)
        try:
            with current.open(encoding="utf-8") as stream:
                overlay = yaml.safe_load(stream) or {}
            if not isinstance(overlay, dict):
                raise ValueError(f"config must contain a YAML mapping: {current}")
            parent = overlay.get("extends")
            if parent is not None:
                if (
                    not isinstance(parent, str)
                    or not parent.strip()
                    or Path(parent).is_absolute()
                    or parent.strip() != parent
                ):
                    raise ValueError(
                        f"config extends must be a non-empty relative path string: {current}"
                    )
                visit(current.parent / parent)
            chain.append(
                {key: value for key, value in overlay.items() if key != "extends"}
            )
            loaded.add(current)
        finally:
            active.pop()

    visit(path)
    return chain


# The two ratified launch options for final and H1a Go2 depth runs
# (docs/reference/go2-depth-env-count.md): 4096 needs >= 90 GiB, 2048 >= 60 GiB.
FINAL_SCOPE_ENV_COUNTS = (2048, 4096)

# Recipe scopes whose runs are admitted at exactly those env counts.
FINAL_RECIPE_SCOPES = frozenset({"campaign", "h1a"})


def apply_target_minibatch_size(
    config: dict[str, Any], num_envs: int, cli_target: int | None = None
) -> int | None:
    """Derive ``training.minibatches`` so each minibatch holds a fixed transition count.

    The size comes from ``--target-minibatch-size`` when given, else from the
    recipe's ``training.target_minibatch_size``; the count follows the resolved
    environment count, so one recipe runs 128 minibatches at 4096 envs and 64 at
    2048. Both options keep the 4096-transition minibatch and the optimizer
    schedule (287 x 512 gradient steps at 4096 ~= 573 x 256 at 2048). An env
    count whose iteration does not split into whole minibatches is refused.
    """
    training = config.get("training") or {}
    target = cli_target if cli_target else training.get("target_minibatch_size")
    if not target:
        return None
    rollout_steps = int(training["rollout_steps"])
    num_envs = int(num_envs)
    target = int(target)
    samples = rollout_steps * num_envs
    if samples % target:
        raise ValueError(
            f"{samples} transitions per iteration ({num_envs} envs x {rollout_steps} "
            f"steps) do not divide into {target}-transition minibatches"
        )
    minibatches = samples // target
    config["training"]["minibatches"] = minibatches
    return minibatches


def enforce_scope_env_counts(config: Mapping[str, Any], num_envs: int) -> None:
    """Refuse an env count outside the two ratified options on a final or H1a recipe.

    Both entry points call this with their resolved env count, so a campaign
    typo (or the action-matching launcher's 64-env default) cannot start a
    final run at an unmeasured capacity.
    """
    parameters = config.get("recipe_parameters") or {}
    if parameters.get("scope") not in FINAL_RECIPE_SCOPES:
        return
    num_envs = int(num_envs)
    if num_envs not in FINAL_SCOPE_ENV_COUNTS:
        raise ValueError(
            f"recipe scope {parameters.get('scope')!r} admits num_envs in "
            f"{list(FINAL_SCOPE_ENV_COUNTS)} (the two ratified launch options, "
            f"docs/reference/go2-depth-env-count.md); got {num_envs}"
        )


def _h1a_lambda_from_environment(
    parameters: Mapping[str, Any], mode: str
) -> int | float | None:
    """The four-terrain selected weight for an H1a recipe, from the launch shell.

    D7.3 selects one weight per arm (TruDi-KD, TruDi-AM, Gaussian-KD,
    Gaussian-AM), so the environment name carries the recipe's own
    ``lambda_selection`` student: ``H1A_TRUDI_KD_LAMBDA`` and its three
    siblings (``SCALDP_H1A_*`` is the forwarded spelling train.sbatch passes
    into the container). No default: unset stays unset and the load refuses
    below.
    """
    selection = parameters.get("lambda_selection") or {}
    student = str(selection.get("student", "")).strip().upper()
    if not student:
        return None
    names = (
        f"SCALDP_H1A_{student}_{mode.upper()}_LAMBDA",
        f"H1A_{student}_{mode.upper()}_LAMBDA",
    )
    for name in names:
        raw = os.environ.get(name)
        if raw is None or raw == "":
            continue
        try:
            return float(raw)
        except ValueError as error:
            raise ValueError(
                f"{name}={raw!r} is not a number; the H1a {student.lower()} {mode} "
                "weight must be one of the four-terrain selection values"
            ) from error
    return None


def _h1a_lambda_env_name(parameters: Mapping[str, Any], mode: str) -> str:
    selection = parameters.get("lambda_selection") or {}
    student = str(selection.get("student", "")).strip().upper() or "<STUDENT>"
    return f"H1A_{student}_{mode.upper()}_LAMBDA"


def resolve_required_recipe_parameters(config: dict[str, Any]) -> None:
    """Bind H1a's selected weight; an unresolved template never becomes a run."""
    parameters = config.get("recipe_parameters") or {}
    if parameters.get("scope") != "h1a":
        return
    mode = parameters.get("guidance")
    if mode == "zero":
        return
    if mode not in {"kd", "am"}:
        raise ValueError("H1a guidance must be zero, kd or am")
    value = (parameters.get("campaign_values") or {}).get("selected_lambda")
    if value is None:
        value = _h1a_lambda_from_environment(parameters, mode)
    allowed = {"kd": (0.005, 0.01, 0.02), "am": (0.1, 1.0, 10.0)}[mode]
    if type(value) not in (int, float) or value not in allowed:
        raise ValueError(
            f"H1a requires selected_lambda from the four-terrain {mode} selection; "
            f"set recipe_parameters.campaign_values.selected_lambda to one of {allowed} "
            f"(or export {_h1a_lambda_env_name(parameters, mode)})"
        )
    value = float(value)
    # Write the binding back so the resolved config records the run's weight and
    # require_recipe_launch_parameters sees the same value it validated against.
    (parameters.setdefault("campaign_values", {}))["selected_lambda"] = value
    key = "guided_distillation" if mode == "kd" else "action_matching"
    block = config.get(key)
    if not isinstance(block, dict):
        raise ValueError(f"H1a {mode} requires {key}")
    if block.get("lambda") not in (None, value):
        raise ValueError("H1a lambda disagrees with selected_lambda")
    block["lambda"] = float(value)


def require_recipe_launch_parameters(config: Mapping[str, Any]) -> None:
    """Refuse missing ratification or drift from the declared campaign parameters."""
    parameters = config.get("recipe_parameters") or {}
    if parameters.get("scope") not in {"campaign_pending_grid", "campaign", "h1a"}:
        return
    campaign = parameters.get("campaign_values") or {}
    interval = campaign.get("checkpoint_interval_transitions")
    if type(interval) is not int or interval <= 0:
        raise ValueError(
            "final recipe requires a ratified checkpoint_interval_transitions parameter"
        )
    if config["training"]["checkpoint_interval_transitions"] != interval:
        raise ValueError(
            "training checkpoint interval disagrees with the ratified recipe parameter"
        )
    if parameters.get("scope") in {"campaign", "h1a"}:
        if config["training"]["total_transitions"] != campaign.get("total_transitions"):
            raise ValueError("training budget disagrees with the ratified recipe parameter")
        seeds = campaign.get("seed_ids")
        if (
            not isinstance(seeds, (list, tuple))
            or len(seeds) != 3
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != 3
        ):
            raise ValueError("final recipe requires three distinct ratified seed_ids")
        if config.get("seed") not in seeds:
            raise ValueError("run seed is not in the ratified seed_ids")
        if parameters.get("scope") == "h1a" and parameters.get("guidance") != "zero":
            mode = parameters.get("guidance")
            key = "guided_distillation" if mode == "kd" else "action_matching"
            selected = campaign.get("selected_lambda")
            if selected is None or (config.get(key) or {}).get("lambda") != selected:
                raise ValueError("H1a launch requires the resolved selected_lambda")
    if parameters.get("observations_ratified_for_real_run") is not True:
        raise ValueError(
            "final recipe requires per-run actor/critic observation ratification"
        )


def _validate_depth_contract(config: dict[str, Any], expected: Any) -> None:
    contract = config.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("depth task requires a contract mapping")
    declared = contract.get("observation_schema_version")
    if type(declared) is not int or declared not in (1, 2):
        raise ValueError(
            "depth contract.observation_schema_version must be integer 1 or 2"
        )
    if declared != expected.observation_schema_version:
        # Fresh depth training requires the TaskSpec's schema (2); a schema-1
        # document is historical-reader material only.
        raise ValueError(
            f"depth contract.observation_schema_version must be {expected.observation_schema_version}"
        )
    if declared == 1:
        # Historical schema-1 identity (packed scan actor, 261 critic, 234 flat
        # teacher): validated against its own recorded constants, distinct from
        # the schema-2 depth contract. Reader-side only.
        integer_fields = {
            "actor_observation_dim": 47,
            "critic_observation_dim": 261,
            "action_dim": expected.action_dim,
            "control_frequency_hz": expected.control_frequency_hz,
            "teacher_observation_dim": 234,
        }
    else:
        integer_fields = {
            "actor_observation_dim": expected.actor_obs_dim,
            "critic_observation_dim": expected.critic_obs_dim,
            "action_dim": expected.action_dim,
            "control_frequency_hz": expected.control_frequency_hz,
            "teacher_observation_dim": expected.teacher_obs_dim,
            "forward_scan_rays": 961,
        }
        if contract.get("teacher_kind") == "privileged_critic":
            # PF2: the privileged teacher consumes the clean critic row, so the raw
            # teacher width is the critic width. Only the Go2 depth rows carry a
            # 1222-wide critic; the actor_camera identity (5093) stays the default.
            integer_fields["teacher_observation_dim"] = expected.critic_obs_dim
            if expected.critic_obs_dim != 1222:
                raise ValueError(
                    "depth contract.teacher_kind privileged_critic requires a 1222-wide critic group"
                )
        elif contract.get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
            integer_fields["teacher_observation_dim"] = (
                388 if contract["teacher_kind"] == "fwdscan_actor" else 234
            )
    for key, value in integer_fields.items():
        if type(contract.get(key)) is not int or contract[key] != value:
            raise ValueError(f"depth contract.{key} must be integer {value}")
    if declared == 2 and contract.get("teacher_kind") not in (
        expected.teacher_kind,
        "privileged_critic",
        "scan_actor",
        "fwdscan_actor",
    ):
        raise ValueError(
            f"depth contract.teacher_kind must be {expected.teacher_kind!r}"
        )
    shape = contract.get("camera_shape")
    if (
        not isinstance(shape, list)
        or any(type(dim) is not int for dim in shape)
        or tuple(shape) != expected.camera_shape
    ):
        raise ValueError(
            f"depth contract.camera_shape must be {list(expected.camera_shape)}"
        )

    perception = config.get("perception")
    camera_fields = {
        "sensor": "front_depth",
        "near": 0.3,
        "far": 3.0,
        "fovy": 58.0,
        "latency_steps": 7,
        "parent_body": "robot/base_link",
        "pos": (0.350, 0.0, 0.100),
        "quat": (0.6472, 0.2848, -0.2848, -0.6472),
        "storage_dtype": "float32",
    }
    if declared == 2:
        # CW-46-03: the schema-2 noise/clip metadata is strict — kind, units,
        # mean, std and clip must equal the configured camera term exactly.
        camera_fields["camera_noise"] = {
            "kind": "gaussian",
            "units": "normalized",
            "mean": 0.0,
            "std": 0.0115470054,
        }
        camera_fields["camera_clip"] = [-0.5, 0.5]
    if not isinstance(perception, dict):
        raise ValueError("depth task requires a perception mapping")
    for key, value in camera_fields.items():
        observed = perception.get(key)
        if isinstance(value, tuple) and isinstance(observed, (list, tuple)):
            observed = tuple(observed)
        if isinstance(value, Mapping) and isinstance(observed, dict):
            if observed != value:
                raise ValueError(f"depth perception.{key} must be {value}")
            continue
        if isinstance(value, (int, float)):
            if isinstance(observed, bool) or not isinstance(observed, (int, float)):
                raise ValueError(f"depth perception.{key} must be {value}")
        if isinstance(value, list) and isinstance(observed, list):
            if observed != value:
                raise ValueError(f"depth perception.{key} must be {value}")
            continue
        if observed != value:
            raise ValueError(f"depth perception.{key} must be {value}")


def _validate_shared_blocks(config: dict[str, Any]) -> None:
    """The contract/training/network/capacity checks every TruDi run shares.

    Shared by the per-family campaign config and the unified student's, because the
    student reuses the same locked observation contract and the same capacity ladder.
    """
    from scaldp.observations.specs import resolve_actor_inputs

    resolve_actor_inputs(config)
    task_id = config.get("task_id")
    expected = get_task_spec(task_id)
    if expected.camera_shape is not None:
        _validate_depth_contract(config, expected)
    contract = config["contract"]
    if (
        contract["actor_observation_dim"],
        contract["critic_observation_dim"],
        contract["action_dim"],
    ) != expected.contract:
        raise ValueError(
            f"task {task_id!r} requires the locked "
            f"{expected.contract[0]}/{expected.contract[1]}/{expected.contract[2]} contract"
        )
    if contract["control_frequency_hz"] != expected.control_frequency_hz:
        raise ValueError(
            f"task {task_id!r} must run at {expected.control_frequency_hz} Hz"
        )
    enabled = config.get("logging", {}).get("eval", {}).get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("logging.eval.enabled must be a boolean")
    training = config["training"]
    for key in ("total_transitions", "rollout_steps", "epochs", "minibatches"):
        if int(training[key]) <= 0:
            raise ValueError(f"training.{key} must be positive")
    video_every = training.get("video_every_n_evaluations", 1)
    if type(video_every) is not int or video_every < 0:
        raise ValueError(
            "training.video_every_n_evaluations must be a non-negative integer"
        )
    # S-T-TERM-LOGGING: sampled per-term gradient norms. 0 (the default) keeps them
    # off entirely; N > 0 samples them on the last minibatch of every Nth update.
    term_grad_norm_every = training.get("term_grad_norm_every", 0)
    if type(term_grad_norm_every) is not int or term_grad_norm_every < 0:
        raise ValueError("training.term_grad_norm_every must be a non-negative integer")
    # S-T-TERM-LOGGING step 4: the diagnostic value heads must be explicitly on or off
    # (default off); when on, the trainer carries the reward-component columns and two
    # fit-only value heads that never touch the policy path.
    diagnostic_value_heads = training.get("diagnostic_value_heads", False)
    if type(diagnostic_value_heads) is not bool:
        raise ValueError("training.diagnostic_value_heads must be a boolean")
    # PF6: network.depth_encoder selects the depth encoder schema. Absent means the
    # original conv_elu_gap_v1; it only exists on a task that has a camera.
    from scaldp.checkpoints.contracts import config_depth_encoder_kind

    config_depth_encoder_kind(config)
    if "depth_encoder" in config["network"] and expected.camera_shape is None:
        raise ValueError(
            f"network.depth_encoder requires a depth task, not {task_id!r}"
        )
    support = config["network"]["critic_support"]
    if len(support) != 2 or support[0] >= support[1]:
        raise ValueError("critic_support must contain increasing lower/upper bounds")
    candidates = config["capacity_preflight"]["candidates"]
    if candidates != [4096, 2048, 1024]:
        raise ValueError("capacity candidates are locked to 4096, 2048, 1024")
    diffusion = config["diffusion"]
    if float(diffusion["kl_bound"]) <= 0.0:
        raise ValueError("diffusion.kl_bound must be positive")
    # The dual variables are log-parameterised, so a non-positive start is a domain
    # error rather than an aggressive setting.
    for key in ("kl_start", "entropy_start"):
        if key in diffusion and float(diffusion[key]) <= 0.0:
            raise ValueError(
                f"diffusion.{key} must be positive (it is log-parameterised)"
            )
    # W-0f: the bound of a = b + c*tanh(x). Validated here so an overlay typo dies at
    # config time. The default lives in DEFAULT_ACTION_BOUNDS plus the engine's
    # `.get`, NOT in shared.yaml: the key being absent is what keeps every existing
    # overlay resolving byte-identically to before.
    #
    # W-0g: the value may also be a per-joint mapping -- a `rule` selector or explicit
    # `b`/`c` vectors. `resolve_action_bounds` is the one place that knows both shapes,
    # so validation goes through it rather than duplicating the rules here. A `rom`
    # rule derives from the G1 MJCF, which this import does not need mjlab for.
    # H-E47: the opt-in eta bound. Validated here so a one-sided or out-of-range
    # overlay dies at config time, not at actor construction on the cluster.
    if "eta_max_fraction" in diffusion or "eta_min" in diffusion:
        from scaldp.checkpoints.contracts import resolve_eta_bounds

        resolve_eta_bounds(
            diffusion.get("eta_max_fraction"),
            diffusion.get("eta_min"),
            float(diffusion["initial_std"]),
        )
    if "action_bounds" in diffusion:
        try:
            resolve_action_bounds(
                diffusion["action_bounds"], int(config["contract"]["action_dim"])
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"diffusion.action_bounds is invalid: {error}") from error
    if config.get("algorithm_profile") in {
        "canonical_reverse_base",
        "forward_trajectory_kl_base",
    }:
        if int(diffusion["steps"]) != 8:
            raise ValueError("canonical_reverse_base requires eight diffusion steps")
        if not diffusion.get("learn_backward", False):
            pass
        else:
            raise ValueError("canonical_reverse_base requires learn_backward: false")
        if diffusion.get("learn_dt", False):
            raise ValueError("canonical_reverse_base requires learn_dt: false")
        expected_factors = [
            0.99984472,
            0.95769808,
            0.84703368,
            0.68443608,
            0.49427304,
            0.30504320,
            0.14510544,
            0.03842864,
        ]
        if [
            float(value) for value in diffusion.get("dt_factors", [])
        ] != expected_factors:
            raise ValueError(
                "canonical_reverse_base has an unresolved dt factor schedule"
            )
        if float(diffusion.get("dt_base", 0.0)) != 0.125:
            raise ValueError("canonical_reverse_base requires dt_base 1/8")
        if float(diffusion.get("friction", 0.0)) != 1.0:
            raise ValueError("canonical_reverse_base requires friction 1.0")
        if diffusion.get("learn_friction") is not True:
            raise ValueError("canonical_reverse_base requires learn_friction: true")
        if (
            float(config.get("aux_loss_mult", training.get("aux_loss_mult", 0.0)))
            != 1.0
        ):
            raise ValueError("Base source profiles require aux_loss_mult 1.0")
        if float(diffusion.get("entropy_start", 0.0)) != 0.01:
            raise ValueError("Base source profiles require entropy_start 0.01")
        if float(diffusion.get("kl_start", 0.0)) != 0.01:
            raise ValueError("Base source profiles require kl_start 0.01")
        if float(diffusion.get("entropy_target_mult", 0.0)) != 4.0:
            raise ValueError(
                "Base source profiles require entropy target +4 per action dimension, "
                "which is +116 on the G1"
            )
    if config.get("algorithm_profile") == "gaussian_reverse_base":
        # H-E70: the dual settings ride the diffusion block for config parity with
        # the other Base profiles; the chain keys (steps/dt/friction/learn_*) are
        # inert here and deliberately unchecked. The eta refusal lives in the
        # registry validator: no eta keys, ever, on this profile.
        if float(diffusion["kl_bound"]) <= 0.0:
            raise ValueError(
                "gaussian_reverse_base requires a positive diffusion.kl_bound"
            )
        if (
            float(config.get("aux_loss_mult", training.get("aux_loss_mult", 0.0)))
            != 1.0
        ):
            raise ValueError("Base source profiles require aux_loss_mult 1.0")
        if float(diffusion.get("entropy_start", 0.0)) != 0.01:
            raise ValueError("Base source profiles require entropy_start 0.01")
        if float(diffusion.get("kl_start", 0.0)) != 0.01:
            raise ValueError("Base source profiles require kl_start 0.01")
        if float(diffusion.get("entropy_target_mult", 0.0)) != 4.0:
            raise ValueError(
                "Base source profiles require entropy target +4 per action dimension"
            )
    if config.get("algorithm_profile") == "forward_trajectory_kl_base":
        if int(diffusion["steps"]) != 8:
            raise ValueError(
                "forward_trajectory_kl_base requires eight diffusion steps"
            )
        if diffusion.get("kl_action_rep") != 1:
            raise ValueError("forward_trajectory_kl_base requires kl_action_rep: 1")


# Legacy non-campaign tasks whose family set comes from a routed teacher declaration.
ROUTED_MIXED_TASKS = (
    "Unitree-G1-Rough",
    "Unitree-Go2-Rough-G1Cmd",
)
# One non-campaign depth task admits an explicit teacher-independent geometry recipe.
TEACHER_FREE_MIXED_DEPTH_TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
EXPLICIT_MIXED_TASKS = (TEACHER_FREE_MIXED_DEPTH_TASK,)
# `terrain.family_allocation`: how the grid's columns split across families.
# "proportional" keeps the recipe's sub-terrain proportions (the H-E41 default);
# "uniform" gives every family the same share (H-E43).
FAMILY_ALLOCATIONS = ("proportional", "uniform")


def _validate_routed_mixed_task(config: dict[str, Any]) -> None:
    """A non-campaign task a Base run may train on: a mixed grid (H-E41, H-E47).

    Only a routed Candidate-A block needs it, because only there does each row's KD
    target depend on the terrain family under the robot. The grid is the action-matching
    student's (same task, same ``terrain`` block). Named evaluation conditions and the
    monitor build per-task envs that carry no oracle, so they are refused, not skipped.
    """
    from scaldp.config_guided import BLOCK, ROUTED_TERRAIN_FAMILY, parse_guided_settings

    settings = parse_guided_settings(config)
    if settings is None or settings.routing is None:
        # The unified-student configs share this task and stay refused here, word for word.
        raise ValueError(
            f"unsupported TruDi task: {config.get('task_id')!r} trains a Base run only with "
            f"a routed {BLOCK} block"
        )
    if config.get("terrain_family") != ROUTED_TERRAIN_FAMILY:
        raise ValueError("task_id and terrain_family disagree")
    _validate_mixed_terrain(config, teacher_families=settings.routing.families)
    if (config.get("evaluation") or {}).get("conditions"):
        raise ValueError(
            "a routed run evaluates on its mixed grid; set evaluation.conditions to []"
        )
    if bool((config.get("monitor_current") or {}).get("enabled", False)):
        raise ValueError(
            "a routed run has no per-task monitor; set monitor_current.enabled to false"
        )


def _validate_mixed_terrain(
    config: dict[str, Any],
    *,
    teacher_families: tuple[str, ...] | None = None,
    require_families: bool = False,
) -> tuple[str, ...]:
    terrain = config.get("terrain")
    required = (
        "num_rows",
        "num_cols",
        "seed",
        "difficulty_range",
        "restrict_to_teacher_subterrains",
    )
    if not isinstance(terrain, dict) or any(key not in terrain for key in required):
        raise ValueError(f"a mixed run needs a terrain block with {list(required)}")
    raw_families = terrain.get("families")
    families: tuple[str, ...] | None = None
    if raw_families is not None:
        if not isinstance(raw_families, (list, tuple)) or any(
            not isinstance(name, str) for name in raw_families
        ):
            raise ValueError(
                "terrain.families must be a list of canonical terrain family names"
            )
        families = tuple(raw_families)
        if (
            not families
            or any(name not in CANONICAL_FAMILIES for name in families)
            or ordered_families(families) != families
        ):
            raise ValueError(
                f"terrain.families must be unique and in locked geometry order {list(CANONICAL_FAMILIES)}"
            )
        if len(families) < 2 and (config.get("recipe_parameters") or {}).get("scope") != "h1a":
            raise ValueError(
                "a mixed terrain recipe requires at least two terrain families"
            )
    if teacher_families is not None:
        teacher_families = tuple(teacher_families)
        if families is not None and families != teacher_families:
            raise ValueError(
                "terrain.families conflicts with guided_distillation.teacher.families"
            )
        families = families or teacher_families
    if require_families and families is None:
        raise ValueError("teacher-free mixed runs require terrain.families")

    for key, minimum in (("num_rows", 1), ("num_cols", 1), ("seed", 0)):
        value = terrain[key]
        if type(value) is not int or value < minimum:
            raise ValueError(f"terrain.{key} must be an integer >= {minimum}")
    if families is not None and terrain["num_cols"] < len(families):
        raise ValueError(
            "terrain.num_cols must provide at least one column per declared family"
        )
    difficulty = terrain["difficulty_range"]
    if (
        not isinstance(difficulty, (list, tuple))
        or len(difficulty) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in difficulty
        )
    ):
        raise ValueError("terrain.difficulty_range must contain two finite numbers")
    low, high = (float(value) for value in difficulty)
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(
            "terrain.difficulty_range must be an increasing range inside [0, 1]"
        )
    if type(terrain["restrict_to_teacher_subterrains"]) is not bool:
        raise ValueError("terrain.restrict_to_teacher_subterrains must be a boolean")
    lift = terrain.get("spawn_lift")
    if lift is not None and type(lift) is not bool:
        raise ValueError("terrain.spawn_lift must be a boolean")
    allocation = terrain.get("family_allocation", "proportional")
    if allocation not in FAMILY_ALLOCATIONS:
        raise ValueError(
            f"terrain.family_allocation must be one of {list(FAMILY_ALLOCATIONS)}, got {allocation!r}"
        )
    return families or ()


def _validate_teacher_free_mixed_depth(config: dict[str, Any]) -> None:
    from scaldp.config_guided import parse_guided_settings

    task_id = config.get("task_id")
    spec = get_task_spec(task_id)
    if spec.robot != "go2" or spec.family != "mixed" or spec.camera_shape is None:
        raise ValueError(f"{task_id!r} is not the registered mixed Go2 depth task")
    if config.get("terrain_family") != "mixed":
        raise ValueError("task_id and terrain_family disagree")
    if config.get("algorithm_profile") not in {
        "canonical_reverse_base",
        "gaussian_reverse_base",
    }:
        raise ValueError(
            "mixed Go2 depth geometry is admitted only for Base or Gaussian"
        )
    if (config.get("evaluation") or {}).get("conditions"):
        raise ValueError(
            "an explicit mixed depth run evaluates on its mixed grid; set evaluation.conditions to []"
        )

    settings = parse_guided_settings(config)
    _validate_mixed_terrain(config, require_families=True)
    if settings is not None:
        if settings.active:
            raise ValueError(
                "mixed Go2 depth geometry is teacher-free; active guided_distillation is unsupported"
            )
        if settings.routing is not None:
            raise ValueError(
                "teacher-free mixed depth requires terrain.families, not teacher routing"
            )
        if (
            settings.teacher_action_distance
            or settings.smoothing_rule is not None
            or settings.smoothing_std is not None
        ):
            raise ValueError(
                "mixed Go2 depth geometry cannot query or resolve a teacher when KD is inactive"
            )


def _validate_teacher_backed_mixed_depth(config: dict[str, Any]) -> None:
    """Admit an explicit geometry with a separate routed scan teacher input."""
    from scaldp.config_guided import parse_guided_settings

    if config.get("terrain_family") != "mixed":
        raise ValueError("task_id and terrain_family disagree")
    if config.get("algorithm_profile") not in {
        "canonical_reverse_base",
        "gaussian_reverse_base",
    }:
        raise ValueError("mixed Go2 depth is admitted only for Base or Gaussian")
    if config.get("action_matching") is not None:
        from scaldp.config_guided import parse_depth_am_teacher_settings

        if config.get("guided_distillation") is not None:
            raise ValueError(
                "depth action matching cannot also enable guided_distillation"
            )
        settings = parse_depth_am_teacher_settings(config)
    else:
        settings = parse_guided_settings(config)
    if settings is None or settings.routing is None:
        raise ValueError(
            "scan_actor mixed depth requires an explicit routed PPO teacher"
        )
    _validate_mixed_terrain(
        config, teacher_families=settings.routing.families, require_families=True
    )
    if (config.get("evaluation") or {}).get("conditions"):
        raise ValueError(
            "a routed run evaluates on its mixed grid; set evaluation.conditions to []"
        )


def _validate_h1a_depth(config: dict[str, Any]) -> None:
    parameters = config["recipe_parameters"]
    family = parameters.get("family")
    expected_task = (
        "Unitree-Go2-Stairs-G1Cmd-Depth" if family == "stairs"
        else "Unitree-Go2-Rough-G1Cmd-Depth"
    )
    if family not in CANONICAL_FAMILIES or config.get("task_id") != expected_task:
        raise ValueError("H1a requires the existing stairs task or explicit filtered depth factory")
    if config.get("terrain_family") != get_task_spec(expected_task).family:
        raise ValueError("H1a task_id and terrain_family disagree")
    if _validate_mixed_terrain(config, require_families=True) != (family,):
        raise ValueError("H1a terrain must contain exactly its declared family")
    if (config.get("evaluation") or {}).get("conditions"):
        raise ValueError("H1a uses managed family evaluation; native conditions must be empty")
    from scaldp.config_guided import parse_guided_settings, parse_depth_am_teacher_settings

    mode = parameters.get("guidance")
    if mode == "zero":
        if config.get("guided_distillation") or config.get("action_matching"):
            raise ValueError("H1a zero baseline must be teacher-free")
    elif mode in {"kd", "am"}:
        settings = (parse_guided_settings(config) if mode == "kd"
                    else parse_depth_am_teacher_settings(config))
        if (
            config.get("contract", {}).get("teacher_kind") not in {"scan_actor", "fwdscan_actor"}
            or settings is None or settings.routing is None
            or settings.routing.families != (family,)
        ):
            raise ValueError("H1a must route only its family's scan expert")
    else:
        raise ValueError("H1a guidance must be zero, kd or am")


def validate_config(config: dict[str, Any]) -> None:
    task_id = config.get("task_id")
    spec = (
        get_task_spec(task_id)
        if isinstance(task_id, str) and task_id in TASK_SPECS
        else None
    )
    if spec is not None and spec.camera_shape is not None:
        if bool(config.get("training", {}).get("diagnostic_value_heads", False)):
            raise ValueError("depth tasks do not support diagnostic_value_heads")
        if bool((config.get("monitor_current") or {}).get("enabled", False)):
            raise ValueError("depth tasks do not support monitor_current")
    h1a = (config.get("recipe_parameters") or {}).get("scope") == "h1a"
    if h1a:
        _validate_h1a_depth(config)
    elif task_id in ROUTED_MIXED_TASKS:
        _validate_routed_mixed_task(config)
    elif task_id in EXPLICIT_MIXED_TASKS:
        if (config.get("contract") or {}).get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
            _validate_teacher_backed_mixed_depth(config)
        else:
            _validate_teacher_free_mixed_depth(config)
    elif task_id not in TASKS:
        raise ValueError(f"unsupported TruDi task: {task_id!r}")
    elif config.get("terrain_family") != TASKS[task_id]:
        raise ValueError("task_id and terrain_family disagree")
    if not h1a and task_id not in (*ROUTED_MIXED_TASKS, *EXPLICIT_MIXED_TASKS):
        if "families" in (config.get("terrain") or {}):
            raise ValueError(
                "terrain.families is supported only by admitted mixed run tasks"
            )
        lift = (config.get("terrain") or {}).get("spawn_lift")
        if lift is not None and (type(lift) is not bool or TASKS[task_id] != "waves"):
            raise ValueError(
                "terrain.spawn_lift is a boolean opt-in for waves-family training "
                f"tasks; {task_id} trains {TASKS[task_id]!r}"
            )
    # A gridless task (Ant-Flat) has no terrain grid and no families, so every
    # bridged/stratified G1 evaluation condition is unrunnable on it. shared.yaml
    # ships a conditions list, so an overlay that merely OMITS the key would
    # silently inherit the G1 set -- refuse that instead of training without the
    # measurement the config claims. The explicit empty list is the opt-out.
    if not get_task_spec(task_id).has_terrain_grid:
        conditions = (config.get("evaluation") or {}).get("conditions")
        if conditions:
            raise ValueError(
                f"{task_id} has no terrain grid or families, so the G1-only "
                f"evaluation conditions {list(conditions)} cannot run on it; "
                "set evaluation.conditions to []"
            )
    _validate_shared_blocks(config)
    validate_monitor_current(config.get("monitor_current"))
    from scaldp.rewards.specs import validate_reward_routes

    validate_reward_routes(config)
    # Candidate A (H-E21): a malformed guided_distillation block dies at config time.
    from scaldp.config_guided import parse_guided_settings

    parse_guided_settings(config)

    # privfb (PF1): the optional top-level observations/teacher blocks; see
    # _validate_observation_blocks for the absent-blocks contract.
    _validate_observation_blocks(config)


def load_student_config(
    path: str | Path, shared: str | Path | None = None
) -> dict[str, Any]:
    """Load the unified student's config: the shared campaign block plus its own overlay."""
    path = Path(path)
    shared_path = Path(shared) if shared else path.with_name("shared.yaml")
    with shared_path.open(encoding="utf-8") as stream:
        base = yaml.safe_load(stream) or {}
    with path.open(encoding="utf-8") as stream:
        overlay = yaml.safe_load(stream) or {}
    config = _merge(base, overlay)
    validate_student_config(config)
    return config


def validate_student_config(config: dict[str, Any]) -> None:
    """Validate the unified student's config.

    Separate from :func:`validate_config` on purpose: that one requires
    ``task_id in TASKS``, which is the per-family SPECIALIST axis. The student trains on
    the unfiltered mixed grid, which is deliberately not a campaign task.
    """
    from scaldp.envs.mixed_recipe import MIXED_FAMILY_TASK_ID

    task_id = config.get("task_id")
    if task_id != MIXED_FAMILY_TASK_ID:
        raise ValueError(
            f"the unified student trains on {MIXED_FAMILY_TASK_ID!r} (the unfiltered "
            f"mixed grid), not {task_id!r}"
        )
    if config.get("algorithm_profile") != "retained_multiteacher_candidate":
        raise ValueError(
            "the retained student candidate must select its explicit legacy profile"
        )
    if float(config.get("aux_loss_mult", 0.0)) != 0.1:
        raise ValueError("the retained student candidate requires aux_loss_mult 0.1")
    diffusion = config.get("diffusion") or {}
    if diffusion.get("candidate_graph") != "legacy_pre_canonical":
        raise ValueError(
            "the retained student candidate requires its legacy graph profile"
        )
    if (
        int(diffusion.get("steps", 0)) != 8
        or not diffusion.get("learn_backward")
        or not diffusion.get("learn_dt")
    ):
        raise ValueError(
            "the retained student candidate requires learned per-step legacy diffusion"
        )
    if diffusion.get("dt_base") is not None or diffusion.get("dt_factors") is not None:
        raise ValueError(
            "the retained student candidate must not resolve Base dt factors"
        )
    if abs(float(diffusion.get("friction", 0.0)) - 0.6931471805599453) > 1e-12:
        raise ValueError(
            "the retained student candidate requires effective friction 0.6931471805599453"
        )
    if (
        not diffusion.get("learn_friction")
        or float(diffusion.get("entropy_start", 0.0)) != 1.0
    ):
        raise ValueError(
            "the retained student candidate requires legacy friction and entropy settings"
        )
    routing_mode = config.get("routing_mode")
    if routing_mode != "oracle":
        # D10 is answered: oracle. `learned` is a valid CHECKPOINT metadata value, but no
        # trainer produces it, and .agent/references/trudi.md gates the swap on 95%
        # held-out router accuracy that nothing measures yet.
        raise ValueError(
            f"routing_mode is {routing_mode!r}; D10 is answered as 'oracle' and no "
            "learned-router trainer exists (the 95% held-out gate is unmeasured)"
        )
    _validate_shared_blocks(config)
    if "rewards" in config:
        # W3d scoped lift (Chris, 2026-09-15): the student env builders now apply the tanh
        # action-rate route, so `action_rate_space` is no longer a silent no-op here. Every
        # other key still refuses, with the key named -- `validate_reward_routes` owns the
        # route vocabulary and the valid space values for both student lanes.
        from scaldp.rewards.specs import validate_reward_routes

        validate_reward_routes(config)

    terrain = config.get("terrain")
    if not isinstance(terrain, dict):
        raise ValueError(
            "the student config needs a `terrain` block for the oracle grid"
        )
    if "spawn_lift" in terrain:
        raise ValueError(
            "terrain.spawn_lift is not supported by the retained student lane"
        )
    families = tuple(
        (config.get("student") or {}).get("families") or CANONICAL_FAMILIES
    )
    for key in ("num_rows", "num_cols"):
        if int(terrain[key]) <= 0:
            raise ValueError(f"terrain.{key} must be positive")
    if int(terrain["num_cols"]) < len(families):
        raise ValueError(
            f"terrain.num_cols {terrain['num_cols']} cannot serve {len(families)} families"
        )
    low, high = (float(value) for value in terrain["difficulty_range"])
    if not (0.0 <= low < high <= 1.0):
        raise ValueError("terrain.difficulty_range must be increasing within [0, 1]")
    # privfb (PF3): the unified student accepts the same optional
    # observations/teacher blocks as the campaign path.
    _validate_observation_blocks(config)


def load_artifact_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifacts(manifest_path: str | Path, repo_root: str | Path) -> list[Path]:
    manifest = load_artifact_manifest(manifest_path)
    root = Path(repo_root) / manifest["artifact_root"]
    verified: list[Path] = []
    for section in ("archives", "teachers", "references"):
        for entry in manifest[section].values():
            path = root / entry["path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256(path)
            if actual != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {path}: {actual}")
            verified.append(path)
    return verified


def _validate_observation_blocks(config: dict[str, Any]) -> None:
    """privfb (PF1/PF3): validate the optional observations/teacher blocks.

    Absent in every pre-privfb config: parse_observation_block returns None and
    nothing below reads these keys, so the resolved config gains no key and run
    identity is unchanged. A scalar `teacher` is the pre-existing campaign
    selector (configs/campaigns/*.yaml), so only a mapping-valued `teacher`
    counts as the privfb block. Present: the block is parsed and validated here
    so a typo dies at config time; later stages re-parse the same mapping.
    Shared by the campaign and the unified-student validators.
    """
    if "observations" in config or isinstance(config.get("teacher"), dict):
        from scaldp.observations.specs import parse_observation_block

        control_hz = (config.get("contract") or {}).get("control_frequency_hz")
        if type(control_hz) is not int or control_hz < 1:
            raise ValueError(
                "observations requires an integer contract.control_frequency_hz"
            )
        parse_observation_block(config, control_hz=control_hz)
