"""Scope: Action-matching config, allowed task contracts and shaping digests; composes projection support and task declarations.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Config mappings, ordered teacher families and JSON-compatible shaping records.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from scaldp.config import load_config_sources
from scaldp.config_action_boxes import (
    action_box_config_root,
    resolve_action_box_reference,
)
from scaldp.tasks import ordered_families
from scaldp.rewards.specs import validate_reward_routes
from scaldp.tasks import TASK_SPECS, TaskSpec
from scaldp.actions.projection import (
    action_contract_digest,
    ACTION_DIM,
    DEFAULT_HUBER_DELTA,
    DEFAULT_LAMBDA,
    DEFAULT_DT,
    config_action_support,
)

ACTION_MATCHING_MODE = "action_matching"


ACTION_MATCHING_OBJECTIVE = "reward_shaped_action_matching"


@dataclass(frozen=True)
class ActionMatchingTaskContract:
    """One allowed action-matching task, with everything the G1 path hard-coded.

    This table IS the lock. A task that is not a key here is refused exactly as
    every non-G1 task always was; a key that is present pins its observation
    contract, control rate, dt and action-term name, so loosening a check for one
    task cannot loosen it for another. The rows are derived from the task registry
    (`scaldp/tasks.py`, `action_matching=True`), one row per such spec, with
    `dt = spec.step_dt` and `gridless = not spec.has_terrain_grid`; flagging a
    task there is the only edit adding one requires.
    """

    task_id: str
    actor_obs_dim: int
    critic_obs_dim: int
    action_dim: int
    control_frequency_hz: int
    dt: float
    action_term: str
    # True for a task with no procedural terrain grid and no teacher families
    # (Ant-Flat): one teacher routes everything, labels are constant, and the G1
    # terrain machinery (mixed grid, stairs slice, monitor, clips) is refused.
    gridless: bool


def _task_contract_from_spec(spec: TaskSpec) -> ActionMatchingTaskContract:
    return ActionMatchingTaskContract(
        task_id=spec.task_id,
        actor_obs_dim=spec.actor_obs_dim,
        critic_obs_dim=spec.critic_obs_dim,
        action_dim=spec.action_dim,
        control_frequency_hz=spec.control_frequency_hz,
        dt=spec.step_dt,
        action_term=spec.action_term,
        gridless=not spec.has_terrain_grid,
    )


def _finite_number(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def load_action_matching_config(
    path: str | Path, *, config_root=None
) -> dict[str, Any]:
    """Load shared defaults, source inheritance, and the action-matching leaf."""
    path = Path(path).resolve()
    config, overlay = load_config_sources(path)
    box_spec = (config.get("diffusion") or {}).get("action_bounds")
    if isinstance(box_spec, Mapping) and (
        "record" in box_spec or "sha256" in box_spec
    ):
        resolve_action_box_reference(
            config, config_root=action_box_config_root(path, config_root)
        )
    from scaldp.config import resolve_required_recipe_parameters

    resolve_required_recipe_parameters(config)
    config.setdefault("run_algorithm", "trudi-action-matching")
    from scaldp.config_logging import resolve_logging

    resolve_logging(config, overlay=overlay, config_root=config_root)

    def reject_nonfinite(value: Any, path_name: str = "config") -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                reject_nonfinite(child, f"{path_name}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                reject_nonfinite(child, f"{path_name}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{path_name} must be finite")

    reject_nonfinite(config)
    depth_am = config.get("task_id") in {
        "Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"
    }
    allowed_profiles = (
        {"canonical_reverse_base", "gaussian_reverse_base"}
        if depth_am
        else {"canonical_reverse_base"}
    )
    if config.get("algorithm_profile") not in allowed_profiles:
        raise ValueError("action-matching config must select canonical_reverse_base")
    if depth_am:
        from scaldp.config import validate_config

        validate_config(config)
    # W-0f 5.8 refused any bound but 1.0 here. Chris lifted that on 2026-08-27: the
    # student is the case where the bound is a hard expressivity ceiling, not a
    # discretionary widening. What replaces the refusal is validation -- the support
    # must resolve to a finite, positive-width 29-joint box -- plus the three
    # support-dependent operations taking it explicitly. `shaping_contract` records
    # the box, so a wider student can never be tabulated as a unit-box one.
    config_action_support(config)
    # W3d: the route is applied at every student env build, so its value is validated
    # here at load. An unvalidated typo would train unrouteated beside boxed comparators
    # that trained routed -- the unmatched reward contract W3d section 3 closes.
    validate_reward_routes(config)
    contract = config.get("contract") or {}
    task_id = config.get("task_id")
    task = ACTION_MATCHING_TASK_CONTRACTS.get(task_id)
    if task is None:
        raise ValueError(
            f"action-matching config task {task_id!r} is not in the per-task contract "
            f"table {sorted(ACTION_MATCHING_TASK_CONTRACTS)}"
        )
    if (
        contract.get("actor_observation_dim"),
        contract.get("critic_observation_dim"),
        contract.get("action_dim"),
    ) != (task.actor_obs_dim, task.critic_obs_dim, task.action_dim):
        raise ValueError(
            f"action-matching config requires the locked "
            f"{task.actor_obs_dim}/{task.critic_obs_dim}/{task.action_dim} contract for {task_id}"
        )
    action_cfg = config.get("action_matching") or {}
    if action_cfg.get("distance", "huber") != "huber":
        raise ValueError("only Huber action distance is implemented")
    if (
        action_cfg.get("projection", "clamp_raw_teacher_mean")
        != "clamp_raw_teacher_mean"
    ):
        raise ValueError(
            "action matching projection is locked to coordinatewise clamp of the raw teacher mean"
        )
    if (
        action_cfg.get("representation", "post_tanh_pre_action_scale")
        != "post_tanh_pre_action_scale"
    ):
        raise ValueError(
            "action matching representation is locked to post-tanh/pre-action-scale coordinates"
        )
    if action_cfg.get("lambda_schedule", "constant") != "constant":
        raise ValueError("action matching lambda schedule is locked to constant")
    delta = _finite_number(
        action_cfg.get("delta", DEFAULT_HUBER_DELTA), "action_matching.delta"
    )
    lambda_ = _finite_number(
        action_cfg.get("lambda", DEFAULT_LAMBDA), "action_matching.lambda"
    )
    dt = _finite_number(action_cfg.get("dt", DEFAULT_DT), "action_matching.dt")
    if delta <= 0.0:
        raise ValueError("action_matching.delta must be positive")
    if lambda_ < 0.0 or dt <= 0.0:
        raise ValueError("action_matching lambda must be non-negative and dt positive")
    if abs(dt - task.dt) > 1e-9:
        raise ValueError(f"action_matching.dt is locked to {task.dt!r} for {task_id}")
    families = tuple((config.get("student") or {}).get("families") or ())
    if ordered_families(families) != families:
        raise ValueError("action-matching family order must be canonical and explicit")
    if task.gridless and len(families) != 1:
        raise ValueError(
            f"a gridless action-matching task trains from exactly one teacher family, "
            f"got {list(families)}"
        )
    return config


def shaping_contract(
    config: Mapping[str, Any],
    *,
    action_contract: Mapping[str, Any],
    families: Sequence[str],
    teacher_hashes: Mapping[str, str],
) -> dict[str, Any]:
    """Return the semantic reward contract whose digest gates resume and loading."""
    action_cfg = config.get("action_matching") or {}
    delta = _finite_number(
        action_cfg.get("delta", DEFAULT_HUBER_DELTA), "action_matching.delta"
    )
    lambda_ = _finite_number(
        action_cfg.get("lambda", DEFAULT_LAMBDA), "action_matching.lambda"
    )
    dt = _finite_number(action_cfg.get("dt", DEFAULT_DT), "action_matching.dt")
    ordered = tuple(families)
    support = config_action_support(config)
    contract = {
        "representation": str(
            action_cfg.get("representation", "post_tanh_pre_action_scale")
        ),
        "projection": str(action_cfg.get("projection", "clamp_raw_teacher_mean")),
        "distance": {
            "name": str(action_cfg.get("distance", "huber")),
            "delta": delta,
            "normalizer": "huber(reference_coordinate_difference=2, delta=resolved_delta)",
            "reduction": "mean_over_action_coordinates",
        },
        "lambda": {
            "schedule": str(action_cfg.get("lambda_schedule", "constant")),
            "value": lambda_,
        },
        "dt": dt,
        "teacher_families": list(ordered),
        "teacher_hashes": {family: str(teacher_hashes[family]) for family in ordered},
        "action_scaling": copy.deepcopy(dict(action_contract)),
    }
    if support.is_identity:
        # Deliberately byte-identical to the pre-W-0g contract. The unit box IS the
        # semantics this dict already describes -- "reference_coordinate_difference=2"
        # is exactly its diameter -- so the ratified digest must not move. A run whose
        # reward semantics did not change must not get a new digest, or `6708830` and
        # every other s=1 checkpoint on disk stops resuming for no reason.
        return contract
    # Anything else is different reward semantics and says so. Version 2 carries the
    # box itself, not a summary of it: two different per-joint boxes must never share a
    # digest, and a wider student must never be tabulated on the unit-box axis.
    contract["shaping_contract_version"] = 2
    contract["action_support"] = {
        "source": "diffusion.action_bounds",
        "lower": list(support.lower),
        "upper": list(support.upper),
        "joint_order": list(support.joint_names)
        if support.joint_names is not None
        else None,
    }
    contract["projection"] = {
        "name": str(action_cfg.get("projection", "clamp_raw_teacher_mean")),
        "lower": list(support.lower),
        "upper": list(support.upper),
    }
    contract["distance"]["normalizer"] = {
        "name": "huber_at_per_joint_support_diameter",
        "reference_coordinate_difference": [
            2.0 * half_width for half_width in support.c
        ],
        "delta": delta,
    }
    return contract


def shaping_contract_digest(contract: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(contract), sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_shaping_contract(
    metadata: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    contract = metadata.get("shaping_contract")
    digest = metadata.get("shaping_contract_sha256")
    if not isinstance(contract, Mapping) or not isinstance(digest, str):
        raise ValueError(
            "action-matching checkpoint is missing its shaping contract digest"
        )
    if shaping_contract_digest(contract) != digest:
        raise ValueError("action-matching shaping contract digest is invalid")
    families = contract.get("teacher_families")
    hashes = contract.get("teacher_hashes")
    action_scaling = contract.get("action_scaling")
    if (
        not isinstance(families, list)
        or not isinstance(hashes, Mapping)
        or not isinstance(action_scaling, Mapping)
    ):
        raise ValueError("action-matching shaping contract is incomplete")
    if action_scaling.get("sha256") != action_contract_digest(action_scaling):
        raise ValueError("action-matching action scaling digest is invalid")
    action_dim = int((config.get("contract") or {}).get("action_dim", ACTION_DIM))
    if action_scaling.get("dimension") != action_dim:
        raise ValueError(
            f"action-matching action scaling dimension is not {action_dim}"
        )
    if not all(
        isinstance(action_scaling.get(key), list)
        and len(action_scaling[key]) == action_dim
        for key in ("scale", "offset", "joint_order")
    ):
        raise ValueError(
            f"action-matching action scaling vectors/order are not {action_dim}-D"
        )
    if (
        any(
            not isinstance(name, str) or not name
            for name in action_scaling["joint_order"]
        )
        or len(set(action_scaling["joint_order"])) != action_dim
    ):
        raise ValueError("action-matching action scaling joint order is invalid")
    if any(
        not math.isfinite(float(value))
        for key in ("scale", "offset")
        for value in action_scaling[key]
    ):
        raise ValueError("action-matching action scaling contains non-finite values")
    if any(float(value) == 0.0 for value in action_scaling["scale"]):
        raise ValueError("action-matching action scaling contains zero scale")
    expected = shaping_contract(
        config,
        action_contract=action_scaling,
        families=tuple(str(family) for family in families),
        teacher_hashes={str(key): str(value) for key, value in hashes.items()},
    )
    if expected != dict(contract):
        raise ValueError(
            "action-matching shaping contract disagrees with resolved config"
        )


def action_matching_task_contracts(tasks: Mapping[str, TaskSpec] = TASK_SPECS):
    """Derive the allowlist from the per-task ``action_matching`` flag.

    The flag is the single source (Chris, 2026-10-17): flagging a task in the
    registry must be the only edit a new action-matching task needs. The
    ``tasks`` parameter exists so tests can prove that on synthetic rows
    without touching the real registry.
    """
    return {
        spec.task_id: _task_contract_from_spec(spec)
        for spec in tasks.values()
        if spec.action_matching
    }


ACTION_MATCHING_TASK_CONTRACTS: dict[str, ActionMatchingTaskContract] = (
    action_matching_task_contracts()
)


__all__ = [
    "ActionMatchingTaskContract",
    "_task_contract_from_spec",
    "_finite_number",
    "action_matching_task_contracts",
    "load_action_matching_config",
    "shaping_contract",
    "shaping_contract_digest",
    "validate_shaping_contract",
    "ACTION_MATCHING_MODE",
    "ACTION_MATCHING_OBJECTIVE",
    "ACTION_MATCHING_TASK_CONTRACTS",
]


def validate_action_matching_actor_config(config):
    depth_am = config.get("task_id") in {
        "Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"
    }
    allowed_profiles = (
        {"canonical_reverse_base", "gaussian_reverse_base"}
        if depth_am
        else {"canonical_reverse_base"}
    )
    if config.get("algorithm_profile") not in allowed_profiles:
        raise ValueError("action matching requires canonical_reverse_base")
    # Second validation site, as before: a hand-built config dict cannot bypass the
    # loader. `support` is resolved here and checked against the Base actor
    # after construction, so the matching support and the actor's box cannot drift.
    support = config_action_support(config)
    action_cfg = config.get("action_matching") or {}
    if action_cfg.get("distance", "huber") != "huber":
        raise ValueError("only Huber action distance is implemented")
    if (
        action_cfg.get("projection", "clamp_raw_teacher_mean")
        != "clamp_raw_teacher_mean"
    ):
        raise ValueError("action matching projection is locked to coordinatewise clamp")
    if (
        action_cfg.get("representation", "post_tanh_pre_action_scale")
        != "post_tanh_pre_action_scale"
    ):
        raise ValueError(
            "action matching representation is locked to post-tanh/pre-action-scale"
        )
    if action_cfg.get("lambda_schedule", "constant") != "constant":
        raise ValueError("action matching lambda schedule is locked to constant")
    delta = _finite_number(
        action_cfg.get("delta", DEFAULT_HUBER_DELTA), "action_matching.delta"
    )
    lambda_ = _finite_number(
        action_cfg.get("lambda", DEFAULT_LAMBDA), "action_matching.lambda"
    )
    dt = _finite_number(action_cfg.get("dt", DEFAULT_DT), "action_matching.dt")
    if delta <= 0.0 or lambda_ < 0.0 or dt <= 0.0:
        raise ValueError(
            "action-matching delta/dt must be positive and lambda non-negative"
        )
    return support


# Preserve historical lookup paths for serialized classes and functions.
ActionMatchingTaskContract.__module__ = "scaldp.supervision.action_matching_config"
_task_contract_from_spec.__module__ = "scaldp.supervision.action_matching_config"
_finite_number.__module__ = "scaldp.supervision.action_matching_config"
load_action_matching_config.__module__ = "scaldp.supervision.action_matching_config"
shaping_contract.__module__ = "scaldp.supervision.action_matching_config"
shaping_contract_digest.__module__ = "scaldp.supervision.action_matching_config"
validate_shaping_contract.__module__ = "scaldp.supervision.action_matching_config"
validate_action_matching_actor_config.__module__ = (
    "scaldp.supervision.action_matching_config"
)
