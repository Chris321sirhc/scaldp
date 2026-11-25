"""Additive full-trial identities and finite metric comparison rules.

No legacy condition fingerprint is imported or modified here. The new identity keeps
the facts beside its digest so callers can explain a refusal without trusting hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from .interfaces import ResolvedTrial
from .metrics import REGISTRY

RULES: dict[str, dict[str, Any]] = {
    "same_condition_policy_v1": {
        "axis": "policy",
        "allowed_differences": (
            "policy.identity",
            "policy.sampler",
            "seeds.declared.actor",
        ),
        "intent": "policy weights/class/variant/sampler and actor RNG within one declared compatible input profile",
    },
    "scan_depth_native_v1": {
        "axis": "perception",
        "allowed_differences": (
            "observation",
            "policy.identity",
            "policy.observation_profile",
            "seeds.declared.sensor",
        ),
        "intent": "policy identity and complete observation/sensor profile facts",
    },
    "environment_response_v1": {
        "axis": "terrain",
        "allowed_differences": (
            "world.scene.terrain",
            "protocol.id",
            "protocol.row",
            "protocol.condition",
            "protocol.exposure",
        ),
        "intent": "declared terrain/family/allocation and native/subset/mixed exposure",
    },
    "inter_robot_command_v1": {
        "axis": "robot",
        "allowed_differences": (
            "world.scene.entities.robot",
            "world.rewards",
            "world.events.reset_base.fields.params.pose_range",
            "action",
            "observation",
            "policy.identity",
            "policy.observation_profile",
        ),
        "intent": "robot-specific asset/action/reset/sensors/native reward under common absolute physical terrain and command semantics",
    },
}


def _jsonable(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if dataclasses.is_dataclass(value):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if hasattr(value, "__fspath__"):
        return str(value)
    raise TypeError(f"identity contains non-serializable {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def build_trial_identity(resolved_trial: ResolvedTrial) -> dict[str, Any]:
    """Build full identity from the reviewed EF1 facts and batch plan."""
    trial = resolved_trial
    c, p = trial.cell.condition, trial.policy
    identity: dict[str, Any] = {
        "schema": "eval-trial-identity/v1",
        "cell": {
            "id": trial.cell.id,
            "suite_id": trial.cell.suite_id,
            "spec_id": trial.cell.spec_id,
        },
        "policy": {
            "id": trial.cell.policy.id,
            "loader": trial.cell.policy.loader,
            "checkpoint": {
                "path": str(trial.cell.policy.checkpoint.path),
                "sha256": trial.cell.policy.checkpoint.sha256,
            },
            "identity": {
                "robot": p.robot,
                "architecture": p.architecture,
                "normalizer": p.normalizer,
                "training_task_id": p.training_task_id,
                "provenance": p.provenance,
                "required_actor_capabilities": p.required_capabilities,
            },
            "sampler": p.sampler,
            "observation_profile": p.observation_profile,
        },
        "world": trial.world,
        "observation": trial.observation,
        "action": trial.action,
        "protocol": {
            "id": c.protocol,
            "condition": c.id,
            "row": trial.cell.row,
            "inclusion": "all_episodes",
            "aggregation": "episode_mean; equal_declared_row_weights",
            "row_weight": trial.cell.weight,
            "episodes": trial.cell.episodes,
            "horizon_steps": c.horizon_steps,
            "control_hz": c.control_hz,
            "metrics": c.metrics,
            "scoring_reward": c.scoring_reward,
            "exposure": {"protocol": c.protocol, "row": trial.cell.row},
        },
        "seeds": {
            "declared": c.seeds,
            "batches": [
                {
                    "batch_index": b.batch_index,
                    "start_trial_id": b.start_trial_id,
                    "num_envs": b.num_envs,
                    "env_seed": b.env_seed,
                    "actor_seed": b.actor_seed,
                }
                for b in trial.batches
            ],
            "env_rng": "shared terrain/command/sensor native RNG",
            "batch_convention": "(declared role seed + batch_index) mod 2**32",
        },
        "runtime": {
            "parent_commit": trial.pins.parent_commit,
            "env_commit": trial.pins.env_commit,
            "image_digest": trial.pins.image_digest,
            "device": trial.runtime_options.device,
        },
        "metric_capabilities": trial.capabilities,
        "provenance": trial.provenance,
    }
    normalized = _jsonable(identity)
    normalized["identity_sha256"] = hashlib.sha256(
        canonical_json(normalized).encode()
    ).hexdigest()
    return normalized


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    if value is _MISSING:
        result[prefix] = _MISSING
    elif isinstance(value, Mapping):
        if prefix:
            result[prefix] = _jsonable(value)
        if not value:
            result[prefix] = {}
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(child, path))
    elif isinstance(value, (list, tuple)):
        # Keep arrays as a single fact: order is part of joint/sensor/terrain identity.
        result[prefix] = _jsonable(value)
    else:
        result[prefix] = _jsonable(value)
    return result


def _is_allowed(path: str, allowed: Sequence[str]) -> bool:
    return any(path == item or path.startswith(item + ".") for item in allowed)


def _path_allowed(rule: str, path: str) -> bool:
    if rule == "scan_depth_native_v1" and path.startswith("observation."):
        # The named scan/depth intervention permits the complete declared
        # observation recipe to differ. Keep every group and manager fact in the
        # identity; the rule-level profile check below limits this allowance to
        # the exact scan/depth pair and same-profile comparisons still compare all
        # observation paths.
        return True
    if rule == "environment_response_v1" and path == "protocol.id":
        return True
    return _is_allowed(path, RULES[rule]["allowed_differences"])


def _required_paths(rule: str, metric: str) -> tuple[str, ...]:
    if metric not in REGISTRY:
        raise ValueError(f"unsupported metric ID: {metric}")
    if rule == "inter_robot_command_v1" and metric == "task_return_v1":
        return ("__never_rank_native_return__",)
    return REGISTRY[metric].comparison_fields


def _fact_map(identity: Mapping[str, Any]) -> dict[str, Any]:
    # Namespaces are explicit so same-valued hashes never conceal missing source facts.
    return _flatten(
        {
            k: identity.get(k, _MISSING)
            for k in (
                "world",
                "observation",
                "action",
                "protocol",
                "policy",
                "seeds",
                "runtime",
                "metric_capabilities",
                "provenance",
            )
        }
    )


_COMMON_REQUIRED_FACTS = (
    "world.scene.terrain",
    "world.scene.entities.robot",
    "world.events.reset_base",
    "world.commands",
    "world.terminations",
    "world.episode_length_s",
    "world.sim",
    "world.decimation",
    "protocol.id",
    "protocol.condition",
    "protocol.row",
    "protocol.inclusion",
    "protocol.aggregation",
    "protocol.row_weight",
    "protocol.episodes",
    "protocol.horizon_steps",
    "protocol.control_hz",
    "protocol.metrics",
    "protocol.scoring_reward",
    "protocol.exposure",
    "protocol.exposure.protocol",
    "protocol.exposure.row",
    "runtime.parent_commit",
    "runtime.env_commit",
    "runtime.image_digest",
    "runtime.device",
    "seeds.declared.terrain",
    "seeds.declared.command",
    "seeds.declared.sensor",
    "seeds.declared.actor",
    "seeds.env_rng",
    "seeds.batch_convention",
)
_BATCH_FIELDS = ("batch_index", "start_trial_id", "num_envs", "env_seed", "actor_seed")


def _mandatory_fact_issues(
    identity: Mapping[str, Any], facts: Mapping[str, Any], side: int, metric: str
) -> list[dict[str, Any]]:
    """Require the EF1 identity schema even when both compared records omit a fact.

    This checks path presence, not leaf non-nullness: a serialized ``None`` from a
    native config is a known declared value. Empty ``world.commands`` is also known
    and distinguishes command-less Ant from an omitted command fact.
    """
    issues: list[dict[str, Any]] = []
    if identity.get("schema") != "eval-trial-identity/v1":
        issues.append(
            {"field": "schema", "side": side, "reason": "required_schema_unknown"}
        )
    paths = list(_COMMON_REQUIRED_FACTS)
    if metric == "task_return_v1":
        paths.append("world.rewards")
    for path in paths:
        value = facts.get(path, _MISSING)
        if value is _MISSING:
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )
        elif path == "world.commands" and not isinstance(value, Mapping):
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )
        elif path in {
            "world.events.reset_base",
            "world.terminations",
            "world.scene.entities.robot",
        } and not isinstance(value, Mapping):
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )
        elif (
            path
            in {
                "world.events.reset_base",
                "world.terminations",
                "world.scene.entities.robot",
            }
            and not value
        ):
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )
        elif path == "world.sim" and (value is None or value == {} or value == []):
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )
        elif path.startswith("runtime.") and (value is None or value == ""):
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )
        elif (
            path.startswith("protocol.")
            and path not in {"protocol.row", "protocol.exposure.row"}
            and (value is None or value == {} or value == [])
        ):
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )
        elif (
            path.startswith("seeds.")
            and path not in {"seeds.batches"}
            and (value is None or value == "")
        ):
            issues.append(
                {"field": path, "side": side, "reason": "required_field_unknown"}
            )

    batches = (
        identity.get("seeds", {}).get("batches")
        if isinstance(identity.get("seeds"), Mapping)
        else None
    )
    if not isinstance(batches, (list, tuple)) or not batches:
        issues.append(
            {
                "field": "seeds.batches",
                "side": side,
                "reason": "required_batch_partition_unknown",
            }
        )
    else:
        for index, batch in enumerate(batches):
            for field in _BATCH_FIELDS:
                if (
                    not isinstance(batch, Mapping)
                    or field not in batch
                    or batch[field] is None
                ):
                    issues.append(
                        {
                            "field": f"seeds.batches[{index}].{field}",
                            "side": side,
                            "reason": "required_batch_fact_unknown",
                        }
                    )
    return issues


def _batch_signature(
    identity: Mapping[str, Any], *, allow_actor_seed_change: bool
) -> list[dict[str, Any]] | None:
    seeds = identity.get("seeds")
    batches = seeds.get("batches") if isinstance(seeds, Mapping) else None
    if not isinstance(batches, (list, tuple)) or not batches:
        return None
    result = []
    for batch in batches:
        if not isinstance(batch, Mapping) or any(
            field not in batch for field in _BATCH_FIELDS
        ):
            return None
        result.append(
            {
                field: batch[field]
                for field in _BATCH_FIELDS
                if not (allow_actor_seed_change and field == "actor_seed")
            }
        )
    return result


def compare_trials(
    rule: str,
    trials: Sequence[Mapping[str, Any] | ResolvedTrial],
    metrics: Sequence[str],
) -> dict[str, Any]:
    """Compare exactly two full trial identities, reporting metric-local refusal facts."""
    if rule not in RULES:
        raise ValueError(f"unsupported comparison rule: {rule}")
    if len(trials) != 2:
        raise ValueError("comparison requires exactly two trial identities")
    identities = [
        build_trial_identity(t) if isinstance(t, ResolvedTrial) else _jsonable(t)
        for t in trials
    ]
    left, right = identities
    if left.get("identity_sha256") == right.get("identity_sha256") and not left.get(
        "identity_sha256"
    ):
        # Caller supplied identities may omit the digest; full facts remain authoritative.
        pass
    maps = [_fact_map(x) for x in identities]
    result: dict[str, Any] = {
        "schema": "eval-comparison-eligibility/v1",
        "rule": rule,
        "axis": RULES[rule]["axis"],
        "allowed_differences": list(RULES[rule]["allowed_differences"]),
        "input_identity_sha256": [x.get("identity_sha256") for x in identities],
        "metrics": {},
    }
    for metric in metrics:
        required = _required_paths(rule, metric)
        mismatches: list[dict[str, Any]] = []
        unknowns: list[dict[str, Any]] = []
        for side, identity in enumerate(identities):
            unknowns.extend(_mandatory_fact_issues(identity, maps[side], side, metric))
        for index, identity in enumerate(identities):
            capabilities = identity.get("metric_capabilities", _MISSING)
            if capabilities is _MISSING or not isinstance(capabilities, (list, tuple)):
                unknowns.append(
                    {
                        "field": "metric_capabilities",
                        "side": index,
                        "reason": "required_field_unknown",
                    }
                )
            else:
                missing = sorted(set(REGISTRY[metric].capabilities) - set(capabilities))
                if missing:
                    unknowns.append(
                        {
                            "field": "metric_capabilities",
                            "side": index,
                            "missing": missing,
                            "reason": "metric_capability_unavailable",
                        }
                    )
        for section in (
            "world",
            "action",
            "protocol",
            "runtime",
            "observation",
            "policy",
        ):
            if not isinstance(identities[0].get(section), Mapping) or not identities[
                0
            ].get(section):
                unknowns.append(
                    {"field": section, "side": 0, "reason": "required_section_unknown"}
                )
            if not isinstance(identities[1].get(section), Mapping) or not identities[
                1
            ].get(section):
                unknowns.append(
                    {"field": section, "side": 1, "reason": "required_section_unknown"}
                )
        if rule == "scan_depth_native_v1":
            for side, identity in enumerate(identities):
                observation = identity.get("observation")
                if isinstance(observation, Mapping):
                    for field in (
                        "profile",
                        "schema_version",
                        "groups",
                        "manager",
                        "sensors",
                    ):
                        if (
                            field not in observation
                            or observation[field] is None
                            or observation[field] == {}
                            or observation[field] == []
                        ):
                            unknowns.append(
                                {
                                    "field": f"observation.{field}",
                                    "side": side,
                                    "reason": "required_field_unknown",
                                }
                            )
        for path in required:
            if path.startswith("__"):
                mismatches.append(
                    {
                        "field": path,
                        "left": "native_robot_return",
                        "right": "native_robot_return",
                        "reason": "cross_robot_native_return_not_rankable",
                    }
                )
                continue
            if path in ("world", "world_without_reward", "protocol"):
                continue  # compared recursively below with rule-specific field exceptions
            # Comparison field names are semantic selectors into the complete facts.
            aliases = {
                "world.terminations": "world.terminations",
                "world.reward": "world.rewards",
                "world.episode_length_s": "world.episode_length_s",
                "world.control_hz": "protocol.control_hz",
                "protocol.aggregation": "protocol.aggregation",
                "protocol.inclusion": "protocol.inclusion",
                "world.scene.terrain": "world.scene.terrain",
                "fall_predicate": "world.terminations.fell_over",
            }
            key = aliases.get(path, path)
            a, b = maps[0].get(key, _MISSING), maps[1].get(key, _MISSING)
            if _path_allowed(rule, key):
                # The named rule permits this finite field; preserve the differing values in output.
                if a is _MISSING or b is _MISSING or a is None or b is None:
                    unknowns.append(
                        {"field": key, "reason": "allowed_difference_value_unknown"}
                    )
                continue
            if a is _MISSING or b is _MISSING:
                unknowns.append(
                    {
                        "field": key,
                        "left": None if a is _MISSING else a,
                        "right": None if b is _MISSING else b,
                        "reason": "required_field_unknown",
                    }
                )
            elif a != b:
                mismatches.append(
                    {
                        "field": key,
                        "left": a,
                        "right": b,
                        "reason": "required_field_mismatch",
                    }
                )
        # Compare selected facts at field granularity. Return requires the entire
        # external world; physical metrics require only their stated world facts.
        # This lets an unknown reward block return while known tracking remains usable.
        for path in required:
            if path.startswith("__"):
                continue
            if path == "world":
                for world_path, a, b in _section_pairs(maps[0], maps[1], "world"):
                    if _path_allowed(rule, world_path):
                        continue
                    _append_field_issue(world_path, a, b, mismatches, unknowns)
                # The section may be present but empty on both sides; it proves no match.
                if not any(key.startswith("world.") for key in maps[0]) or not any(
                    key.startswith("world.") for key in maps[1]
                ):
                    unknowns.append(
                        {"field": "world", "reason": "required_section_empty"}
                    )
                continue
            if path == "world_without_reward":
                for world_path, a, b in _section_pairs(maps[0], maps[1], "world"):
                    if (
                        world_path == "world.rewards"
                        or world_path.startswith("world.rewards.")
                        or _path_allowed(rule, world_path)
                    ):
                        continue
                    _append_field_issue(world_path, a, b, mismatches, unknowns)
                if not any(key.startswith("world.") for key in maps[0]) or not any(
                    key.startswith("world.") for key in maps[1]
                ):
                    unknowns.append(
                        {"field": "world", "reason": "required_section_empty"}
                    )
                continue
            if path == "protocol":
                for protocol_path, a, b in _section_pairs(maps[0], maps[1], "protocol"):
                    if _path_allowed(rule, protocol_path):
                        continue
                    if (
                        protocol_path in ("protocol.row", "protocol.exposure.row")
                        and a is None
                        and b is None
                    ):
                        continue
                    _append_field_issue(
                        protocol_path, a, b, mismatches, unknowns, required_value=True
                    )
                if not any(key.startswith("protocol.") for key in maps[0]) or not any(
                    key.startswith("protocol.") for key in maps[1]
                ):
                    unknowns.append(
                        {"field": "protocol", "reason": "required_section_empty"}
                    )
                continue
            key = path
            if key == "fall_predicate":
                key = "world.terminations.fell_over"
            if _path_allowed(rule, key):
                continue
            _append_field_issue(
                key,
                maps[0].get(key, _MISSING),
                maps[1].get(key, _MISSING),
                mismatches,
                unknowns,
                required_value=key != "world.commands",
            )
        if rule == "scan_depth_native_v1":
            profiles = [
                identity.get("policy", {}).get("observation_profile")
                if isinstance(identity.get("policy"), Mapping)
                else None
                for identity in identities
            ]
            if any(profile is None for profile in profiles):
                unknowns.append(
                    {
                        "field": "policy.observation_profile",
                        "reason": "required_field_unknown",
                    }
                )
            elif set(profiles) == {"scan", "depth"}:
                # This named perception intervention permits complete declared
                # observation recipes to differ; identities retain both in full.
                pass
            elif profiles[0] == profiles[1]:
                for observation_path, a, b in _section_pairs(
                    maps[0], maps[1], "observation"
                ):
                    _append_field_issue(observation_path, a, b, mismatches, unknowns)
            else:
                mismatches.append(
                    {
                        "field": "policy.observation_profile",
                        "left": profiles[0],
                        "right": profiles[1],
                        "reason": "unsupported_perception_profile_pair",
                    }
                )
        # Rule-level invariants cannot be evaded by a metric's narrower selector.
        left_batches = _batch_signature(
            identities[0], allow_actor_seed_change=rule == "same_condition_policy_v1"
        )
        right_batches = _batch_signature(
            identities[1], allow_actor_seed_change=rule == "same_condition_policy_v1"
        )
        if left_batches is None or right_batches is None:
            unknowns.append(
                {"field": "seeds.batches", "reason": "required_batch_partition_unknown"}
            )
        elif left_batches != right_batches:
            mismatches.append(
                {
                    "field": "seeds.batches",
                    "left": left_batches,
                    "right": right_batches,
                    "reason": "required_batch_partition_mismatch",
                }
            )
        invariants = _rule_invariants(rule, maps[0], maps[1])
        for issue in invariants:
            (unknowns if issue["reason"].endswith("unknown") else mismatches).append(
                issue
            )
        unique_mismatch = _unique(mismatches)
        unique_unknown = _unique(unknowns)
        result["metrics"][metric] = {
            "eligible": not unique_mismatch and not unique_unknown,
            "required_fields": list(required),
            "mismatches": unique_mismatch,
            "unknowns": unique_unknown,
            "reason": None
            if not unique_mismatch and not unique_unknown
            else "required_identity_fields_differ_or_unknown",
        }
    return result


_MISSING = object()


def _unique(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, result = set(), []
    for item in items:
        key = canonical_json(item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _section_pairs(left: Mapping[str, Any], right: Mapping[str, Any], section: str):
    a, b = (
        {k: v for k, v in side.items() if k == section or k.startswith(section + ".")}
        for side in (left, right)
    )
    for path in sorted(set(a) | set(b)):
        if any(other.startswith(path + ".") for other in set(a) | set(b)):
            continue
        yield path, a.get(path, _MISSING), b.get(path, _MISSING)


def _append_field_issue(
    path: str,
    a: Any,
    b: Any,
    mismatches: list[dict[str, Any]],
    unknowns: list[dict[str, Any]],
    *,
    required_value: bool = False,
) -> None:
    def empty(value: Any) -> bool:
        return (
            value is None
            or isinstance(value, (Mapping, list, tuple))
            and len(value) == 0
        )

    if a is _MISSING or b is _MISSING or required_value and (empty(a) or empty(b)):
        unknowns.append(
            {
                "field": path,
                "left": None if a is _MISSING else a,
                "right": None if b is _MISSING else b,
                "reason": "required_field_unknown",
            }
        )
    elif a != b:
        mismatches.append(
            {"field": path, "left": a, "right": b, "reason": "required_field_mismatch"}
        )


def _rule_invariants(
    rule: str, left: Mapping[str, Any], right: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Exact safety invariants for each named finite rule."""
    checks: list[str]
    if rule == "same_condition_policy_v1":
        checks = (
            "action",
            "observation",
            "protocol.condition",
            "protocol.row",
            "protocol.metrics",
            "policy.observation_profile",
            "seeds.declared.terrain",
            "seeds.declared.command",
            "seeds.declared.sensor",
        )
    elif rule == "scan_depth_native_v1":
        checks = (
            "action",
            "protocol.condition",
            "protocol.row",
            "protocol.metrics",
            "protocol.scoring_reward",
            "policy.sampler",
            "seeds.declared.terrain",
            "seeds.declared.command",
            "seeds.declared.actor",
        )
    elif rule == "environment_response_v1":
        checks = (
            "action",
            "observation",
            "policy",
            "protocol.metrics",
            "protocol.inclusion",
            "protocol.aggregation",
            "protocol.horizon_steps",
            "protocol.control_hz",
            "seeds.declared",
        )
    else:
        checks = (
            "world.commands",
            "world.sim",
            "world.decimation",
            "world.episode_length_s",
            "protocol.control_hz",
            "protocol.inclusion",
            "protocol.aggregation",
            "protocol.horizon_steps",
            "protocol.metrics",
            "seeds.declared",
        )
    result = []
    for path in checks:
        if rule == "inter_robot_command_v1" and _path_allowed(rule, path):
            continue
        if rule == "environment_response_v1" and _path_allowed(rule, path):
            continue
        a, b = left.get(path, _MISSING), right.get(path, _MISSING)
        if a is _MISSING or b is _MISSING:
            result.append({"field": path, "reason": "rule_invariant_unknown"})
        elif a != b:
            result.append(
                {
                    "field": path,
                    "left": a,
                    "right": b,
                    "reason": "rule_invariant_mismatch",
                }
            )
    return result
