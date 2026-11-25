"""Strict λ-sweep manifest validation and immutable package generation.

Campaign proposals live in YAML. This module resolves their per-cell data onto
the existing profile-aware config loader and emits files consumed by
``containers/kit/train.sbatch``. It does not own learner math or launch jobs.
Scope: Strict manifest validation, per-cell resolution through the existing
profile-aware config loader, and immutable package generation for
``containers/kit/train.sbatch``; the CLI subcommand is ``build-package``.
Non-goals: No learner math, no job launch, no W&B session, no simulator start;
the module only validates, resolves and writes files.
Shapes: Closed-schema YAML mappings in, YAML/JSON package files out; budget
arithmetic is num_envs x rollout_steps x updates on integers; no tensors.
Dtype/device: Pure Python Decimal/JSON/YAML data on host CPU; no device
selection and no tensor work.
RNG: No random draws; seeds and terrain seeds pass through as recorded integers.
Gradients: None; no training code is imported at module scope.
State identity: Packages are content-addressed and immutable - an existing
package with different contents is refused; manifests stay marked "proposed";
package ids hash the resolver's own bytes together with manifest, shared config,
intent and teacher digests.
Configuration: Closed manifest schema with arm/profile agreement, exact decimal
lambda grids, budget/checkpoint interval arithmetic and T-AM zero-control
aliasing; CLI_DESCRIPTION carries the historical parser description bytes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

from scaldp.runs.launch_base import (
    CANONICAL_PROFILE,
    GAUSSIAN_PROFILE,
    REPO_ROOT,
    load_profile_config,
)
from scaldp.tasks import get_task_spec
from scaldp.runs.naming import wandb_fields

MANIFEST_VERSION = 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_LAMBDA_RE = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")

_MANIFEST_KEYS = {
    "schema_version",
    "campaign",
    "status",
    "arm",
    "task_id",
    "base_config",
    "profile",
    "entry_point",
    "lambda",
    "seeds",
    "seed_status",
    "teacher_source",
    "budget",
    "checkpoint",
    "media",
    "eval_preflight",
    "zero_control",
}
_CAMPAIGN_KEYS = {"slug", "purpose", "run_algorithm", "group_profile", "group", "tag"}
_LAMBDA_KEYS = {"status", "config_path", "values"}
_TEACHER_KEYS = {
    "source",
    "path",
    "sha256",
    "observation_dim",
    "kind",
    "loaded_for_positive_lambda",
}
_BUDGET_KEYS = {
    "status",
    "num_envs",
    "rollout_steps",
    "updates",
    "target_transitions",
    "resolved_transitions",
}
_CHECKPOINT_KEYS = {"status", "every_updates", "final_update", "transition_interval"}
_MEDIA_KEYS = {"training_video", "evaluation_video", "video_every_n_evaluations"}
_ZERO_KEYS = {
    "control_campaign",
    "control_lambda",
    "control_manifest",
    "alias_only",
    "billable",
}


class ManifestError(ValueError):
    """A malformed or internally inconsistent sweep manifest."""


def _strict_mapping(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ManifestError(f"duplicate YAML key {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _strict_mapping
)


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ManifestError(f"cannot read YAML {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ManifestError(f"{path} must contain a mapping")
    return value


def _closed(mapping: Any, allowed: set[str], where: str) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        raise ManifestError(f"{where} must be a mapping")
    unknown = set(mapping) - allowed
    missing = allowed - set(mapping)
    if unknown:
        raise ManifestError(f"{where} has unknown keys: {sorted(unknown)}")
    if missing:
        raise ManifestError(f"{where} is missing keys: {sorted(missing)}")
    return mapping


def _nonempty_string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{where} must be a non-empty string")
    return value


def _positive_int(value: Any, where: str) -> int:
    if type(value) is not int or value <= 0:
        raise ManifestError(f"{where} must be a positive integer")
    return value


def _exact_lambda(value: Any, where: str) -> Decimal:
    if not isinstance(value, str) or not _LAMBDA_RE.fullmatch(value):
        raise ManifestError(f"{where} must be a non-negative plain decimal string")
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ManifestError(f"{where} is not a decimal") from exc
    if not number.is_finite() or number < 0 or not math.isfinite(float(number)):
        raise ManifestError(f"{where} must be finite and non-negative")
    return number


def validate_manifest(document: dict[str, Any]) -> dict[str, Any]:
    """Validate the closed manifest schema without coercing proposal values."""
    manifest = _closed(document, _MANIFEST_KEYS, "manifest")
    if (
        type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != MANIFEST_VERSION
    ):
        raise ManifestError(f"schema_version must be {MANIFEST_VERSION}")
    if manifest["status"] != "proposed":
        raise ManifestError(
            "sweep manifests must remain marked proposed until ratified"
        )

    campaign = _closed(manifest["campaign"], _CAMPAIGN_KEYS, "campaign")
    slug = _nonempty_string(campaign["slug"], "campaign.slug")
    if len(slug) > 55 or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+", slug
    ):
        raise ManifestError(
            "campaign.slug must be date-first, lowercase, and at most 55 characters"
        )
    _nonempty_string(campaign["purpose"], "campaign.purpose")
    if campaign["run_algorithm"] not in {"trudi-base", "trudi-action-matching"}:
        raise ManifestError(
            "campaign.run_algorithm must use a current run algorithm name"
        )
    if campaign["group_profile"] != "go2-depth":
        raise ManifestError("campaign.group_profile must be go2-depth")
    _nonempty_string(campaign["group"], "campaign.group")
    expected_group = wandb_fields(
        manifest["task_id"],
        algo=campaign["run_algorithm"],
        profile=campaign["group_profile"],
        group=None,
    )["group"]
    if campaign["group"] != expected_group:
        raise ManifestError("campaign.group must match the profile-derived task group")
    if campaign["tag"] != f"campaign:{slug}" or len(campaign["tag"]) > 64:
        raise ManifestError(
            "campaign.tag must be campaign:<slug> and fit the 64-character W&B limit"
        )

    arm = manifest["arm"]
    if arm not in {"trudi_kd", "gaussian_kd", "trudi_am", "gaussian_am"}:
        raise ManifestError("arm is not a supported guidance arm")
    profile = manifest["profile"]
    if profile not in {CANONICAL_PROFILE, GAUSSIAN_PROFILE}:
        raise ManifestError("profile is not a supported reverse profile")
    if arm.startswith("gaussian") != (profile == GAUSSIAN_PROFILE):
        raise ManifestError("arm and profile disagree")
    _nonempty_string(manifest["task_id"], "task_id")
    task_spec = get_task_spec(manifest["task_id"])
    if task_spec.robot != "go2" or not task_spec.camera_shape:
        raise ManifestError("sweep task must be a Go2 depth task")
    _nonempty_string(manifest["base_config"], "base_config")
    entry = manifest["entry_point"]
    if entry not in {"train_trudi_mjlab.py", "train_trudi_action_matching.py"}:
        raise ManifestError(
            "entry_point is not supported by containers/kit/train.sbatch"
        )

    grid = _closed(manifest["lambda"], _LAMBDA_KEYS, "lambda")
    if grid["status"] != "proposed":
        raise ManifestError("lambda.status must remain proposed")
    expected_path = (
        "guided_distillation.lambda"
        if arm.endswith("_kd")
        else "action_matching.lambda"
    )
    if grid["config_path"] != expected_path:
        raise ManifestError(f"lambda.config_path must be {expected_path}")
    expected_entry = (
        "train_trudi_mjlab.py"
        if arm.endswith("_kd")
        else "train_trudi_action_matching.py"
    )
    expected_algo = "trudi-base" if arm.endswith("_kd") else "trudi-action-matching"
    if entry != expected_entry or campaign["run_algorithm"] != expected_algo:
        raise ManifestError("arm, entry_point and run_algorithm disagree")
    values = grid["values"]
    if not isinstance(values, list) or not values:
        raise ManifestError("lambda.values must be a non-empty list")
    parsed = [
        _exact_lambda(value, f"lambda.values[{index}]")
        for index, value in enumerate(values)
    ]
    if len(set(parsed)) != len(parsed):
        raise ManifestError("lambda.values must be unique")
    if parsed != sorted(parsed):
        raise ManifestError("lambda.values must be ascending")

    seeds = manifest["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ManifestError("seeds must be a non-empty proposed list")
    for index, seed in enumerate(seeds):
        if type(seed) is not int or seed < 0:
            raise ManifestError(f"seeds[{index}] must be a non-negative integer")
    if len(set(seeds)) != len(seeds):
        raise ManifestError("seeds must be unique")
    if manifest["seed_status"] != "proposed":
        raise ManifestError("seed_status must remain proposed pending O1")

    teacher = _closed(manifest["teacher_source"], _TEACHER_KEYS, "teacher_source")
    _nonempty_string(teacher["source"], "teacher_source.source")
    _nonempty_string(teacher["path"], "teacher_source.path")
    _positive_int(teacher["observation_dim"], "teacher_source.observation_dim")
    if teacher["kind"] != "privileged_critic" or teacher["observation_dim"] != 1222:
        raise ManifestError(
            "depth sweep teacher source must be privileged_critic with 1222 observations"
        )
    if not isinstance(teacher["sha256"], str) or not _SHA256_RE.fullmatch(
        teacher["sha256"]
    ):
        raise ManifestError("teacher_source.sha256 must be lowercase SHA-256")
    if teacher["loaded_for_positive_lambda"] is not True:
        raise ManifestError("positive λ points must declare teacher loading")

    budget = _closed(manifest["budget"], _BUDGET_KEYS, "budget")
    checkpoint = _closed(manifest["checkpoint"], _CHECKPOINT_KEYS, "checkpoint")
    for key in (
        "num_envs",
        "rollout_steps",
        "updates",
        "target_transitions",
        "resolved_transitions",
    ):
        _positive_int(budget[key], f"budget.{key}")
    if budget["status"] != "proposed":
        raise ManifestError("budget.status must remain proposed")
    for key in ("every_updates", "final_update", "transition_interval"):
        _positive_int(checkpoint[key], f"checkpoint.{key}")
    if checkpoint["status"] != "proposed":
        raise ManifestError("checkpoint.status must remain proposed")
    if budget["updates"] != checkpoint["final_update"]:
        raise ManifestError("checkpoint.final_update must equal budget.updates")
    if (
        budget["num_envs"] * budget["rollout_steps"] * budget["updates"]
        != budget["resolved_transitions"]
    ):
        raise ManifestError(
            "budget.resolved_transitions must equal envs × rollout × updates"
        )
    transitions_per_update = budget["num_envs"] * budget["rollout_steps"]
    expected_updates = (
        budget["target_transitions"] + transitions_per_update - 1
    ) // transitions_per_update
    if expected_updates != budget["updates"]:
        raise ManifestError(
            "budget.updates must be ceil(target_transitions / transitions_per_update)"
        )
    if (
        checkpoint["transition_interval"]
        != checkpoint["every_updates"] * transitions_per_update
    ):
        raise ManifestError(
            "checkpoint.transition_interval must equal every_updates × envs × rollout"
        )

    media = _closed(manifest["media"], _MEDIA_KEYS, "media")
    for key in ("training_video", "evaluation_video"):
        if type(media[key]) is not bool:
            raise ManifestError(f"media.{key} must be boolean")
    _positive_int(media["video_every_n_evaluations"], "media.video_every_n_evaluations")
    _nonempty_string(manifest["eval_preflight"], "eval_preflight")
    zero = _closed(manifest["zero_control"], _ZERO_KEYS, "zero_control")
    _nonempty_string(zero["control_campaign"], "zero_control.control_campaign")
    _nonempty_string(zero["control_manifest"], "zero_control.control_manifest")
    _exact_lambda(zero["control_lambda"], "zero_control.control_lambda")
    if zero["control_lambda"] != "0":
        raise ManifestError("zero_control.control_lambda must be exact string '0'")
    if type(zero["alias_only"]) is not bool or type(zero["billable"]) is not bool:
        raise ManifestError("zero_control alias_only and billable must be booleans")
    if arm.endswith("_am") and (
        zero["alias_only"] is not True or zero["billable"] is not False
    ):
        raise ManifestError("T-AM λ=0 must alias T-KD λ=0 and stay outside AM billing")
    return manifest


def load_manifest(path: str | Path) -> dict[str, Any]:
    return validate_manifest(_read_yaml(Path(path)))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return _sha256_bytes(payload.encode("utf-8"))


def _set_path(mapping: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    target = mapping
    for key in keys[:-1]:
        child = target.get(key)
        if not isinstance(child, dict):
            raise ManifestError(
                f"config override path {path!r} crosses non-mapping {key!r}"
            )
        target = child
    target[keys[-1]] = value


@dataclass(frozen=True)
class ResolvedPoint:
    manifest: dict[str, Any]
    lambda_value: str
    seed: int
    task_id: str
    effective_config: dict[str, Any] | None
    record: dict[str, Any]


def resolve_points(manifest_path: str | Path) -> list[ResolvedPoint]:
    """Resolve every manifest cell through the existing strict profile loader."""
    path = Path(manifest_path).resolve()
    manifest = load_manifest(path)
    base_path = (REPO_ROOT / manifest["base_config"]).resolve()
    try:
        base_bytes = base_path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"base_config is not readable: {base_path}") from exc
    profile = manifest["profile"]
    base = load_profile_config(base_path, profile)
    spec = get_task_spec(manifest["task_id"])
    results: list[ResolvedPoint] = []
    teacher_sha = manifest["teacher_source"]["sha256"]
    manifest_sha = _sha256_bytes(path.read_bytes())

    for lambda_text in manifest["lambda"]["values"]:
        lambda_number = float(Decimal(lambda_text))
        for seed in manifest["seeds"]:
            is_zero = Decimal(lambda_text) == 0
            alias = manifest["arm"].endswith("_am") and is_zero
            blocked_am = manifest["arm"].endswith("_am") and not is_zero
            if alias:
                # The AM null cell is the same teacher-free T-KD control; the
                # action-matching implementation and teacher are both absent.
                effective = _teacher_free_zero(base, manifest["task_id"], seed)
                overrides: dict[str, Any] = {
                    "guidance": "teacher_free_zero_control",
                    "control_alias": manifest["arm"].replace("_am", "_kd") + ":0",
                }
                guidance = "teacher_free_zero_control"
                loaded = False
            elif blocked_am:
                # Plan 03 owns the learner config and depth task admission.
                # Do not manufacture a launch overlay from the T-KD source.
                effective = None
                overrides = {"action_matching.lambda": lambda_number}
                guidance = "action_matching_depth_unimplemented"
                loaded = False
            else:
                effective = copy.deepcopy(base)
                effective["task_id"] = manifest["task_id"]
                effective["seed"] = seed
                effective["terrain_family"] = spec.family
                guidance = manifest["arm"]
                parameter_path = manifest["lambda"]["config_path"]
                overrides = {
                    parameter_path: lambda_number,
                    "task_id": manifest["task_id"],
                    "seed": seed,
                }
                if is_zero:
                    effective.pop("guided_distillation", None)
                    effective.pop("action_matching", None)
                    effective.pop("teacher_source", None)
                    overrides["guided_distillation"] = (
                        "removed; teacher-free zero control"
                    )
                    loaded = False
                    guidance = "teacher_free_zero_control"
                elif manifest["arm"].endswith("_kd"):
                    _set_path(effective, parameter_path, lambda_number)
                    teacher = effective.get("guided_distillation", {}).get("teacher")
                    if not isinstance(teacher, dict):
                        raise ManifestError(
                            f"{manifest['arm']} base config lacks guided_distillation.teacher"
                        )
                    teacher["sha256"] = teacher_sha
                    teacher["path"] = manifest["teacher_source"]["path"]
                    overrides["guided_distillation.teacher.sha256"] = teacher_sha
                    loaded = True
            if effective is not None:
                _apply_proposal_settings(effective, manifest)
            # AM0 is evidence for a shared control, not an AM array cell. T-AM
            # positive points have no admitted depth implementation yet.
            launchable = not alias and not blocked_am
            digest = _canonical_digest(effective) if effective is not None else None
            record = {
                "schema": "lambda-sweep-resolved-point/v1",
                "campaign": manifest["campaign"]["slug"],
                "arm": manifest["arm"],
                "guidance": guidance,
                "lambda_decimal": lambda_text,
                "lambda_numeric": lambda_number,
                "seed": seed,
                "task_id": manifest["task_id"],
                "task_id_sha256": _sha256_bytes(manifest["task_id"].encode()),
                "task_registry_sha256": _sha256_bytes(
                    (REPO_ROOT / "src/scaldp/tasks.py").read_bytes()
                ),
                "checkpoint_grid_updates": list(
                    range(
                        manifest["checkpoint"]["every_updates"],
                        manifest["budget"]["updates"],
                        manifest["checkpoint"]["every_updates"],
                    )
                )
                + [manifest["budget"]["updates"]],
                "teacher_source": manifest["teacher_source"]["source"],
                "teacher_source_sha256": teacher_sha,
                "teacher_observation_dim": manifest["teacher_source"][
                    "observation_dim"
                ],
                "teacher_kind": manifest["teacher_source"]["kind"],
                "teacher_required": loaded,
                "base_config": manifest["base_config"],
                "base_config_sha256": _sha256_bytes(base_bytes),
                "manifest_sha256": manifest_sha,
                "resolved_config_sha256": digest,
                "overrides": overrides,
                "budget": copy.deepcopy(manifest["budget"]),
                "checkpoint": copy.deepcopy(manifest["checkpoint"]),
                "media": copy.deepcopy(manifest["media"]),
                "launchable": launchable,
                "billable": not alias and not blocked_am,
                "blocked_reason": (
                    "AM0 resolves to the shared teacher-free T-KD0 control and is not an AM cell"
                    if alias
                    else (
                        "depth action-matching implementation and task contract are absent (plans 03/04)"
                        if blocked_am
                        else None
                    )
                ),
                "zero_alias": (
                    manifest["zero_control"]["control_campaign"] if alias else None
                ),
                "resolution": "blocked"
                if blocked_am
                else ("alias" if alias else "resolved"),
                "effective_config": effective,
            }
            results.append(
                ResolvedPoint(
                    manifest, lambda_text, seed, manifest["task_id"], effective, record
                )
            )
    if manifest["arm"].endswith("_am"):
        _verify_zero_control_alias(path, manifest, results)
    return results


def _verify_zero_control_alias(
    am_manifest_path: Path,
    manifest: dict[str, Any],
    points: list[ResolvedPoint],
) -> None:
    control_path = (REPO_ROOT / manifest["zero_control"]["control_manifest"]).resolve()
    control_manifest = load_manifest(control_path)
    if (
        control_manifest["arm"] != manifest["arm"].replace("_am", "_kd")
        or control_manifest["campaign"]["slug"]
        != manifest["zero_control"]["control_campaign"]
        or control_manifest["task_id"] != manifest["task_id"]
        or manifest["zero_control"]["control_lambda"]
        not in control_manifest["lambda"]["values"]
    ):
        raise ManifestError(
            "T-AM zero-control reference is not a matching T-KD manifest"
        )
    control_points = resolve_points(control_path)
    control_by_seed = {
        point.seed: point
        for point in control_points
        if point.lambda_value == manifest["zero_control"]["control_lambda"]
    }
    aliases = [point for point in points if point.record["resolution"] == "alias"]
    if not aliases or {point.seed for point in aliases} != set(control_by_seed):
        raise ManifestError(
            "T-AM zero-control seeds do not match the referenced T-KD control"
        )
    for alias in aliases:
        control = control_by_seed[alias.seed]
        if alias.effective_config != control.effective_config:
            raise ManifestError(
                f"T-AM0 config differs from {manifest['zero_control']['control_campaign']} "
                f"for seed {alias.seed}; zero-cell reuse is refused"
            )
        alias.record["zero_control_manifest"] = str(control_path.relative_to(REPO_ROOT))
        alias.record["zero_control_resolved_config_sha256"] = control.record[
            "resolved_config_sha256"
        ]
        alias.record["zero_control_manifest_sha256"] = control.record["manifest_sha256"]


def _teacher_free_zero(base: dict[str, Any], task_id: str, seed: int) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["task_id"] = task_id
    config["seed"] = seed
    config["terrain_family"] = get_task_spec(task_id).family
    config.pop("guided_distillation", None)
    config.pop("action_matching", None)
    config.pop("teacher_source", None)
    return config


def _apply_proposal_settings(config: dict[str, Any], manifest: dict[str, Any]) -> None:
    budget = manifest["budget"]
    checkpoint = manifest["checkpoint"]
    media = manifest["media"]
    training = config.setdefault("training", {})
    training["total_transitions"] = budget["target_transitions"]
    training["rollout_steps"] = budget["rollout_steps"]
    training["checkpoint_interval_transitions"] = checkpoint["transition_interval"]
    training["evaluation_interval_transitions"] = checkpoint["transition_interval"]
    training["video_every_n_evaluations"] = (
        media["video_every_n_evaluations"] if media["evaluation_video"] else 0
    )

    logging = config.setdefault("logging", {})
    logging.setdefault("checkpoint", {})["interval_transitions"] = checkpoint[
        "transition_interval"
    ]
    logging["checkpoint"]["keep_final"] = True
    logging.setdefault("eval", {})["interval_transitions"] = checkpoint[
        "transition_interval"
    ]
    logging.setdefault("video", {})["enabled"] = media["training_video"]
    logging["video"]["interval_transitions"] = checkpoint["transition_interval"]
    logging.setdefault("clip", {})["every_n_evaluations"] = (
        media["video_every_n_evaluations"] if media["evaluation_video"] else 0
    )


def equivalence_signature(config: dict[str, Any]) -> dict[str, Any]:
    """CPU-comparable seed, RNG inputs, reward and actor/config identity surfaces."""
    return {
        "task_id": config.get("task_id"),
        "seed": config.get("seed"),
        "profile": config.get("algorithm_profile", CANONICAL_PROFILE),
        "rng_inputs": {
            "seed": config.get("seed"),
            "terrain_seed": (config.get("terrain") or {}).get("seed"),
            "training": copy.deepcopy(config.get("training") or {}),
        },
        "reward": copy.deepcopy(config.get("rewards") or {}),
        "actor": {
            "contract": copy.deepcopy(config.get("contract") or {}),
            "perception": copy.deepcopy(config.get("perception") or {}),
            "network": copy.deepcopy(config.get("network") or {}),
            "diffusion": copy.deepcopy(config.get("diffusion") or {}),
        },
        "teacher_free": not any(
            key in config
            for key in ("guided_distillation", "teacher_source", "teacher_manifest")
        ),
    }


def _yaml_dump(value: Any) -> str:
    return yaml.safe_dump(
        value, sort_keys=False, allow_unicode=True, default_flow_style=False
    )


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def _lambda_purpose(lambda_text: str) -> str:
    return "ablation-lambda-" + lambda_text.replace(".", "p")


def _package_campaign_env(
    manifest: dict[str, Any],
    points: list[ResolvedPoint],
    package_id: str,
    container_root: str,
) -> str:
    cells = [
        (index, point)
        for index, point in enumerate(points)
        if point.record["launchable"] and point.record["billable"]
    ]
    blocked = any(not point.record["launchable"] for point in points)
    stem = f"{container_root}/{package_id}"
    env: dict[str, str] = {
        "CAMPAIGN": manifest["campaign"]["slug"],
        "RUN_ALGO": manifest["campaign"]["run_algorithm"],
        "RUN_GROUP": "",
        "RUN_PROFILE": manifest["campaign"]["group_profile"],
        "RUN_PURPOSE": manifest["campaign"]["purpose"],
        "NUM_ENVS": str(manifest["budget"]["num_envs"]),
        "ROLLOUT_STEPS": str(manifest["budget"]["rollout_steps"]),
        "ARRAY": f"0-{max(0, len(cells) - 1)}",
        "LAMBDA_SWEEP_PACKAGE_ID": package_id,
        "LAMBDA_SWEEP_PACKAGE_STATUS": "blocked" if blocked else "proposed",
        "LAMBDA_SWEEP_LAUNCHABLE": "false" if blocked else "true",
    }
    if cells:
        first_index, first = cells[0]
        env.update(
            {
                "CONFIG": f"{stem}/cells/cell-{first_index:03d}.yaml",
                "TASK": first.task_id,
                "SEED": str(first.seed),
                "ENTRY_POINT": manifest["entry_point"],
                "PROFILE": manifest["profile"],
                "ARGS": (
                    f"--eval-preflight {stem}/intents/cell-{first_index:03d}.json "
                    "--require-complete"
                ),
                "VIDEO_EVERY": str(
                    manifest["media"]["video_every_n_evaluations"]
                    if manifest["media"]["evaluation_video"]
                    else 0
                ),
            }
        )
    for cell_index, (point_index, point) in enumerate(cells):
        cell = f"CELL_{cell_index}_"
        env[cell + "CONFIG"] = f"{stem}/cells/cell-{point_index:03d}.yaml"
        env[cell + "TASK"] = point.task_id
        env[cell + "SEED"] = str(point.seed)
        env[cell + "ENTRY_POINT"] = manifest["entry_point"]
        env[cell + "PROFILE"] = manifest["profile"]
        env[cell + "RUN_PURPOSE"] = _lambda_purpose(point.lambda_value)
        env[cell + "ARGS"] = (
            f"--eval-preflight {stem}/intents/cell-{point_index:03d}.json "
            "--require-complete"
        )
        env[cell + "NUM_ENVS"] = str(manifest["budget"]["num_envs"])
        env[cell + "ROLLOUT_STEPS"] = str(manifest["budget"]["rollout_steps"])
        env[cell + "VIDEO_EVERY"] = str(
            manifest["media"]["video_every_n_evaluations"]
            if manifest["media"]["evaluation_video"]
            else 0
        )
        env[cell + "ARGS"] += (
            " --training-video"
            if manifest["media"]["training_video"]
            else " --no-training-video"
        )
        env[cell + "ARGS"] += (
            f" --training-video-interval {manifest['checkpoint']['transition_interval']}"
        )
        if point.record["teacher_required"]:
            env[cell + "ARGS"] += f" --teacher {manifest['teacher_source']['path']}"
    lines = ["# Generated from a content-addressed λ-sweep package; do not edit."]
    lines.extend(f"export {key}={_shell_quote(value)}" for key, value in env.items())
    return "\n".join(lines) + "\n"


def build_package(
    manifest_path: str | Path,
    output_root: str | Path,
    *,
    container_root: str | None = None,
) -> Path:
    """Build a content-addressed package; an existing different package is refused."""
    path = Path(manifest_path).resolve()
    manifest = load_manifest(path)
    points = resolve_points(path)
    for point in points:
        if point.effective_config is None:
            point.record["effective_config"] = _candidate_config(point, manifest)
            point.record["resolved_config_sha256"] = _canonical_digest(
                point.record["effective_config"]
            )
    root = Path(output_root).resolve()
    if container_root is None:
        try:
            container_root = root.relative_to(REPO_ROOT).as_posix()
        except ValueError as exc:
            raise ManifestError(
                "scratch output requires explicit --container-root mapping"
            ) from exc
    container_root = container_root.strip("/")
    if not container_root or ".." in Path(container_root).parts:
        raise ManifestError(
            "container_root must be a normalized repository-relative path"
        )

    # Include every material input, not only the manifest: source/shared config,
    # managed intent, per-point resolved configs and the declared teacher digest.
    input_digest = _canonical_digest(
        {
            "manifest_sha256": _sha256_bytes(path.read_bytes()),
            "point_records": [point.record for point in points],
            "resolver_sha256": _sha256_bytes(Path(__file__).read_bytes()),
            "task_registry_sha256": _sha256_bytes(
                (REPO_ROOT / "src/scaldp/tasks.py").read_bytes()
            ),
            "container_root": container_root,
            "shared_config_sha256": _sha256_bytes(
                (REPO_ROOT / "configs/trudi/shared.yaml").read_bytes()
            ),
            "intent_sha256": _sha256_bytes(
                (REPO_ROOT / manifest["eval_preflight"]).read_bytes()
            ),
            "teacher_source_sha256": manifest["teacher_source"]["sha256"],
        }
    )
    package_id = f"{manifest['campaign']['slug']}-{input_digest[:12]}"
    target = root / package_id
    root.mkdir(parents=True, exist_ok=True)
    files = _package_files(manifest, points, package_id, container_root)
    if target.exists():
        for rel, content in files.items():
            candidate = target / rel
            if not candidate.is_file() or candidate.read_bytes() != content:
                raise ManifestError(
                    f"immutable package already exists with different contents: {target}"
                )
        if {
            p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()
        } != set(files):
            raise ManifestError(
                f"immutable package contains unexpected files: {target}"
            )
        return target
    temporary = Path(tempfile.mkdtemp(prefix=f".{package_id}.", dir=root))
    try:
        for rel, content in files.items():
            destination = temporary / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
        os.replace(temporary, target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def _package_files(
    manifest: dict[str, Any],
    points: list[ResolvedPoint],
    package_id: str,
    container_root: str,
) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    intent_src = (REPO_ROOT / manifest["eval_preflight"]).resolve()
    files["cells/shared.yaml"] = (REPO_ROOT / "configs/trudi/shared.yaml").read_bytes()
    for index, point in enumerate(points):
        config = (
            point.effective_config
            if point.effective_config is not None
            else _candidate_config(point, manifest)
        )
        config = copy.deepcopy(config)
        config_path = f"cells/cell-{index:03d}.yaml"
        files[config_path] = _yaml_dump(config).encode("utf-8")
        point.record["effective_config"] = config
        point.record["resolved_config_sha256"] = _canonical_digest(config)
        point.record["package_point"] = index

        intent = _read_yaml(intent_src)
        suite = intent.get("suite") or {}
        if suite.get("path"):
            absolute_suite_path = (intent_src.parent / suite["path"]).resolve()
            generated_dir = REPO_ROOT / container_root / package_id / "intents"
            suite["path"] = os.path.relpath(absolute_suite_path, generated_dir)
        files[f"intents/cell-{index:03d}.json"] = (
            json.dumps(intent, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        point.record["config_file_sha256"] = _sha256_bytes(files[config_path])
        point.record["intent_file_sha256"] = _sha256_bytes(
            files[f"intents/cell-{index:03d}.json"]
        )
        files[f"records/cell-{index:03d}.json"] = (
            json.dumps(point.record, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    files["manifest.yaml"] = _yaml_dump(manifest).encode("utf-8")
    files["campaign.env"] = _package_campaign_env(
        manifest, points, package_id, container_root
    ).encode("utf-8")
    return files


def _candidate_config(point: ResolvedPoint, manifest: dict[str, Any]) -> dict[str, Any]:
    if point.effective_config is not None:
        return copy.deepcopy(point.effective_config)
    config = load_profile_config(
        REPO_ROOT / manifest["base_config"], manifest["profile"]
    )
    config.pop("guided_distillation", None)
    config["task_id"] = point.task_id
    config["seed"] = point.seed
    config["action_matching"] = {"lambda": float(Decimal(point.lambda_value))}
    _apply_proposal_settings(config, manifest)
    return config


CLI_DESCRIPTION = """Strict λ-sweep manifest validation and immutable package generation.

Campaign proposals live in YAML. This module resolves their per-cell data onto
the existing profile-aware config loader and emits files consumed by
``containers/kit/train.sbatch``. It does not own learner math or launch jobs.
"""


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=CLI_DESCRIPTION)
    subparsers = parser.add_subparsers(dest="command", required=True)
    package = subparsers.add_parser(
        "build-package", help="resolve a manifest and write an immutable KIT package"
    )
    package.add_argument("--manifest", required=True)
    package.add_argument(
        "--output",
        required=True,
        help="package root, e.g. configs/campaigns/lambda_sweep_packages",
    )
    package.add_argument(
        "--container-root",
        help="repository-relative path as mounted in /workspace; required for scratch output",
    )
    args = parser.parse_args(argv)
    target = build_package(
        args.manifest, args.output, container_root=args.container_root
    )
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "ManifestError",
    "ResolvedPoint",
    "build_package",
    "equivalence_signature",
    "load_manifest",
    "resolve_points",
    "validate_manifest",
]
