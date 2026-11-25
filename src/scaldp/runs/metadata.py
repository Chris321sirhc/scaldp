"""Scope: Checkpoint metadata; composes frozen config/manifests and Git provenance.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.
"""

from __future__ import annotations
import os
import subprocess
from pathlib import Path
from typing import Any
from scaldp.supervision.manifests import DEFAULT_TEACHER_MANIFEST, load_teacher_records


def _git_commit(path: Path, *, override_env: str | None = None) -> str:
    """Commit of a checked-out tree, or an explicit marker when git cannot answer.

    This must not raise. The cluster copy is an rsync of the working tree with no
    `.git` -- the HPC has no git at all -- so `rev-parse` exits 128 there. Because
    the metadata is built inside `save()`, raising aborted every task of the first
    bwUniCluster C-TruDi campaign at its first checkpoint, after real training had
    already been done and with nothing written to disk.

    An unrecorded commit degrades provenance; an exception destroys the run. So a
    failure is recorded as a value rather than propagated. A caller may provide a
    path-specific environment override; the parent-tree override is never reused for
    a submodule, which prevents the two provenance fields from collapsing.
    """
    override = os.environ.get(override_env) if override_env else None
    if override:
        return override.strip()
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        # FileNotFoundError covers "git is not installed", which is the HPC case.
        return "unavailable"
    return result.stdout.strip()


def _recorded_action_bounds(config: dict[str, Any]) -> float | dict[str, Any]:
    bounds = config["diffusion"].get("action_bounds", 1.0)
    return dict(bounds) if isinstance(bounds, dict) else float(bounds)


def checkpoint_metadata(
    config: dict[str, Any], repo_root: Path, sampler: str
) -> dict[str, Any]:
    # Repointed 2026-08-18 (D27) at the live specialist set. The previous source,
    # configs/trudi/artifacts.json, is retired and its loader now refuses it by default.
    # H-E29: the manifest is the task's robot manifest (RobotSpec.teacher_manifest), so a
    # Go2 run records the Go2 expert lineage. A robot that declares none (Ant) keeps
    # today's value -- the default manifest -- rather than failing a checkpoint save:
    # "An unrecorded commit degrades provenance; an exception destroys the run."
    from scaldp.supervision.manifests import (
        ManifestError,
        load_teacher_records_for_robot,
        teacher_manifest_for,
    )
    from scaldp.tasks import get_task_spec

    task = get_task_spec(config["task_id"])
    teacher_free_mixed = (
        config.get("task_id") == "Unitree-Go2-Rough-G1Cmd-Depth"
        and "families" in (config.get("terrain") or {})
        and (config.get("contract") or {}).get("teacher_kind") not in {"scan_actor", "fwdscan_actor"}
    )
    if teacher_free_mixed and config.get("guided_distillation") is not None:
        from scaldp.config_guided import parse_guided_settings

        settings = parse_guided_settings(config)
        if settings is not None and (
            settings.active
            or settings.teacher_action_distance
            or settings.smoothing_rule is not None
            or settings.smoothing_std is not None
        ):
            raise ValueError(
                "teacher-free mixed depth cannot record teacher diagnostics or smoothing"
            )
    if teacher_free_mixed:
        manifest_path, records = None, {}
    elif (config.get("contract") or {}).get("teacher_kind") == "fwdscan_actor":
        # Forward teachers are selected per campaign, not the historical robot default.
        teacher = ((config.get("guided_distillation") or {}).get("teacher")
                   or (config.get("action_matching") or {}).get("teacher") or {})
        manifest_path = repo_root / teacher["manifest"]
        records = load_teacher_records(manifest_path, require_all_families=False)
    else:
        try:
            robot = task.robot
            manifest = teacher_manifest_for(robot)
        except (ManifestError, ValueError):
            robot, manifest = None, DEFAULT_TEACHER_MANIFEST
        manifest_path = repo_root / manifest
        records = (
            load_teacher_records_for_robot(robot, repo_root)
            if robot is not None
            else load_teacher_records(manifest_path)
        )
    metadata = {
        "task_id": config["task_id"],
        "observation_dimensions": {
            "actor": config["contract"]["actor_observation_dim"],
            "critic": config["contract"]["critic_observation_dim"],
        },
        "action_dimension": config["contract"]["action_dim"],
        # W-0f: the bound is recorded here, in the payload's top-level
        # `action_bounds`, and (via the spec guard) in every benchmark cell -- three
        # independent records. W-0g: a per-joint bound records its whole mapping,
        # joint order included, because that is the only form that identifies the box.
        "sampler": {
            "name": sampler,
            "steps": config["diffusion"]["steps"],
            "action_bounds": _recorded_action_bounds(config),
        },
        "parent_commit": _git_commit(repo_root, override_env="SCALDP_WORKING_COMMIT")
        if os.environ.get("SCALDP_WORKING_COMMIT")
        else _git_commit(repo_root, override_env="SCALDP_COMMIT"),
        "unitree_rl_mjlab_commit": _git_commit(
            repo_root / "unitree_rl_mjlab", override_env="SCALDP_SUBMODULE_COMMIT"
        ),
        "karam_mjlab_commit": _git_commit(
            repo_root / "karam_mjlab", override_env="SCALDP_KARAM_COMMIT"
        ),
        "teacher_manifest": str(manifest_path.relative_to(repo_root))
        if manifest_path
        else None,
        "input_artifact_hashes": {
            "teachers": {
                family: record.sha256 for family, record in sorted(records.items())
            }
        },
    }
    if (config.get("contract") or {}).get("teacher_kind") == "fwdscan_actor":
        from scaldp.supervision.manifests import sha256

        metadata["teacher_manifest_sha256"] = sha256(manifest_path)
    if config.get("d1_gate") is not None:
        metadata["d1_provenance"] = {
            "parent_baseline_commit": os.environ.get(
                "SCALDP_BASELINE_COMMIT", "unrecorded"
            ),
            "parent_working_commit": os.environ.get(
                "SCALDP_WORKING_COMMIT", os.environ.get("SCALDP_COMMIT", "unrecorded")
            ),
            "unitree_rl_mjlab_pin": os.environ.get(
                "SCALDP_SUBMODULE_COMMIT", "unrecorded"
            ),
        }
    return metadata


__all__ = ["checkpoint_metadata", "_git_commit", "_recorded_action_bounds"]
