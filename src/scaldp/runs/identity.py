"""Scope: run_identity records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.

Stable identity and budget-extension rules for TruDi training legs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

IDENTITY_FILE = "run_identity.json"
_CHECKPOINT = re.compile(r"^model_(\d+)\.pt$")


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    """Find the highest transition-numbered checkpoint (not the final alias)."""
    candidates = []
    for path in Path(run_dir).glob("model_*.pt"):
        match = _CHECKPOINT.fullmatch(path.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else None


def _without_budget(config: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(config))
    result.setdefault("training", {}).pop("total_transitions", None)
    return result


def _progress(checkpoint: Path | None) -> tuple[int | None, int | None]:
    if checkpoint is None:
        return None, None
    # Import lazily so the policy can be tested without torch/container deps.
    from scaldp.checkpoints.io import (
        load_checkpoint,
    )

    payload = load_checkpoint(checkpoint, map_location="cpu")
    transitions = payload.get("global_transitions")
    iteration = payload.get("iteration")
    return (
        int(transitions) if transitions is not None else None,
        int(iteration) if iteration is not None else None,
    )


def prepare_run(
    run_dir: str | Path,
    requested_config: dict[str, Any],
    *,
    explicit_resume: str | None = None,
    requested_name: str,
) -> dict[str, Any]:
    """Validate a run without writing; reserve its leg before persisting history.

    The first resolved config is immutable baseline evidence. Only its transition
    budget may rise; a changed config requires a new warmstart directory.
    """
    directory = Path(run_dir)
    identity_path = directory / IDENTITY_FILE
    resolved_path = directory / "resolved_config.yaml"
    marker_path = directory / "run_complete.json"
    identity = json.loads(identity_path.read_text()) if identity_path.exists() else None
    baseline = identity.get("baseline_config") if identity else None
    if baseline is None and resolved_path.exists():
        import yaml

        baseline = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    budget = int(requested_config["training"]["total_transitions"])
    current_budget = int(
        (baseline or requested_config)["training"]["total_transitions"]
    )
    if baseline is not None and _without_budget(baseline) != _without_budget(
        requested_config
    ):
        raise RuntimeError(
            "resolved config differs from the original run (only training.total_transitions may increase); use a new warmstart run directory"
        )
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else None
    prior_target = max(
        ([current_budget] if baseline is not None else [])
        + [
            int(row["target_transitions"])
            for row in (identity or {}).get("target_history", [])
        ]
        + ([int(marker["target_transitions"])] if marker else []),
        default=None,
    )
    if marker and budget <= int(marker["target_transitions"]):
        raise RuntimeError(
            f"completed target {marker['target_transitions']} already recorded; increase training.total_transitions to extend the same run"
        )
    if prior_target is not None and budget < prior_target:
        raise RuntimeError(
            f"training.total_transitions cannot decrease from {prior_target} to {budget}; use a new warmstart run directory"
        )

    checkpoint = latest_checkpoint(directory)
    if explicit_resume:
        candidate = Path(explicit_resume)
        if (
            candidate.resolve().parent != directory.resolve()
            or not candidate.is_file()
            or not _CHECKPOINT.fullmatch(candidate.name)
        ):
            raise RuntimeError(
                "--resume must name a numbered checkpoint inside --run-dir; use a new warmstart run directory for another checkpoint"
            )
        checkpoint = candidate
    if checkpoint is None and directory.is_dir():
        # A populated historical run without a numbered checkpoint cannot be resumed.
        # An empty directory is safe for a new run.
        artifacts = [
            p for p in directory.iterdir() if p.name not in (".run_legs.lock",)
        ]
        if artifacts:
            raise RuntimeError(
                "populated run directory has no numbered model_T.pt checkpoint; cannot safely resume (model_final.pt is not resumable)"
            )
    transitions, iterations = _progress(checkpoint)
    if (
        checkpoint
        and transitions is not None
        and prior_target is not None
        and transitions >= prior_target
        and (marker is None or int(marker.get("target_transitions", 0)) < prior_target)
    ):
        raise RuntimeError(
            f"checkpoint reached prior target {prior_target} but completion evidence is missing or failed; inspect run_complete.json and failed evaluations before extending"
        )
    if checkpoint and transitions is not None and transitions >= budget:
        if marker is None or int(marker.get("target_transitions", 0)) < (
            prior_target or transitions
        ):
            raise RuntimeError(
                f"checkpoint reached {transitions} transitions but completion evidence is missing or failed; inspect run_complete.json and failed evaluations before extending"
            )
        raise RuntimeError(
            f"run already reached requested target ({transitions} >= {budget}); increase training.total_transitions to extend the same run"
        )
    if (
        checkpoint
        and prior_target is not None
        and budget == prior_target
        and (
            marker
            or (
                identity
                and identity.get("target_history", [{}])[-1].get("ended") == "complete"
            )
        )
    ):
        raise RuntimeError(
            f"completed target {budget} cannot be repeated; increase training.total_transitions to extend the same run"
        )
    if identity is None and directory.name != requested_name:
        if not (resolved_path.exists() or checkpoint):
            raise RuntimeError(
                f"new run directory basename {directory.name!r} must equal run name {requested_name!r}"
            )
        # Historical timestamped directories are retained as-is.
    if identity is None:
        identity = {
            "baseline_config": baseline or requested_config,
            "original_run_name": requested_name,
            "target_history": [],
        }
    identity["target_history"].append(
        {
            "target_transitions": budget,
            "start_transitions": transitions,
            "start_iterations": iterations,
        }
    )
    return {
        "checkpoint": checkpoint,
        "resume": checkpoint is not None,
        "run_name": identity["original_run_name"],
        "identity": identity,
        "start_transitions": transitions,
        "start_iterations": iterations,
    }


def persist_run(identity: dict[str, Any], run_dir: str | Path) -> None:
    """Publish validated history only after start_leg has reserved the directory."""
    path = Path(run_dir) / IDENTITY_FILE
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def slurm_log_path() -> str | None:
    """Use an explicit log path, or expand the standard KIT Slurm output pattern."""
    explicit = os.environ.get("SLURM_LOG_PATH") or os.environ.get("SLURM_STDOUT")
    if explicit:
        return explicit
    job = os.environ.get("SLURM_JOB_ID")
    name = os.environ.get("SLURM_JOB_NAME")
    submit_dir = os.environ.get("SLURM_SUBMIT_DIR")
    if not (job and name and submit_dir):
        return None
    array_job = os.environ.get("SLURM_ARRAY_JOB_ID")
    array_task = os.environ.get("SLURM_ARRAY_TASK_ID")
    suffix = f"{array_job}_{array_task}" if array_job and array_task else job
    return str(Path(submit_dir) / "slurm-logs" / f"{name}-{suffix}.out")


def record_leg_history(
    identity: dict[str, Any],
    run_dir: str | Path,
    *,
    ended: str,
    end_transitions: int | None,
    end_iterations: int | None,
) -> None:
    """Persist the outcome of the current target only after the leg has closed."""
    identity["target_history"][-1].update(
        ended=ended, end_transitions=end_transitions, end_iterations=end_iterations
    )
    path = Path(run_dir) / IDENTITY_FILE
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


__all__ = [
    "Any",
    "IDENTITY_FILE",
    "Path",
    "_CHECKPOINT",
    "_progress",
    "_without_budget",
    "json",
    "latest_checkpoint",
    "os",
    "persist_run",
    "prepare_run",
    "re",
    "record_leg_history",
    "slurm_log_path",
]
