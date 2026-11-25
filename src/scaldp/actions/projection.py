"""Scope: Teacher mean projection, reachable support and resolved env action coordinates; composes actions.bounds.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Actions (B,A), box vectors (A,), resolved scale/offset and joint-order metadata.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import torch
from scaldp.actions.bounds import ActionBounds, resolve_action_bounds
import hashlib

# Historical fallback for configs without an explicit action dimension.
ACTION_DIM = 29


DEFAULT_ACTION_SUPPORT = 1.0


DEFAULT_HUBER_DELTA = 0.25


DEFAULT_LAMBDA = 1.0


DEFAULT_DT = 0.02


ACTION_SUPPORT_TOLERANCE = 1e-5


def resolve_action_support(spec: Any, *, action_dim: int = ACTION_DIM) -> ActionBounds:
    """The student's reachable box, resolved from ``diffusion.action_bounds``.

    One knob, not two: the matching support IS the actor's bound. A separate matching
    support could drift from the actor's and would defeat the point of the bound being
    checkpointed (W3b section 3, the third rejected variant).
    """
    if spec is None:
        spec = DEFAULT_ACTION_SUPPORT
    return resolve_action_bounds(spec, action_dim)


def config_action_support(
    config: Mapping[str, Any], *, action_dim: int | None = None
) -> ActionBounds:
    if action_dim is None:
        # The contract block owns the width; the historical 29 is only the default
        # for configs that predate the contract carrying it.
        action_dim = int((config.get("contract") or {}).get("action_dim", ACTION_DIM))
    return resolve_action_support(
        (config.get("diffusion") or {}).get("action_bounds"), action_dim=action_dim
    )


def support_limits(
    support: ActionBounds | None, reference: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(lower, upper)`` as tensors on ``reference``'s device and dtype.

    ``None`` means the historical unit box, so every caller that predates per-joint
    bounds keeps its exact behaviour.
    """
    if support is None:
        lower = torch.full_like(reference[:1], -DEFAULT_ACTION_SUPPORT)
        return lower, -lower
    if support.action_dim != reference.shape[-1]:
        raise ValueError(
            f"action support covers {support.action_dim} coordinates, "
            f"the action has {reference.shape[-1]}"
        )
    kwargs = {"device": reference.device, "dtype": reference.dtype}
    return torch.tensor(support.lower, **kwargs), torch.tensor(support.upper, **kwargs)


def project_teacher_mean(
    raw_teacher_mean: torch.Tensor, *, support: ActionBounds | None = None
) -> torch.Tensor:
    """Project the raw PPO mean into the student's post-tanh coordinate.

    This is a **clamp**, not ``tanh``, and it stays one -- the metric projection of the
    raw mean onto the box the student can reach. It is deliberately explicit rather than
    left to the actor's own squashing: relying on the tanh would silently reshape every
    target instead of clipping the ones that are genuinely out of reach, and would erase
    the telemetry that says how often that happens. PPO means outside the box are
    retained in telemetry and only projected for the matching target.
    """
    if not torch.isfinite(raw_teacher_mean).all():
        raise FloatingPointError("non-finite raw teacher mean")
    lower, upper = support_limits(support, raw_teacher_mean)
    return torch.maximum(torch.minimum(raw_teacher_mean, upper), lower)


def envside_box_coefficients(
    task_id: str, *, action_dim: int, repo_root: str | Path = "."
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(b, c)`` float64 of the task's env-side box, or ``None`` for a bare task.

    Read from the task's generated env-side record and never re-derived: the record
    is the ratified box's single committed source.
    """
    record_path = ENVSIDE_BOX_RECORDS.get(str(task_id))
    if record_path is None:
        return None
    path = Path(repo_root) / record_path
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("task_id") != task_id:
        raise ValueError(f"{path}: task_id {record.get('task_id')!r} != {task_id!r}")
    joints = list(record["joints"])
    if len(joints) != action_dim:
        raise ValueError(
            f"{path}: covers {len(joints)} joints, the task is {action_dim}"
        )
    b = torch.tensor([float(value) for value in record["b"]], dtype=torch.float64)
    c = torch.tensor([float(value) for value in record["c"]], dtype=torch.float64)
    if (
        not torch.isfinite(b).all()
        or not torch.isfinite(c).all()
        or not bool((c > 0).all())
    ):
        raise ValueError(f"{path}: box must be finite with c > 0")
    return b, c


def teacher_box_coordinates(
    raw_teacher_mean: torch.Tensor,
    *,
    box: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """The frozen teacher's bare-unit mean in the env-side task's box coordinates.

    ``a_box = (a_bare - b) / c`` -- the same inverse mapping the fit check measures
    the teacher through (``scripts/go2_teacher_demand.py --box-record``), applied
    before :func:`project_teacher_mean`, whose clamp is in the student's post-tanh
    coordinate and therefore in box coordinates on an env-side task. A bare task
    (``box is None``) returns the input tensor UNCHANGED, so every existing path is
    byte-identical; at ``b = 0, c = 1`` the arithmetic is exactly the identity.
    """
    if box is None:
        return raw_teacher_mean
    b, c = box
    raw = raw_teacher_mean.to(torch.float64)
    b = b.to(device=raw.device)
    c = c.to(device=raw.device)
    return ((raw - b) / c).to(raw_teacher_mean.dtype)


def resolve_action_contract(
    env: Any,
    *,
    expected_dim: int = ACTION_DIM,
    action_term: str = "joint_pos",
) -> dict[str, Any]:
    """Resolve action scale, offset, and joint order from the live action manager.

    The action manager owns the vector ordering.  ``G1_ACTION_SCALE`` is keyed by joint
    name and is therefore not a safe substitute.  Missing or ambiguous metadata refuses
    the run rather than recording a plausible but misordered contract. `expected_dim`
    and `action_term` come from the task's contract row (`joint_pos` for G1,
    `joint_effort` for Ant-Flat); the declared dimension must still match exactly.
    """
    node = env
    manager = None
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        manager = getattr(node, "action_manager", None)
        if manager is not None:
            break
        seen.add(id(node))
        node = getattr(node, "env", None) or getattr(node, "unwrapped", None)
    if manager is None or not hasattr(manager, "get_term"):
        raise RuntimeError("action matching requires a resolved action manager")
    if not hasattr(manager, "total_action_dim"):
        raise RuntimeError(
            "resolved action manager must declare its total action dimension"
        )
    declared_dim = getattr(manager, "total_action_dim")
    try:
        declared_dim = int(declared_dim)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "resolved action manager has no finite declared action dimension"
        ) from error
    if declared_dim != expected_dim:
        raise RuntimeError(
            f"resolved action manager has {declared_dim} coordinates, expected {expected_dim}"
        )
    try:
        term = manager.get_term(action_term)
    except Exception as error:  # noqa: BLE001 - fail closed with a contract error
        raise RuntimeError(
            f"action matching requires the resolved {action_term} action term"
        ) from error

    def vector(value: Any, name: str) -> list[float]:
        # A scalar term value is a REAL resolved value, not a missing one: mjlab's
        # `JointEffortAction` (Ant-Flat) stores `scale=1.0`/`offset=0.0` as floats
        # applied to every coordinate, where the G1 position action carries a
        # per-joint tensor. A scalar broadcasts to the declared width.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = [float(value)] * expected_dim
        try:
            tensor = torch.as_tensor(value, dtype=torch.float32)
        except Exception as error:  # noqa: BLE001 - normalize all missing/invalid metadata failures
            raise RuntimeError(f"resolved action {name} is unavailable") from error
        if tensor.ndim == 0:
            tensor = tensor.reshape(1)
        if tensor.ndim == 1:
            if tuple(tensor.shape) != (expected_dim,):
                raise RuntimeError(
                    f"resolved action {name} must have shape [{expected_dim}]"
                )
        elif tensor.ndim == 2:
            if tensor.shape[1] != expected_dim or tensor.shape[0] < 1:
                raise RuntimeError(
                    f"resolved action {name} must have shape [N, {expected_dim}]"
                )
            if tensor.shape[0] > 1 and not bool(
                torch.equal(tensor, tensor[0:1].expand_as(tensor))
            ):
                raise RuntimeError(
                    f"resolved action {name} broadcast rows are inconsistent"
                )
            tensor = tensor[0]
        else:
            raise RuntimeError(
                f"resolved action {name} must have shape [{expected_dim}] or [N, {expected_dim}]"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"resolved action {name} must contain finite values")
        return [float(item) for item in tensor.tolist()]

    names = list(getattr(term, "_target_names", []) or getattr(term, "joint_names", []))
    if (
        len(names) != expected_dim
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != expected_dim
    ):
        raise RuntimeError(
            f"resolved action joint order must contain {expected_dim} names"
        )
    scales = vector(getattr(term, "scale", None), "scale")
    offsets = vector(getattr(term, "offset", None), "offset")
    if any(scale == 0.0 for scale in scales):
        raise RuntimeError("resolved action scale cannot contain zero")
    representation = {
        "coordinate": "post_tanh_pre_action_scale",
        "dimension": expected_dim,
        "scale": scales,
        "offset": offsets,
        "joint_order": names,
    }
    return {**representation, "sha256": action_contract_digest(representation)}


def action_contract_digest(contract: Mapping[str, Any]) -> str:
    representation = {key: value for key, value in contract.items() if key != "sha256"}
    encoded = json.dumps(
        representation, sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


# Ratified env-side teacher boxes; read their recorded inverse transform, never re-derive it.
ENVSIDE_BOX_RECORDS: dict[str, str] = {
    "Unitree-G1-Stairs-TeacherBox": "configs/campaigns/derived/stairs_teacher_box_envside_2026-09-21.json",
    "Unitree-Go2-Stairs-G1Cmd-TeacherBox": "configs/campaigns/derived/go2_stairs_g1cmd_teacher_box_envside_2026-09-25.json",
}

__all__ = [
    "resolve_action_support",
    "config_action_support",
    "support_limits",
    "project_teacher_mean",
    "envside_box_coefficients",
    "teacher_box_coordinates",
    "resolve_action_contract",
    "action_contract_digest",
    "ACTION_DIM",
    "DEFAULT_ACTION_SUPPORT",
    "DEFAULT_HUBER_DELTA",
    "DEFAULT_LAMBDA",
    "DEFAULT_DT",
    "ACTION_SUPPORT_TOLERANCE",
    "ENVSIDE_BOX_RECORDS",
]
