"""Scope: Immutable KD/teacher settings and fail-closed configuration parsing.
Inherits: manifests supplies family ordering; no teacher loading or policy defaults.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Config mappings to frozen settings and ordered per-family records.
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: No random draws.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.

Torch-free validation of the Candidate-A ``guided_distillation`` block (H-E21).

Candidate A adds a noisy-time expert-distillation term ``lambda * ell_A`` to the Base
TruDi actor update (hub maths plan section 12.3, ADRs of 2026-09-23). This module only
parses and checks the settings, so `trudi.config` can refuse a malformed overlay at
config time without importing PyTorch. The tensor side is `trudi.supervision.guided_kd`.

``lambda == 0`` is the zero-KD control. It is a runtime skip, not a multiplication:
the trainer builds no KD object, draws no KD randomness and never reads the teacher
columns, so the run is Base TruDi bit for bit.

"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

BLOCK = "guided_distillation"
# ADR 2026-09-23 "KD weighting": p_r is uniform over the chain's steps.
TIMESTEP_DISTRIBUTIONS = ("uniform",)
# ADR 2026-09-23 "teacher target": sigma_E starts from a justified heuristic, the PPO
# teacher's learned std mapped into latent units. At the box centre d(atanh r)/dr = 1,
# so the centre mapping of a per-joint std s_j on a half-range c_j is s_j / c_j; the
# rule takes the mean over joints because T2 fixes S_E = sigma_E^2 I (one scalar).
SMOOTHING_RULES = ("teacher_std_centre",)
DEFAULT_KD_SEED_OFFSET = 7919


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{BLOCK}.{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{BLOCK}.{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{BLOCK}.{name} must be a finite number")
    return result


def _int(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{BLOCK}.{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class TeacherSpec:
    path: str | None
    sha256: str | None
    family: str
    observation_dim: int
    action_dim: int
    joint_order: tuple[str, ...]
    action_term: str
    # Units the teacher was trained under: the env action term's scale and offset,
    # broadcast per joint. Gate G compares them with the live action manager.
    action_scale: tuple[float, ...]
    action_offset: tuple[float, ...]
    loader: str = "ppo_mlp"


@dataclass(frozen=True)
class ExpertSpec:
    """One routed expert, resolved from the teacher manifest (H-E41)."""

    family: str
    path: str
    sha256: str
    task_id: str


@dataclass(frozen=True)
class RoutingSpec:
    """Several experts, one per terrain family, routed by the oracle label (H-E41).

    ``families`` is the locked label order (`trudi.supervision.manifests.ordered_families`): label i
    selects expert i. ``experts`` is empty until `trudi.supervision.guided_kd.resolve_guided_config`
    has read the manifest; gate G refuses an unresolved spec. The shared `TeacherSpec`
    carries the contract every expert must meet; its path, sha256 and family are None.
    """

    manifest: str
    families: tuple[str, ...]
    experts: tuple[ExpertSpec, ...]
    # Per-family sigma_E, in `families` order; None while the rule is unresolved.
    # Diffusion-arm heuristic (ADR 2026-09-23): mean_j(s_j / c_j), one scalar per
    # family. The Gaussian KD term does NOT consume it (H-E70 package-1 review D2).
    smoothing_stds: tuple[float, ...] | None
    # Gaussian arm (H-E70): per-family per-joint teacher action std in latent
    # units, sigma^x_j = sigma_E,k,j / c_j, read from each expert checkpoint by
    # `teacher_action_std` at resolution. `families` x `action_dim`, in label
    # order; None until resolved, and required on the gaussian profile.
    teacher_sigma_latent: tuple[tuple[float, ...], ...] | None = None


@dataclass(frozen=True)
class GuidedKdSettings:
    lambda_: float
    timestep_distribution: str
    delta: float
    smoothing_std: float | None
    smoothing_rule: str | None
    eta_min: float
    a_min: float
    kd_seed_offset: int
    diagnostics_every: int
    teacher: TeacherSpec
    sde_pass: bool
    teacher_action_distance: bool
    distance_huber_delta: float
    # Gaussian arm (H-E70): detach sigma_theta inside the Gaussian KD term so
    # the KL acts on the mean only. Off on the diffusion arm, which never
    # reads it.
    kd_sigma_stopgrad: bool = False
    # None on every single-expert config: that path is unchanged (H-E41).
    routing: RoutingSpec | None = None

    @property
    def active(self) -> bool:
        """True only when the KD term enters the actor update."""
        return self.lambda_ > 0.0


def parse_guided_settings(config: Mapping[str, Any]) -> GuidedKdSettings | None:
    """Return the validated settings, or None when the block is absent."""
    block = config.get(BLOCK)
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(f"{BLOCK} must be a mapping")
    known = {
        "lambda",
        "timestep_distribution",
        "delta",
        "smoothing_std",
        "eta_min",
        "a_min",
        "kd_seed_offset",
        "diagnostics_every",
        "teacher",
        "evaluation",
        "kd_sigma_stopgrad",
        # Written by trudi.supervision.guided_kd.resolve_guided_config: provenance of a resolved rule.
        "smoothing_std_source",
    }
    unknown = sorted(set(block) - known)
    if unknown:
        raise ValueError(f"{BLOCK} has unknown keys {unknown}")
    from scaldp.checkpoints.contracts import refuse_forward_active_kd

    refuse_forward_active_kd(config)
    if config.get("algorithm_profile") not in {
        "canonical_reverse_base",
        "gaussian_reverse_base",
    }:
        # The ADR integrates Candidate A into unmodified Base TruDi, whose reverse
        # profile supplies the trust-region gate U1. The forward alternate has no
        # reverse per-state KL to gate on, and the Gaussian profile supplies the
        # same one-step reverse KL gate.
        raise ValueError(
            f"{BLOCK} requires algorithm_profile canonical_reverse_base or "
            "gaussian_reverse_base"
        )
    kd_sigma_stopgrad = block.get("kd_sigma_stopgrad", False)
    if type(kd_sigma_stopgrad) is not bool:
        raise ValueError(f"{BLOCK}.kd_sigma_stopgrad must be a boolean")
    if bool((config.get("training") or {}).get("diagnostic_value_heads", False)):
        raise ValueError(f"{BLOCK} cannot run beside training.diagnostic_value_heads")
    lambda_ = _finite(block.get("lambda"), "lambda")
    if lambda_ < 0.0:
        raise ValueError(f"{BLOCK}.lambda must be non-negative")
    distribution = block.get("timestep_distribution", "uniform")
    if distribution not in TIMESTEP_DISTRIBUTIONS:
        raise ValueError(
            f"{BLOCK}.timestep_distribution must be one of {TIMESTEP_DISTRIBUTIONS}"
        )
    delta = _finite(block.get("delta"), "delta")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"{BLOCK}.delta must be in (0, 1)")
    raw_smoothing = block.get("smoothing_std")
    smoothing_std: float | None = None
    smoothing_rule: str | None = None
    smoothing_by_family: Mapping[str, Any] | None = None
    if isinstance(raw_smoothing, str):
        if raw_smoothing not in SMOOTHING_RULES:
            raise ValueError(
                f"{BLOCK}.smoothing_std rule must be one of {SMOOTHING_RULES}"
            )
        smoothing_rule = raw_smoothing
    elif isinstance(raw_smoothing, Mapping):
        # Routed runs only: one sigma_E per expert, keyed by family (checked below).
        smoothing_by_family = raw_smoothing
    elif raw_smoothing is None and lambda_ == 0.0:
        # A zero-KD block can carry no teacher-dependent smoothing rule.
        pass
    else:
        smoothing_std = _finite(raw_smoothing, "smoothing_std")
        if smoothing_std <= 0.0:
            raise ValueError(f"{BLOCK}.smoothing_std must be positive")
    eta_min = _finite(block.get("eta_min"), "eta_min")
    a_min = _finite(block.get("a_min"), "a_min")
    if eta_min <= 0.0:
        raise ValueError(f"{BLOCK}.eta_min must be positive")
    if not 0.0 < a_min < 1.0:
        raise ValueError(f"{BLOCK}.a_min must be in (0, 1)")
    kd_seed_offset = _int(
        block.get("kd_seed_offset", DEFAULT_KD_SEED_OFFSET), "kd_seed_offset", minimum=1
    )
    diagnostics_every = _int(block.get("diagnostics_every", 0), "diagnostics_every")

    teacher_block = block.get("teacher")
    if not isinstance(teacher_block, Mapping):
        raise ValueError(f"{BLOCK}.teacher must be a mapping")
    loader = teacher_block.get("loader", "ppo_mlp")
    if not isinstance(loader, str) or loader not in {
        "ppo_mlp",
        "go2_depth_ppo",
        "privileged_ppo",
    }:
        raise ValueError(
            f"{BLOCK}.teacher.loader must be one of ('ppo_mlp', 'go2_depth_ppo', 'privileged_ppo')"
        )
    contract = config.get("contract") or {}
    if loader in {"go2_depth_ppo", "privileged_ppo"} and not isinstance(
        contract, Mapping
    ):
        raise ValueError(f"{BLOCK}.teacher.loader {loader} requires a contract mapping")
    observation_dim = _int(
        teacher_block.get("observation_dim"), "teacher.observation_dim", minimum=1
    )
    action_dim = _int(teacher_block.get("action_dim"), "teacher.action_dim", minimum=1)
    if action_dim != int(contract.get("action_dim", -1)):
        raise ValueError(f"{BLOCK}.teacher.action_dim must equal contract.action_dim")
    joint_order = teacher_block.get("joint_order")
    if (
        not isinstance(joint_order, list)
        or len(joint_order) != action_dim
        or any(not isinstance(name, str) or not name for name in joint_order)
        or len(set(joint_order)) != action_dim
    ):
        raise ValueError(
            f"{BLOCK}.teacher.joint_order must list {action_dim} distinct joint names"
        )
    bounds = (config.get("diffusion") or {}).get("action_bounds")
    if (
        isinstance(bounds, Mapping)
        and "joints" in bounds
        and list(bounds["joints"]) != list(joint_order)
    ):
        raise ValueError(
            f"{BLOCK}.teacher.joint_order disagrees with diffusion.action_bounds.joints"
        )
    routed = "manifest" in teacher_block or "families" in teacher_block
    if contract.get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
        scan_width = 388 if contract["teacher_kind"] == "fwdscan_actor" else 234
        if (
            loader != "ppo_mlp"
            or observation_dim != scan_width
            or contract.get("teacher_observation_dim") != observation_dim
            or contract.get("observation_schema_version") != 2
        ):
            raise ValueError(
                f"{contract['teacher_kind']} requires a {scan_width}-D PPO MLP teacher and schema 2"
            )
    if loader == "go2_depth_ppo":
        if routed:
            raise ValueError(
                f"{BLOCK}.teacher.loader go2_depth_ppo requires a single-expert teacher block"
            )
        if config.get("task_id") not in {
            "Unitree-Go2-Rough-G1Cmd-Depth",
            "Unitree-Go2-Stairs-G1Cmd-Depth",
        }:
            raise ValueError(
                f"{BLOCK}.teacher.loader go2_depth_ppo requires a Go2 depth task_id"
            )
        if contract.get("observation_schema_version") != 2:
            raise ValueError(
                f"{BLOCK}.teacher.loader go2_depth_ppo requires contract.observation_schema_version 2"
            )
        if contract.get("teacher_kind") != "actor_camera":
            raise ValueError(
                f"{BLOCK}.teacher.loader go2_depth_ppo requires contract.teacher_kind actor_camera"
            )
        camera_shape = contract.get("camera_shape")
        if (
            not isinstance(camera_shape, (list, tuple))
            or not camera_shape
            or any(type(size) is not int or size < 1 for size in camera_shape)
        ):
            raise ValueError(
                f"{BLOCK}.teacher.loader go2_depth_ppo requires a positive contract.camera_shape"
            )
        actor_observation_dim = _int(
            contract.get("actor_observation_dim"),
            "teacher.contract.actor_observation_dim",
            minimum=1,
        )
        contract_teacher_dim = _int(
            contract.get("teacher_observation_dim"),
            "teacher.contract.teacher_observation_dim",
            minimum=1,
        )
        expected_teacher_dim = actor_observation_dim + math.prod(camera_shape)
        if (
            observation_dim != contract_teacher_dim
            or contract_teacher_dim != expected_teacher_dim
        ):
            raise ValueError(
                f"{BLOCK}.teacher.observation_dim must equal contract.teacher_observation_dim and "
                "contract.actor_observation_dim + product(contract.camera_shape) for go2_depth_ppo"
            )
    if loader == "privileged_ppo":
        if routed:
            raise ValueError(
                f"{BLOCK}.teacher.loader privileged_ppo requires a single-expert teacher block"
            )
        if config.get("task_id") not in {
            "Unitree-Go2-Rough-G1Cmd-Depth",
            "Unitree-Go2-Stairs-G1Cmd-Depth",
        }:
            raise ValueError(
                f"{BLOCK}.teacher.loader privileged_ppo requires a Go2 depth task_id"
            )
        if contract.get("observation_schema_version") != 2:
            raise ValueError(
                f"{BLOCK}.teacher.loader privileged_ppo requires contract.observation_schema_version 2"
            )
        if contract.get("teacher_kind") != "privileged_critic":
            raise ValueError(
                f"{BLOCK}.teacher.loader privileged_ppo requires contract.teacher_kind privileged_critic"
            )
        contract_critic_dim = _int(
            contract.get("critic_observation_dim"),
            "teacher.contract.critic_observation_dim",
            minimum=1,
        )
        if contract_critic_dim != 1222 or observation_dim != contract_critic_dim:
            raise ValueError(
                f"{BLOCK}.teacher.observation_dim must equal contract.critic_observation_dim and 1222 for privileged_ppo"
            )
    routing: RoutingSpec | None = None
    if routed:
        routing = _parse_routing(
            teacher_block,
            config,
            smoothing_by_family,
            smoothing_rule,
            action_dim,
            require_smoothing=lambda_ > 0.0,
        )
        family = None
        path = None
        sha = None
    else:
        if smoothing_by_family is not None:
            raise ValueError(
                f"{BLOCK}.smoothing_std per family needs a routed teacher block"
            )
        if "experts" in teacher_block:
            raise ValueError(
                f"{BLOCK}.teacher.experts belongs to a routed teacher block"
            )
        family = teacher_block.get("family")
        if family != config.get("terrain_family"):
            raise ValueError(
                f"{BLOCK}.teacher.family must route the run's terrain_family"
            )
        path = teacher_block.get("path")
        if path is not None and (not isinstance(path, str) or not path):
            raise ValueError(f"{BLOCK}.teacher.path must be a non-empty string or null")
        sha = teacher_block.get("sha256")
        if sha is not None and (not isinstance(sha, str) or len(sha) != 64):
            raise ValueError(
                f"{BLOCK}.teacher.sha256 must be a 64-character hex digest or null"
            )
    action_term = teacher_block.get("action_term")
    if not isinstance(action_term, str) or not action_term:
        raise ValueError(f"{BLOCK}.teacher.action_term must name the env action term")

    def per_joint(value: Any, name: str) -> tuple[float, ...]:
        values = value if isinstance(value, list) else [value] * action_dim
        if len(values) != action_dim:
            raise ValueError(
                f"{BLOCK}.teacher.{name} must be a scalar or {action_dim} values"
            )
        return tuple(_finite(item, f"teacher.{name}") for item in values)

    action_scale = per_joint(teacher_block.get("action_scale"), "action_scale")
    action_offset = per_joint(teacher_block.get("action_offset"), "action_offset")
    if any(value == 0.0 for value in action_scale):
        raise ValueError(f"{BLOCK}.teacher.action_scale cannot contain zero")
    teacher = TeacherSpec(
        path=path,
        sha256=sha,
        family=str(family) if family is not None else "routed",
        observation_dim=observation_dim,
        action_dim=action_dim,
        joint_order=tuple(joint_order),
        action_term=action_term,
        action_scale=action_scale,
        action_offset=action_offset,
        loader=loader,
    )

    evaluation = block.get("evaluation") or {}
    if not isinstance(evaluation, Mapping):
        raise ValueError(f"{BLOCK}.evaluation must be a mapping")
    sde_pass = evaluation.get("sde_pass", True)
    teacher_distance = evaluation.get("teacher_action_distance", True)
    if type(sde_pass) is not bool or type(teacher_distance) is not bool:
        raise ValueError(f"{BLOCK}.evaluation flags must be booleans")
    huber = _finite(evaluation.get("huber_delta", 0.25), "evaluation.huber_delta")
    if huber <= 0.0:
        raise ValueError(f"{BLOCK}.evaluation.huber_delta must be positive")
    return GuidedKdSettings(
        lambda_=lambda_,
        timestep_distribution=str(distribution),
        delta=delta,
        smoothing_std=smoothing_std,
        smoothing_rule=smoothing_rule,
        eta_min=eta_min,
        a_min=a_min,
        kd_seed_offset=kd_seed_offset,
        diagnostics_every=diagnostics_every,
        teacher=teacher,
        sde_pass=sde_pass,
        teacher_action_distance=teacher_distance,
        distance_huber_delta=huber,
        kd_sigma_stopgrad=kd_sigma_stopgrad,
        routing=routing,
    )


# The terrain_family of the one grid whose columns span several experts' domains
# (`trudi.tasks`: `Unitree-G1-Rough` is family "mixed").
ROUTED_TERRAIN_FAMILY = "mixed"


def _parse_routing(
    teacher_block: Mapping[str, Any],
    config: Mapping[str, Any],
    smoothing_by_family: Mapping[str, Any] | None,
    smoothing_rule: str | None,
    action_dim: int,
    *,
    require_smoothing: bool = True,
) -> RoutingSpec:
    """The routed teacher block: a manifest plus the families it serves (H-E41)."""
    from scaldp.tasks import ordered_families

    for key in ("path", "sha256", "family"):
        if teacher_block.get(key) is not None:
            raise ValueError(
                f"{BLOCK}.teacher.{key} belongs to a single-expert block; a routed block "
                "names its experts through teacher.manifest and teacher.families"
            )
    manifest = teacher_block.get("manifest")
    if not isinstance(manifest, str) or not manifest:
        raise ValueError(f"{BLOCK}.teacher.manifest must name the teacher manifest")
    families = teacher_block.get("families")
    h1a = (config.get("recipe_parameters") or {}).get("scope") == "h1a"
    if (
        not isinstance(families, list)
        or len(families) < (1 if h1a else 2)
        or any(not isinstance(name, str) or not name for name in families)
    ):
        raise ValueError(
            f"{BLOCK}.teacher.families must list at least two terrain families"
        )
    ordered = ordered_families(families)
    if tuple(families) != ordered:
        raise ValueError(
            f"{BLOCK}.teacher.families must be in the locked label order {list(ordered)}"
        )
    if config.get("terrain_family") != ROUTED_TERRAIN_FAMILY and not (
        h1a and len(ordered) == 1 and config.get("terrain_family") == ordered[0]
    ):
        raise ValueError(
            f"a routed {BLOCK} block trains on the mixed grid (terrain_family "
            f"{ROUTED_TERRAIN_FAMILY!r})"
        )
    raw_experts = teacher_block.get("experts")
    experts: tuple[ExpertSpec, ...] = ()
    if raw_experts is not None:
        if not isinstance(raw_experts, Mapping) or list(raw_experts) != list(ordered):
            raise ValueError(
                f"{BLOCK}.teacher.experts must map every family, in label order"
            )
        resolved = []
        for name in ordered:
            entry = raw_experts[name]
            if not isinstance(entry, Mapping):
                raise ValueError(f"{BLOCK}.teacher.experts.{name} must be a mapping")
            path = entry.get("path")
            sha = entry.get("sha256")
            task_id = entry.get("task_id")
            if not isinstance(path, str) or not path:
                raise ValueError(
                    f"{BLOCK}.teacher.experts.{name}.path must be a non-empty string"
                )
            if not isinstance(sha, str) or len(sha) != 64:
                raise ValueError(
                    f"{BLOCK}.teacher.experts.{name}.sha256 must be a 64-character hex digest"
                )
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(
                    f"{BLOCK}.teacher.experts.{name}.task_id must name the expert's task"
                )
            resolved.append(
                ExpertSpec(family=name, path=path, sha256=sha, task_id=task_id)
            )
        experts = tuple(resolved)
    smoothing_stds: tuple[float, ...] | None = None
    if smoothing_by_family is not None:
        if list(smoothing_by_family) != list(ordered):
            raise ValueError(
                f"{BLOCK}.smoothing_std must give one value per family, in label order"
            )
        values = []
        for name in ordered:
            value = _finite(smoothing_by_family[name], f"smoothing_std.{name}")
            if value <= 0.0:
                raise ValueError(f"{BLOCK}.smoothing_std.{name} must be positive")
            values.append(value)
        smoothing_stds = tuple(values)
    elif smoothing_rule is None and require_smoothing:
        raise ValueError(
            f"a routed {BLOCK} block needs sigma_E per expert: the rule "
            f"{SMOOTHING_RULES[0]!r} or one value per family"
        )
    # H-E70: the Gaussian KD term's per-family per-joint teacher std in latent
    # units, written by `resolve_guided_config` from the expert checkpoints.
    raw_sigma_latent = teacher_block.get("teacher_sigma_latent")
    teacher_sigma_latent: tuple[tuple[float, ...], ...] | None = None
    if raw_sigma_latent is not None:
        if not isinstance(raw_sigma_latent, Mapping) or list(raw_sigma_latent) != list(
            ordered
        ):
            raise ValueError(
                f"{BLOCK}.teacher.teacher_sigma_latent must map every family, in label order"
            )
        rows = []
        for name in ordered:
            row = raw_sigma_latent[name]
            if not isinstance(row, list) or len(row) != action_dim:
                raise ValueError(
                    f"{BLOCK}.teacher.teacher_sigma_latent.{name} must list "
                    f"{action_dim} per-joint values"
                )
            values = [_finite(value, f"teacher_sigma_latent.{name}") for value in row]
            if any(value <= 0.0 for value in values):
                raise ValueError(
                    f"{BLOCK}.teacher.teacher_sigma_latent.{name} must be positive"
                )
            rows.append(tuple(values))
        teacher_sigma_latent = tuple(rows)
    # An unresolved gaussian table is NOT a parse error: config loading runs
    # before the launcher resolves the checkpoints. The fail-closed point is
    # `GaussianKdLoss.__init__`, which refuses to build without the table --
    # the same pattern as the diffusion arm's unresolved smoothing_std rule.
    return RoutingSpec(
        manifest=manifest,
        families=ordered,
        experts=experts,
        smoothing_stds=smoothing_stds,
        teacher_sigma_latent=teacher_sigma_latent,
    )


__all__ = [
    "BLOCK",
    "ExpertSpec",
    "ROUTED_TERRAIN_FAMILY",
    "RoutingSpec",
    "GuidedKdSettings",
    "SMOOTHING_RULES",
    "TIMESTEP_DISTRIBUTIONS",
    "TeacherSpec",
    "parse_guided_settings",
]

# Preserve historical lookup paths for serialized classes and functions.
_finite.__module__ = "scaldp.supervision.config"
_int.__module__ = "scaldp.supervision.config"
TeacherSpec.__module__ = "scaldp.supervision.config"
ExpertSpec.__module__ = "scaldp.supervision.config"
RoutingSpec.__module__ = "scaldp.supervision.config"
GuidedKdSettings.__module__ = "scaldp.supervision.config"
parse_guided_settings.__module__ = "scaldp.supervision.config"
_parse_routing.__module__ = "scaldp.supervision.config"


def parse_depth_am_teacher_settings(config: Mapping[str, Any]):
    """Use the same PPO gate contract for AM collection and guided KD.

    The synthetic zero-KD declaration constructs only settings for TeacherGate;
    it is never added to the student config or learner, and creates no KD loss.
    """
    teacher = (config.get("action_matching") or {}).get("teacher")
    if not isinstance(teacher, Mapping):
        raise ValueError("depth action_matching requires a teacher contract")
    families = tuple((config.get("student") or {}).get("families") or ())
    if (
        teacher.get("manifest") != config.get("teacher_manifest")
        or tuple(teacher.get("families") or ()) != families
    ):
        raise ValueError(
            "action_matching teacher source/families disagree with manifest/student"
        )
    settings = parse_guided_settings(
        {
            **config,
            "guided_distillation": {
                "lambda": 0.0,
                "delta": 0.02,
                "eta_min": 1e-4,
                "a_min": 0.8,
                "teacher": teacher,
                "evaluation": {"teacher_action_distance": True},
            },
        }
    )
    if (
        settings is None
        or settings.routing is None
        or settings.teacher.loader != "ppo_mlp"
    ):
        raise ValueError("depth action matching requires routed PPO MLP teachers")
    return settings
