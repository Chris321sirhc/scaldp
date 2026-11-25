"""Scope: Frozen Base/depth/student versioned contracts and admission; stdlib-only apart from torch-free bounds validation.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Schema-1/2 constants and format/profile tuples; mappings only.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

from scaldp.observations.depth_encoder_ids import (
    ENCODER_LATENT_DIMS,
    ENCODER_PHP,
    ENCODER_V1,
)
import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable
from scaldp.actions.bounds import normalized_action_bounds

CANONICAL_PROFILE = "canonical_reverse_base"
FORWARD_PROFILE = "forward_trajectory_kl_base"
# H-E70: the Candidate A engine on a tanh-Gaussian actor (scope.md section 2).
# The trust region stays the reverse trajectory KL's one-step form; only the
# policy class and the KD term differ from the canonical profile.
GAUSSIAN_PROFILE = "gaussian_reverse_base"
LEGACY_FORMAT_VERSIONS = frozenset({1, 2})
DEPTH_TASK_ID = "Unitree-Go2-Rough-G1Cmd-Depth"
DEPTH_TASK_IDS = frozenset({DEPTH_TASK_ID, "Unitree-Go2-Stairs-G1Cmd-Depth"})
_DEPTH_CAMERA_SHAPE = [1, 58, 87]
_DEPTH_CONTRACT_V1 = {
    "actor_observation_dim": 47,
    "critic_observation_dim": 261,
    "action_dim": 12,
    "control_frequency_hz": 50,
    "observation_schema_version": 1,
    "teacher_observation_dim": 234,
    "camera_shape": _DEPTH_CAMERA_SHAPE,
}
_DEPTH_CONTRACT = {
    "actor_observation_dim": 47,
    "critic_observation_dim": 1222,
    "action_dim": 12,
    "control_frequency_hz": 50,
    "observation_schema_version": 2,
    "teacher_observation_dim": 5093,
    "teacher_kind": "actor_camera",
    "forward_scan_rays": 961,
    "camera_shape": _DEPTH_CAMERA_SHAPE,
}
_DEPTH_PERCEPTION = {
    "sensor": "front_depth",
    "near": 0.3,
    "far": 3.0,
    "fovy": 58.0,
    "latency_steps": 7,
    "parent_body": "robot/base_link",
    "pos": [0.350, 0.0, 0.100],
    "quat": [0.6472, 0.2848, -0.2848, -0.6472],
    "storage_dtype": "float32",
    "camera_noise": {
        "kind": "gaussian",
        "units": "normalized",
        "mean": 0.0,
        "std": 0.0115470054,
    },
    "camera_clip": [-0.5, 0.5],
}
_DEPTH_PERCEPTION_V1 = {
    key: value
    for key, value in _DEPTH_PERCEPTION.items()
    if key not in ("camera_noise", "camera_clip")
}
_DEPTH_ENCODER = {
    "kind": "conv_elu_gap_v1",
    "proprio_dim": 47,
    "camera_shape": _DEPTH_CAMERA_SHAPE,
    "channels": [1, 16, 32, 64],
    "kernels": [5, 3, 3],
    "strides": [2, 2, 2],
    "padding": 0,
    "latent_dim": 64,
    "fusion_dim": 111,
}

_DEPTH_CONTRACT_PRIVILEGED_TEACHER = {
    "teacher_observation_dim": 1222,
    "teacher_kind": "privileged_critic",
}

_DEPTH_ENCODER_PHP = {
    "kind": ENCODER_PHP,
    "proprio_dim": 47,
    "camera_shape": _DEPTH_CAMERA_SHAPE,
    "channels": [1, 16, 32, 64],
    "kernels": [5, 3, 3],
    "strides": [2, 2, 2],
    "padding": [2, 1, 1],
    "projection": [64, 32],
    "activation": "elu",
    "latent_dim": 32,
    "fusion_dim": 79,
}

_DEPTH_ENCODERS = {ENCODER_V1: _DEPTH_ENCODER, ENCODER_PHP: _DEPTH_ENCODER_PHP}


@dataclass(frozen=True)
class BaseProfile:
    name: str
    format_version: int
    trainer_factory: Callable[[Mapping[str, Any], int, str | Any], Any] | None = None
    config_validator: Callable[[Mapping[str, Any]], None] | None = None
    evaluator_only_legacy: bool = False


def _validate_canonical_config(config: Mapping[str, Any]) -> None:
    if config.get("algorithm_profile") != CANONICAL_PROFILE:
        raise ValueError(f"Base trainer config requires profile {CANONICAL_PROFILE!r}")


def _validate_forward_config(config: Mapping[str, Any]) -> None:
    if config.get("algorithm_profile") != FORWARD_PROFILE:
        raise ValueError(f"Base trainer config requires profile {FORWARD_PROFILE!r}")
    diffusion = config.get("diffusion")
    if not isinstance(diffusion, Mapping):
        raise ValueError("forward_trajectory_kl_base requires diffusion config")
    if diffusion.get("kl_action_rep") != 1:
        raise ValueError("forward_trajectory_kl_base requires kl_action_rep: 1")

    refuse_forward_active_kd(config)


def refuse_forward_active_kd(config: Mapping[str, Any]) -> None:
    """Refuse the unsupported forward/KD combination before learner construction."""
    guided = config.get("guided_distillation")
    if config.get("algorithm_profile") != FORWARD_PROFILE or not isinstance(
        guided, Mapping
    ):
        return
    weight = guided.get("lambda", 0.0)
    if not isinstance(weight, (int, float)) or isinstance(weight, bool):
        raise ValueError(
            "algorithm_profile forward_trajectory_kl_base requires numeric guided_distillation.lambda"
        )
    if weight > 0.0:
        raise ValueError(
            "algorithm_profile forward_trajectory_kl_base cannot use active "
            "guided_distillation.lambda > 0"
        )


def _validate_gaussian_config(config: Mapping[str, Any]) -> None:
    if config.get("algorithm_profile") != GAUSSIAN_PROFILE:
        raise ValueError(
            f"Gaussian trainer config requires profile {GAUSSIAN_PROFILE!r}"
        )
    diffusion = config.get("diffusion")
    if not isinstance(diffusion, Mapping):
        raise ValueError(
            f"{GAUSSIAN_PROFILE} requires a diffusion block for the shared "
            "action box and dual settings"
        )
    if "eta_max_fraction" in diffusion or "eta_min" in diffusion:
        # The recorded structural difference: no eta, no H-E47 bound.
        raise ValueError(
            f"{GAUSSIAN_PROFILE} must not set diffusion eta keys; "
            "the Gaussian actor has no denoising schedule"
        )


_PROFILES = {
    CANONICAL_PROFILE: BaseProfile(
        CANONICAL_PROFILE, 3, config_validator=_validate_canonical_config
    ),
    FORWARD_PROFILE: BaseProfile(
        FORWARD_PROFILE, 4, config_validator=_validate_forward_config
    ),
    GAUSSIAN_PROFILE: BaseProfile(
        GAUSSIAN_PROFILE, 5, config_validator=_validate_gaussian_config
    ),
}
_IDENTITIES = {(p.format_version, p.name): p for p in _PROFILES.values()}
_IDENTITIES[(5, CANONICAL_PROFILE)] = BaseProfile(
    CANONICAL_PROFILE, 5, config_validator=_validate_canonical_config
)


def depth_checkpoint_schemas(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate the explicit Go2 depth contract and return its frozen schemas."""
    if config.get("task_id") not in DEPTH_TASK_IDS:
        raise ValueError("format-5 checkpoints require the explicit Go2 depth task")
    profile_name = config.get("algorithm_profile")
    from scaldp.observations.inputs import actor_camera_shape

    reads_camera = actor_camera_shape(config) is not None
    encoder_kind = config_depth_encoder_kind(config)
    if profile_name == GAUSSIAN_PROFILE and reads_camera:
        # PF6b: the tanh-Gaussian comparison student reads depth through the
        # shared encoder only; no pre-PF6 Gaussian depth checkpoint exists.
        if encoder_kind != ENCODER_PHP:
            raise ValueError(
                f"{GAUSSIAN_PROFILE} depth checkpoints require network.depth_encoder: {ENCODER_PHP}"
            )
    elif profile_name not in (CANONICAL_PROFILE, GAUSSIAN_PROFILE):
        raise ValueError("depth checkpoints require canonical_reverse_base")
    contract = config.get("contract")
    if (
        not isinstance(contract, Mapping)
        or type(contract.get("observation_schema_version")) is not int
    ):
        raise ValueError("depth checkpoint requires an explicit observation schema")
    version = contract["observation_schema_version"]
    expected_contract = {1: _DEPTH_CONTRACT_V1, 2: _DEPTH_CONTRACT}.get(version)
    expected_perception = {1: _DEPTH_PERCEPTION_V1, 2: _DEPTH_PERCEPTION}.get(version)
    if expected_contract is None:
        raise ValueError("depth checkpoint observation schema must be 1 or 2")
    if version == 2 and contract.get("teacher_kind") == "privileged_critic":
        # PF4c (privfb): a privileged-teacher student checkpoints under its own
        # teacher pair. A mismatched pair (kind/width) still falls through to
        # the frozen contract below and fails closed.
        expected_contract = {**expected_contract, **_DEPTH_CONTRACT_PRIVILEGED_TEACHER}
    elif version == 2 and contract.get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
        expected_contract = {
            **expected_contract,
            "teacher_kind": contract["teacher_kind"],
            "teacher_observation_dim": 388 if contract["teacher_kind"] == "fwdscan_actor" else 234,
        }
    if not isinstance(contract, Mapping) or any(
        (type(contract.get(key)) is not int or contract.get(key) != value)
        if isinstance(value, int)
        else contract.get(key) != value
        for key, value in expected_contract.items()
    ):
        raise ValueError("depth checkpoint observation contract mismatch")
    if version == 1 and any(
        key in contract for key in ("teacher_kind", "forward_scan_rays")
    ):
        raise ValueError(
            "historical depth schema 1 cannot carry schema-2 contract fields"
        )
    perception = config.get("perception")
    if not isinstance(perception, Mapping):
        raise ValueError("depth checkpoint requires its complete perception contract")
    if version == 1 and any(
        key in perception for key in ("camera_noise", "camera_clip")
    ):
        raise ValueError(
            "historical depth schema 1 cannot carry schema-2 camera metadata"
        )
    for key, expected in expected_perception.items():
        actual = perception.get(key)
        if isinstance(expected, list) and isinstance(actual, (list, tuple)):
            actual = list(actual)
        if actual != expected:
            raise ValueError(f"depth checkpoint perception.{key} mismatch")
    schemas = {
        "observation_schema": {
            "version": version,
            "task_id": config["task_id"],
            "robot": "go2",
            **copy.deepcopy(dict(expected_contract)),
            "transport_dim": 5093,
            "normalized_range": [-0.5, 0.5],
            "storage_dtype": "float32",
            "perception": copy.deepcopy(dict(perception)),
            **(
                {
                    "groups": {
                        "actor": [47],
                        "camera": copy.deepcopy(_DEPTH_CAMERA_SHAPE),
                        "critic": [1222],
                    }
                }
                if version == 2
                else {}
            ),
        },
        "actor_normalizer_schema": {
            "version": 1,
            "kind": "proprio_camera_identity",
            "statistic_width": 47,
            "camera_shape": copy.deepcopy(_DEPTH_CAMERA_SHAPE),
            "eps": 0.01,
            "chan_delta": str(
                (config.get("training") or {}).get("normalizer_chan_delta", "pre")
            ),
        },
        "depth_encoder": copy.deepcopy(_DEPTH_ENCODERS[encoder_kind]),
    }
    if not reads_camera:
        schemas["observation_schema"]["transport_dim"] = 47
        schemas["observation_schema"]["actor_inputs"] = list(contract["actor_inputs"])
        schemas["observation_schema"]["groups"].pop("camera", None)
        schemas["actor_normalizer_schema"] = {
            "version": 1, "kind": "EmpiricalNormalizer", "statistic_width": 47,
            "eps": 0.01,
            "chan_delta": str((config.get("training") or {}).get("normalizer_chan_delta", "pre")),
        }
        # The schema API represents absence as None; payload writers still
        # omit the encoder architecture entirely for a blind actor.
        schemas["depth_encoder"] = None
    return schemas


def checkpoint_format_for_config(config: Mapping[str, Any]) -> int:
    """Resolve the payload version without promoting historical flat formats."""
    profile_name = config.get("algorithm_profile")
    if not isinstance(profile_name, str):
        raise ValueError("Base trainer config requires algorithm_profile")
    profile = get_base_profile(profile_name)
    if config.get("task_id") in DEPTH_TASK_IDS:
        depth_checkpoint_schemas(config)
        return 5
    contract = config.get("contract")
    if isinstance(contract, Mapping) and contract.get("camera_shape") is not None:
        raise ValueError("camera observations require the explicit depth task id")
    return profile.format_version


def _checkpoint_version(payload: Mapping[str, Any]) -> int:
    raw = payload.get("format_version", 1)
    if type(raw) is not int:
        raise ValueError("C-TruDi checkpoint format_version must be an integer")
    if raw > _max_supported_format_version():
        raise ValueError(f"unknown future C-TruDi checkpoint format_version {raw}")
    if raw < 1:
        raise ValueError(f"unsupported C-TruDi checkpoint format_version {raw}")
    return raw


def validate_base_checkpoint_payload(payload: Mapping[str, Any]) -> BaseProfile:
    """Validate dispatch identity without importing or constructing PyTorch code.

    Legacy v1/v2 payloads must have no profile and are evaluator-only. Current
    v3 payloads must identify both the payload and resolved config as canonical.
    """
    version = _checkpoint_version(payload)
    profile = payload.get("profile")
    resolved_config = payload.get("resolved_config")
    if version in LEGACY_FORMAT_VERSIONS:
        if isinstance(resolved_config, Mapping) and (
            resolved_config.get("task_id") in DEPTH_TASK_IDS
            or (
                isinstance(resolved_config.get("contract"), Mapping)
                and "camera_shape" in resolved_config["contract"]
            )
        ):
            raise ValueError("depth checkpoints cannot use legacy formats")
        if profile is not None:
            raise ValueError(
                f"legacy format-{version} C-TruDi payload must omit profile"
            )
        return BaseProfile(
            f"legacy_reverse_v{version}", version, evaluator_only_legacy=True
        )

    if not isinstance(profile, str):
        raise ValueError("checkpoint profile is required for non-legacy format")
    identity = _IDENTITIES.get((version, profile))
    if identity is None:
        raise ValueError(
            f"unknown checkpoint identity/profile ({version}, {profile!r})"
        )
    if not isinstance(resolved_config, Mapping):
        raise ValueError("non-legacy C-TruDi checkpoint requires resolved_config")
    if resolved_config.get("algorithm_profile") != identity.name:
        raise ValueError("checkpoint and resolved_config profile identities differ")
    # Format 5 has two producers. Canonical v5 is the Go2 depth identity, so
    # validate its task contract even when its task_id is absent or malformed.
    # Gaussian v5 is valid on non-depth tasks, and (PF6b) on the Go2 depth tasks
    # through the shared encoder, where it carries the same depth schemas.
    is_depth = resolved_config.get("task_id") in DEPTH_TASK_IDS or (
        isinstance(resolved_config.get("contract"), Mapping)
        and resolved_config["contract"].get("camera_shape") is not None
    )
    if (version, profile) == (5, CANONICAL_PROFILE) or (
        (version, profile) == (5, GAUSSIAN_PROFILE) and is_depth
    ):
        schemas = depth_checkpoint_schemas(resolved_config)
        if any(
            payload.get(key) != schemas[key]
            for key in ("observation_schema", "actor_normalizer_schema")
        ):
            raise ValueError("checkpoint depth schemas disagree with resolved_config")
        architecture = payload.get("score_architecture")
        recorded = (
            architecture.get("depth_encoder")
            if isinstance(architecture, Mapping)
            else None
        )
        if recorded != schemas.get("depth_encoder"):
            # The architecture record selects the encoder; a config that names
            # another one is refused here rather than at a tensor-shape error.
            recorded_kind = (
                recorded.get("kind") if isinstance(recorded, Mapping) else None
            )
            raise ValueError(
                f"checkpoint depth encoder {recorded_kind!r} does not match the encoder its "
                f"resolved_config selects ({(schemas['depth_encoder'] or {}).get('kind')!r}); "
                "checkpoint depth score architecture mismatch"
            )
    elif is_depth:
        raise ValueError("depth checkpoints require format 5")
    # W-0f 5.4: a scaled checkpoint cannot pose as an unscaled one at dispatch level.
    # Payloads written before action_bounds existed (every checkpoint so far) carry
    # the key nowhere and validate unchanged, resolving to 1.0.
    declared = payload.get("action_bounds")
    resolved = checkpoint_action_bounds(payload)
    if (version, profile) == (5, CANONICAL_PROFILE) and (
        declared is None or not isinstance(resolved, Mapping)
    ):
        raise ValueError("depth checkpoints require explicit union action bounds")
    if declared is not None and normalized_action_bounds(
        declared
    ) != normalized_action_bounds(resolved):
        raise ValueError("checkpoint action_bounds disagrees with resolved_config")
    return identity


def checkpoint_action_bounds(payload: Mapping[str, Any]) -> float | dict[str, Any]:
    """The action bounds a payload trains under; 1.0 when nothing declares any.

    Reads ``resolved_config`` because that is what reconstructs the actor; the
    payload's top-level twin key exists to be checked against this. Torch-free like
    the rest of this module: payload inspection happens before any trainer import.
    Returns a float for a uniform bound and the `b`/`c` mapping for a per-joint one.
    """
    resolved = payload.get("resolved_config")
    diffusion = resolved.get("diffusion") if isinstance(resolved, Mapping) else None
    if not isinstance(diffusion, Mapping):
        return 1.0
    bounds = diffusion.get("action_bounds", 1.0)
    return dict(bounds) if isinstance(bounds, Mapping) else float(bounds)


def _max_supported_format_version() -> int:
    return max(version for version, _ in _IDENTITIES)


def get_base_profile(name: str) -> BaseProfile:
    """Return the registered Base profile or fail closed."""
    try:
        return _PROFILES[name]
    except KeyError as error:
        raise ValueError(f"unknown Base TruDi profile {name!r}") from error


STUDENT_ROUTING_MODES = ("oracle", "learned")
# Version of the student checkpoint payload ({"format_version", "student", "metadata"}).
# Bump only on a breaking change to that shape; the metadata contract itself is
# validated field-by-field and carries no version of its own.
STUDENT_CHECKPOINT_FORMAT_VERSION = 1
_STUDENT_METADATA_FIELDS = ("families", "observation_dim", "action_dim", "routing_mode")


def validate_student_checkpoint_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_families: Sequence[str],
    expected_observation_dim: int,
    expected_action_dim: int,
) -> None:
    """Validate the small contract shared by a student and its checkpoint metadata."""
    if not isinstance(metadata, Mapping):
        raise ValueError("student checkpoint metadata must be a mapping")

    for field in _STUDENT_METADATA_FIELDS:
        if field not in metadata:
            raise ValueError(f"student checkpoint metadata missing field '{field}'")

    families = metadata["families"]
    if (
        not isinstance(families, (list, tuple))
        or not families
        or any(type(family) is not str or not family for family in families)
    ):
        raise ValueError(
            "student checkpoint metadata field 'families' must be a non-empty ordered sequence of strings"
        )
    if len(set(families)) != len(families):
        raise ValueError(
            "student checkpoint metadata field 'families' contains duplicates"
        )
    if tuple(families) != tuple(expected_families):
        raise ValueError(
            "student checkpoint metadata families do not match the instantiated order"
        )

    for field, expected in (
        ("observation_dim", expected_observation_dim),
        ("action_dim", expected_action_dim),
    ):
        value = metadata[field]
        if type(value) is not int or value <= 0:
            raise ValueError(
                f"student checkpoint metadata field '{field}' must be a positive integer"
            )
        if value != expected:
            raise ValueError(
                f"student checkpoint metadata field '{field}' does not match the student"
            )

    routing_mode = metadata["routing_mode"]
    if type(routing_mode) is not str or routing_mode not in STUDENT_ROUTING_MODES:
        raise ValueError(
            "student checkpoint metadata field 'routing_mode' must be exactly 'oracle' or 'learned'"
        )


__all__ = [
    "refuse_forward_active_kd",
    "BaseProfile",
    "_validate_canonical_config",
    "_validate_forward_config",
    "_validate_gaussian_config",
    "depth_checkpoint_schemas",
    "checkpoint_format_for_config",
    "_checkpoint_version",
    "validate_base_checkpoint_payload",
    "checkpoint_action_bounds",
    "_max_supported_format_version",
    "get_base_profile",
    "validate_student_checkpoint_metadata",
    "CANONICAL_PROFILE",
    "FORWARD_PROFILE",
    "GAUSSIAN_PROFILE",
    "LEGACY_FORMAT_VERSIONS",
    "DEPTH_TASK_ID",
    "DEPTH_TASK_IDS",
    "_DEPTH_CAMERA_SHAPE",
    "_DEPTH_CONTRACT_V1",
    "_DEPTH_CONTRACT",
    "_DEPTH_PERCEPTION",
    "_DEPTH_PERCEPTION_V1",
    "_DEPTH_ENCODER",
    "_PROFILES",
    "_IDENTITIES",
    "STUDENT_ROUTING_MODES",
    "STUDENT_CHECKPOINT_FORMAT_VERSION",
    "_STUDENT_METADATA_FIELDS",
]


def config_depth_encoder_kind(config: Mapping[str, Any]) -> str:
    """The encoder schema id a config selects; absent means the original encoder.

    New configs select ``php_small_v1`` explicitly with ``network.depth_encoder``.
    """
    network = config.get("network")
    kind = (
        network.get("depth_encoder", ENCODER_V1)
        if isinstance(network, Mapping)
        else ENCODER_V1
    )
    if kind not in ENCODER_LATENT_DIMS:
        raise ValueError(
            f"network.depth_encoder {kind!r} is not a known depth encoder "
            f"{sorted(ENCODER_LATENT_DIMS)}"
        )
    return kind


def depth_encoder_schema(kind: str) -> dict[str, Any]:
    """The checkpoint architecture record for encoder ``kind`` (a fresh copy)."""
    return copy.deepcopy(_DEPTH_ENCODERS[kind])


def base_score_architecture(config: dict[str, Any]) -> dict[str, Any]:
    network = config.get("network", {})
    architecture = {
        # These are the pre-architecture-record defaults used by old resolved
        # configs. Do not inherit the current reference-aligned shared config here.
        "actor_layers": int(network.get("actor_layers", 3)),
        "score_activation": str(network.get("score_activation", "silu")),
        "time_embedding": str(network.get("time_embedding", "sinusoidal")),
        "score_output_clip": network.get("score_output_clip"),
    }
    from scaldp.observations.inputs import actor_camera_shape

    if actor_camera_shape(config) is not None:
        architecture["depth_encoder"] = depth_checkpoint_schemas(config)[
            "depth_encoder"
        ]
    return architecture


def validate_base_restore(payload, config, profile_name, *, load_training_state=True):
    """Pure restore admission shared with trainer assembly, in historical order."""
    import torch

    if "inference_only" in payload:
        raise ValueError("inference-only checkpoint is non-resumable; resume from the original full checkpoint")
    profile = validate_base_checkpoint_payload(payload)
    if payload.get("resolved_config", {}).get("contract", {}).get("actor_reads_camera") != config.get("contract", {}).get("actor_reads_camera"):
        raise ValueError("resume refuses an actor input change")
    legacy = profile.evaluator_only_legacy
    if not legacy:
        from scaldp.observations.history import history_resume_guard

        history_resume_guard(payload.get("resolved_config"), config)
    if not legacy and (
        profile.name != profile_name or config.get("algorithm_profile") != profile.name
    ):
        raise ValueError(f"current trainer is not {profile.name}")
    if legacy and load_training_state:
        raise RuntimeError(
            "refusing to resume training from a legacy C-TruDi checkpoint "
            f"(format_version {payload.get('format_version', 1)}); legacy payloads "
            "are evaluation-only. Start a fresh canonical_reverse_base run."
        )
    if not legacy:
        # CW-46 (version, profile) identity: only the depth producer's v5
        # payloads carry the depth schemas; the Gaussian arm's v5 payload is
        # validated by its own profile identity instead.
        is_depth_v5 = (
            profile.format_version == 5 and config.get("task_id") in DEPTH_TASK_IDS
        )
        if is_depth_v5:
            schemas = depth_checkpoint_schemas(config)
            for key in ("observation_schema", "actor_normalizer_schema"):
                if payload.get(key) != schemas[key]:
                    raise ValueError(f"checkpoint {key} does not match loading config")
            contract = schemas["observation_schema"]
            normalizer_widths = {
                "actor_normalizer": contract["actor_observation_dim"],
                "critic_normalizer": contract["critic_observation_dim"],
            }
            for key, width in normalizer_widths.items():
                state = payload.get(key)
                expected = {"mean": (width,), "var": (width,), "count": ()}
                if not isinstance(state, Mapping) or any(
                    not isinstance(state.get(name), torch.Tensor)
                    or tuple(state[name].shape) != shape
                    for name, shape in expected.items()
                ):
                    raise ValueError(
                        f"depth checkpoint {key} statistics have the wrong shape"
                    )
        checkpoint_architecture = payload.get("score_architecture")
        if checkpoint_architecture is None:
            # Architecture records were added after the first G1 runs. Reconstruct
            # those records from their resolved config, using the historical graph
            # defaults for keys that did not exist yet.
            checkpoint_architecture = base_score_architecture(
                config
                if payload.get("resolved_config") is None
                else payload["resolved_config"]
            )
        loading_architecture = base_score_architecture(config)
        if checkpoint_architecture != loading_architecture:
            raise ValueError(
                "score architecture mismatch: "
                f"checkpoint={checkpoint_architecture!r}, loading={loading_architecture!r}"
            )
    return profile


# Relative slack on the eta margins in `snapshot_schedule`: several float32 ulps
# (eps 1.19e-7), far below any margin a config sets.
SCHEDULE_MARGIN_RTOL = 1e-6


def resolve_eta_bounds(
    eta_max_fraction: float | None, eta_min: float | None, initial_std: float
) -> tuple[float, float] | None:
    """The H-E47 eta bound as ``(lower, upper)``, or None when off.

    Both settings or neither: a one-sided bound is refused rather than defaulted, so a
    config that sets one key by mistake dies at construction. The upper bound is a
    fraction of the prior variance, ``initial_std**2``, which is how the Candidate A
    guard (`snapshot_schedule`, a_min) states its own margin.
    """
    if eta_max_fraction is None and eta_min is None:
        return None
    if eta_max_fraction is None or eta_min is None:
        raise ValueError("eta_max_fraction and eta_min must be set together")
    fraction = float(eta_max_fraction)
    lower = float(eta_min)
    if not (math.isfinite(fraction) and 0.0 < fraction < 1.0):
        raise ValueError("eta_max_fraction must be in (0, 1)")
    if not (math.isfinite(lower) and lower > 0.0):
        raise ValueError("eta_min must be positive")
    upper = fraction * float(initial_std) ** 2
    if lower >= upper:
        raise ValueError("eta_min must be below eta_max_fraction * initial_std**2")
    return lower, upper


def check_eta_bounds_against_guard(
    eta_bounds: tuple[float, float] | None, guided_settings: Any, initial_std: float
) -> None:
    """Refuse an actor eta bound the Candidate A snapshot guard would reject.

    `snapshot_schedule` raises when eta leaves [eta_min, (1 - a_min) * prior]. A bound
    looser than that would let a run abort mid-training exactly as `7364506_0` did;
    this moves the failure to construction. Applies to both arms, since the no-KD
    control carries the same block at lambda 0.
    """
    if eta_bounds is None or guided_settings is None:
        return

    lower, upper = eta_bounds
    guard_upper = (1.0 - guided_settings.a_min) * initial_std**2
    if upper > guard_upper * (1.0 + SCHEDULE_MARGIN_RTOL):
        raise ValueError(
            f"diffusion.eta_max_fraction bounds eta at {upper}, above the "
            f"guided_distillation.a_min margin {guard_upper}"
        )
    if lower < guided_settings.eta_min * (1.0 - SCHEDULE_MARGIN_RTOL):
        raise ValueError(
            f"diffusion.eta_min {lower} is below guided_distillation.eta_min {guided_settings.eta_min}"
        )
