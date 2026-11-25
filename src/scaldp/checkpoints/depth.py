"""Scope: Native depth stamps and existing DAgger payload/schema validation.
Non-goals: No actor, teacher or trainer construction; no broader task admission.
Shapes: Preserve actor47, camera1x58x87, action12 and recorded critic widths.
Dtype/device: Schema values remain JSON facts; this module allocates no tensors.
RNG: Schema construction and validation draw no random values.
Gradients: No learned state is read into a module or updated here.
State identity: Keep native stamp fields, schema versions and DAgger payload keys.
Configuration: Explicit config or config_root, with the historical checkout default.
"""

from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path
import yaml
from scaldp.observations.history import history_stamp
from scaldp.checkpoints.contracts import config_depth_encoder_kind, depth_encoder_schema
from scaldp.observations.depth_encoder_ids import ENCODER_V1
from scaldp.tasks import CANONICAL_FAMILIES

from scaldp.resources import config_root as resolve_config_root, source_root


def __getattr__(name):
    if name == "ROOT":
        return source_root()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


DEPTH_TASK_ID = "Unitree-Go2-Rough-G1Cmd-Depth"

_CNN_CONFIG = {
    "output_channels": [16, 32, 64],
    "kernel_size": [5, 3, 3],
    "stride": [2, 2, 2],
    "padding": "zeros",
    "activation": "elu",
    "max_pool": [False] * 3,
    "global_pool": "avg",
}


def _depth_reference_config(*, config_root=None):
    """Read the registered depth recipe from an explicit configs directory."""
    from scaldp.config import _merge, default_shared_path

    # This recipe supplies historical schema fields, not training admission.
    # Keep parse/merge semantics without validating its KD run.
    path = (
        resolve_config_root(config_root)
        / "trudi/candidate_a_go2_depth_smoke_schema2.yaml"
    )
    with default_shared_path(path).open(encoding="utf-8") as stream:
        base = yaml.safe_load(stream) or {}
    with path.open(encoding="utf-8") as stream:
        overlay = yaml.safe_load(stream) or {}
    return _merge(base, overlay)


def depth_policy_schema(
    config=None, task_id=None, schema_version=None, *, config_root=None
):
    if not config:
        # Historical public keyword denotes a checkout, not its configs child.
        explicit = Path(config_root) / "configs" if config_root is not None else None
        config = _depth_reference_config(config_root=explicit)
    c = dict(config)
    c["contract"] = dict(c["contract"])
    c["perception"] = dict(c["perception"])
    if schema_version == 1 and c["contract"]["observation_schema_version"] == 2:
        c["contract"].update(
            critic_observation_dim=261,
            observation_schema_version=1,
            teacher_observation_dim=234,
        )
        c["contract"].pop("teacher_kind")
        c["contract"].pop("forward_scan_rays")
        c["perception"].pop("camera_noise")
        c["perception"].pop("camera_clip")
    t = (c.get("guided_distillation") or {}).get("teacher") or (
        c.get("action_matching") or {}
    ).get("teacher")
    if t is None:
        # A teacher-free actor still executes the registered native action term.
        # Read its frozen recipe coordinates without loading teacher artifacts.
        explicit = Path(config_root) / "configs" if config_root is not None else None
        t = _depth_reference_config(config_root=explicit)["guided_distillation"][
            "teacher"
        ]
    k = c["contract"]
    task_id = c["task_id"] if task_id is None else task_id
    observation = {
        "actor": [47],
        "camera": list(k["camera_shape"]),
        "camera_range": [-0.5, 0.5],
        "perception": dict(c["perception"]),
    }
    if k["observation_schema_version"] == 2:
        observation.update(
            schema_version=2,
            critic=[k["critic_observation_dim"]],
            teacher_kind=k["teacher_kind"],
            forward_scan_rays=k["forward_scan_rays"],
        )
    # privfb PF3: the history stamp rides the schema only for configs that carry
    # an active observations block; every pre-privfb schema stays byte-identical.
    # A history-carrying schema is schema version 3 (depth_policy_history_version).
    if schema_version not in (1, 2):
        history = history_stamp(c)
        if history is not None:
            observation["history"] = dict(sorted(history.items()))
    return {
        "task_id": task_id,
        "observation": observation,
        "action": {
            "term": t["action_term"],
            "representation": "raw_ppo_space_mean",
            "units": "joint_pos",
            "joint_order": list(t["joint_order"]),
            "scale": list(t["action_scale"]),
            "offset": list(t["action_offset"]),
        },
        "control_frequency_hz": k["control_frequency_hz"],
    }


def native_depth_checkpoint_stamp(task_id):
    """Exact schema-2 identity written by the native PPO checkpoint producer."""
    schema = depth_policy_schema(task_id=task_id)
    return {
        "task_id": task_id,
        "observation": schema["observation"],
        "control_frequency_hz": schema["control_frequency_hz"],
    }


def depth_policy_schema_version(schema, task_id):
    """Observation schema identity: 3 (history), then the historical 2, 1.

    A schema carrying the privfb history stamp is version 3 when its base is
    exactly the schema-2 identity and the stamp is exactly the four history
    fields; anything else falls through to the historical (2, 1) resolution,
    unchanged. Schema 2 keeps loading exactly as before (pf3.md).
    """
    observation = schema.get("observation") if isinstance(schema, Mapping) else None
    if isinstance(observation, Mapping) and "history" in observation:
        history = observation["history"]
        base = dict(schema)
        base["observation"] = {
            key: value for key, value in observation.items() if key != "history"
        }
        if (
            isinstance(history, Mapping)
            and set(history)
            == {"history_steps", "history_stride", "history_storage", "temporal"}
            and _registered_schema_matches(
                base, depth_policy_schema(task_id=task_id, schema_version=2)
            )
        ):
            return 3
    for version in (2, 1):
        if _registered_schema_matches(
            schema, depth_policy_schema(task_id=task_id, schema_version=version)
        ):
            return version
    return None


def _registered_schema_matches(candidate, expected):
    """Schema identity up to PF2's privileged-teacher kind (PF4c).

    A privileged-teacher student's schema differs from the task's registered
    schema-2 identity only in ``observation.teacher_kind`` (its teacher reads
    the critic row; the student actor and inputs are identical), so both
    teacher kinds resolve to the same schema version -- the two-variant rule
    trudi/config.py `_validate_depth_contract` applies to the contract. Every
    other difference stays a mismatch.
    """
    if candidate == expected:
        return True
    if not isinstance(candidate, Mapping) or not isinstance(expected, Mapping):
        return False
    candidate_observation = candidate.get("observation")
    expected_observation = expected.get("observation")
    if (
        not isinstance(candidate_observation, Mapping)
        or not isinstance(expected_observation, Mapping)
        or candidate_observation.get("teacher_kind")
        not in {"privileged_critic", "scan_actor", "fwdscan_actor"}
    ):
        return False
    normalized = {
        **candidate,
        "observation": {
            **candidate_observation,
            "teacher_kind": expected_observation.get("teacher_kind"),
        },
    }
    return normalized == expected


def dagger_model_schema(config):
    """The student's architecture record. The v1 record is byte-identical to the
    pre-PF6 one, so old checkpoints keep validating; the shared encoder adds its
    schema (with `cnn` replaced by it: rsl_rl's CNN config cannot express it)."""
    base = {
        "class": "CNNModel",
        "version": 1,
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
    }
    kind = config_depth_encoder_kind(config)
    if kind == ENCODER_V1:
        return {**base, "cnn": _CNN_CONFIG, "derived_padding": [[2, 1], [0, 0], [1, 0]]}
    return {**base, "version": 2, "depth_encoder": depth_encoder_schema(kind)}


def dagger_schemas(config, teachers):
    p, t, k = (
        config["perception"],
        config["guided_distillation"]["teacher"],
        config["contract"],
    )
    return {
        "observation": {
            "task_id": DEPTH_TASK_ID,
            "version": k["observation_schema_version"],
            "critic_observation_dim": k["critic_observation_dim"],
            "teacher_kind": k.get("teacher_kind"),
            "forward_scan_rays": k.get("forward_scan_rays"),
            "groups": {
                "actor": [47],
                "camera": list(k["camera_shape"]),
                **(
                    {"critic": [k["critic_observation_dim"]]}
                    if k["observation_schema_version"] == 2
                    else {}
                ),
            },
            "camera": {
                **{
                    x: p[x]
                    for x in (
                        "sensor",
                        "near",
                        "far",
                        "fovy",
                        "latency_steps",
                        "parent_body",
                        "pos",
                        "quat",
                        "storage_dtype",
                    )
                },
                **{x: p[x] for x in ("camera_noise", "camera_clip") if x in p},
                "normalized_range": [-0.5, 0.5],
            },
        },
        "action": {
            "term": "joint_pos",
            "representation": "raw_ppo_space_mean",
            "units": "joint_pos",
            "joint_order": t["joint_order"],
            "scale": t["action_scale"],
            "offset": t["action_offset"],
            "default_pose": t["action_offset"],
            "control_frequency_hz": k["control_frequency_hz"],
        },
        "model": dagger_model_schema(config),
        "normalization": {
            "kind": "rsl_rl.EmpiricalNormalizer",
            "eps": 0.01,
            "width": 47,
            "buffers": {
                "_mean": [1, 47],
                "_var": [1, 47],
                "_std": [1, 47],
                "count": [],
            },
        },
        "terrain": {
            "grid": [10, 20],
            "allocation": "uniform",
            "families": list(CANONICAL_FAMILIES),
        },
        "teachers": teachers,
    }


def validate_dagger_payload(payload, *, inference_only=False):
    """Validate frozen payloads; actor-only use checks the recorded camera/action schema.

    Historical routed DAgger training configs predate the teacher-free mixed
    training admission rule. Inference never queries that teacher route. Keep
    producer validation unchanged and require the current camera/action contract
    explicitly when rebuilding only the persisted student.
    """
    if (
        not isinstance(payload, dict)
        or type(payload.get("format_version")) is not int
        or (payload.get("format_version"), payload.get("algorithm"))
        != (1, "routed_depth_dagger")
    ):
        raise ValueError("not a routed depth DAgger checkpoint format 1")
    config, schemas = payload.get("resolved_config"), payload.get("schemas")
    if (
        not isinstance(config, dict)
        or config.get("task_id") != DEPTH_TASK_ID
        or not isinstance(schemas, dict)
    ):
        raise ValueError(
            "depth DAgger checkpoint lacks its resolved task config or schemas"
        )
    try:
        teachers, tc = schemas["teachers"], config["guided_distillation"]["teacher"]
        experts = [{"family": f, **tc["experts"][f]} for f in CANONICAL_FAMILIES]
    except (KeyError, TypeError) as error:
        raise ValueError("depth DAgger checkpoint lacks teacher provenance") from error
    digest = teachers.get("manifest_sha256", "") if isinstance(teachers, dict) else ""
    if (
        not isinstance(teachers, dict)
        or (teachers.get("manifest"), teachers.get("experts"))
        != (tc["manifest"], experts)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest.lower())
    ):
        raise ValueError("depth DAgger teacher provenance differs from resolved config")
    from scaldp.config import validate_config

    if inference_only:
        if (
            depth_policy_schema_version(depth_policy_schema(config), config["task_id"])
            != 2
        ):
            raise ValueError(
                "DAgger inference requires the registered schema-2 camera/action contract"
            )
    else:
        validate_config(config)
    if schemas != dagger_schemas(config, teachers):
        raise ValueError(
            "depth DAgger checkpoint schemas disagree with resolved config"
        )
    if (
        payload.get("storage") != {"cursor": 0}
        or any(k not in payload for k in ("student", "optimizer", "rng", "clocks"))
        or set(payload["clocks"])
        != {"completed_cycles", "optimizer_steps", "transitions"}
    ):
        raise ValueError(
            "depth DAgger checkpoint has nonempty storage or missing learner state"
        )
    if any(type(x) is not int or x < 0 for x in payload["clocks"].values()):
        raise ValueError("depth DAgger checkpoint clocks have the wrong schema")
    return config, schemas


__all__ = [
    "depth_policy_schema",
    "native_depth_checkpoint_stamp",
    "depth_policy_schema_version",
    "_registered_schema_matches",
    "dagger_schemas",
    "dagger_model_schema",
    "validate_dagger_payload",
    "_CNN_CONFIG",
    "DEPTH_TASK_ID",
    "ROOT",
]
