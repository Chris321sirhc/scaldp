"""Scan/state PPO and actor-only Base, Gaussian and action-matching formats."""

from __future__ import annotations
from collections.abc import Mapping
import re
import math

import torch

from .common import (
    UnsupportedActor,
    description,
    freeze_module,
    read_source,
    source_recipe,
    validate_dimensions,
    validate_normalizer_state,
)


def _ppo_normalizer_eps(payload, source, row):
    """Resolve explicit producer eps; conflicting records fail closed.

    Legacy artifacts omit eps (it is not an rsl_rl state-dict buffer).
    Approved image: /opt/venv/lib/python3.11/site-packages/rsl_rl/modules/
    normalization.py:18 declares 1e-2; :48 adds eps to std, not variance.
    """
    records = []
    for name, owner in (
        ("checkpoint", payload),
        ("checkpoint.metadata", payload.get("metadata", {})),
        ("producer", source),
        ("producer.metadata", source.get("metadata", {})),
        ("producer.loading", source.get("loading", {})),
        ("producer.trainer", source.get("trainer", {})),
        ("producer.row", row),
    ):
        if not isinstance(owner, Mapping):
            continue
        for eps_key in ("normalizer_eps", "normalizer_epsilon"):
            if eps_key in owner:
                records.append((name + "." + eps_key, owner[eps_key]))
        for key in ("actor_obs_normalizer", "obs_normalizer"):
            config = owner.get(key)
            if isinstance(config, Mapping) and "eps" in config:
                records.append((name + "." + key + ".eps", config["eps"]))
    for name, value in records:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid PPO normalizer eps: " + name)
    if records and any(value != records[0][1] for _, value in records[1:]):
        raise ValueError("conflicting PPO normalizer eps records")
    return (
        (float(records[0][1]), [name for name, _ in records]) if records else (None, [])
    )


def ppo_model(payload, spec, source, ref, device):
    from scaldp.inference.adapters.ppo import FrozenPpoTeacher, _actor_state

    state, network_prefix, normalizer_prefix = _actor_state(payload)
    weights = sorted(
        (int(k[len(network_prefix) :].split(".")[0]), v)
        for k, v in state.items()
        if k.startswith(network_prefix) and k.endswith(".weight")
    )
    if len(weights) < 2 or (weights[0][1].shape[1], weights[-1][1].shape[0]) != (
        spec.actor_obs_dim,
        spec.action_dim,
    ):
        raise ValueError("PPO source observation/action dimensions mismatch")
    # The produced flat teacher formats use ELU. Other activation graphs need
    # an explicit verified producer record; weight dimensions cannot identify it.
    rows = source.get("specialists", {})
    matching = [
        r
        for r in rows.values()
        if r.get("checkpoint", {}).get("sha256") == ref.checkpoint.sha256
    ]
    if len(matching) != 1:
        raise UnsupportedActor(
            "flat PPO needs a pinned teacher manifest row matching its checkpoint SHA"
        )
    row = matching[0]
    if (
        row.get("task_id_as_trained") != ref.provenance["training_task_id"]
        or row.get("seed") != ref.provenance["training_seed"]
        or row.get("transitions") != ref.provenance["transitions"]
    ):
        raise ValueError("PPO source manifest identity mismatch")
    k = source.get("contract", {})
    validate_dimensions({"contract": k}, spec)
    if "noise_model" in source:
        from mjlab.tasks.registry import load_env_cfg
        from .common import plain_recipe

        recorded = source["noise_model"]
        term_name = recorded.get("observation_term")
        training_actor = load_env_cfg(
            ref.provenance["training_task_id"], play=False
        ).observations["actor"]
        if term_name not in training_actor.terms:
            raise ValueError("PPO manifest source actor noise term mismatch")
        actual_noise = plain_recipe(training_actor.terms[term_name].noise)
        if isinstance(actual_noise, dict):
            actual_noise.pop(
                "_tensor_cache", None
            )  # runtime cache, absent from the source manifest
        if plain_recipe(recorded.get("actor_noise")) != actual_noise:
            raise ValueError("PPO manifest source actor noise schema mismatch")
    if "loading" in source:
        loading = source["loading"]
        key = loading.get("state_dict_key")
        if key is not None and key not in payload:
            raise ValueError("PPO source checkpoint layout mismatch")
        if loading.get("normalizer_prefix", normalizer_prefix) != normalizer_prefix:
            raise ValueError("PPO source normalizer layout mismatch")
    trainer = source.get("trainer", {})
    compact = set(payload) == {"actor_state_dict"} and "inference_bundle" in row
    if compact:
        # Extraction deliberately omits trainer state and iter. The hash-pinned
        # manifest owns this bundle's producer clock, rather than a resumed clock.
        iterations = row.get("iterations")
        origin = row.get("source_checkpoint", {})
        if (
            type(iterations) is not int or iterations <= 0
            or type(row.get("transitions")) is not int or row["transitions"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", origin.get("source_checkpoint_sha256", ""))
            or source.get("loading", {}).get("activation") != "ELU"
            or source.get("loading", {}).get("normalizer_epsilon") is None
        ):
            raise ValueError("compact PPO bundle requires pinned producer provenance")
        iteration = iterations - 1
        transition_convention = "hash-pinned inference bundle producer manifest"
    else:
        iteration = payload.get("iter")
        if type(iteration) is not int or iteration < 0:
            raise ValueError("PPO checkpoint iteration is missing")
        dims = (trainer.get("num_envs"), trainer.get("rollout_steps_per_env_per_iteration"))
        if (
            any(type(v) is not int or v <= 0 for v in dims)
            or (iteration + 1) * dims[0] * dims[1] != row["transitions"]
        ):
            raise ValueError("PPO producer transition clock mismatch")
        transition_convention = "(iter+1)*num_envs*rollout_steps"
    model = FrozenPpoTeacher(
        spec.actor_obs_dim,
        spec.action_dim,
        [int(v.shape[0]) for _, v in weights[:-1]],
        torch.nn.ELU,
    )
    model.mlp.load_state_dict(
        {
            k[len(network_prefix) :]: v
            for k, v in state.items()
            if k.startswith(network_prefix)
        },
        strict=True,
    )
    normalizer = {
        k[len(normalizer_prefix) :]: v
        for k, v in state.items()
        if k.startswith(normalizer_prefix)
    }
    if not normalizer:
        raise ValueError(
            "PPO learned normalizer is required; identity substitution refused"
        )
    validate_normalizer_state(normalizer, spec.actor_obs_dim, rsl=True)
    # Replace only this evaluator instance's legacy normalizer. Training and
    # every existing load_ppo_teacher caller retain their current behavior.
    from rsl_rl.modules import EmpiricalNormalization

    eps, eps_sources = _ppo_normalizer_eps(payload, source, row)
    # safe_rl is a separate producer, even when its buffer layout matches.
    # safe_rl/safe_rl/modules/normalizer.py owns its normalization semantics;
    # require a pinned producer eps rather than assume the rsl_rl default.
    if ref.loader == "ppo_safe_rl" and not any(
        name.startswith("producer.") for name in eps_sources
    ):
        raise UnsupportedActor(
            "ppo_safe_rl requires source-declared normalizer eps; "
            "see safe_rl/safe_rl/modules/normalizer.py"
        )
    model.obs_normalizer = (
        EmpiricalNormalization(spec.actor_obs_dim)
        if eps is None
        else EmpiricalNormalization(spec.actor_obs_dim, eps=eps)
    )
    model.obs_normalizer.load_state_dict(normalizer, strict=True)
    if torch.any(model.obs_normalizer._std < 0) or torch.any(
        model.obs_normalizer._var < 0
    ):
        raise ValueError("invalid PPO normalizer statistics")
    freeze_module(model.to(device))
    return (
        model,
        {
            "class": "FrozenPpoTeacher",
            "hidden_dims": [int(v.shape[0]) for _, v in weights[:-1]],
            "activation": "elu",
            "action_output": "raw_ppo_space_mean",
        },
        {
            "kind": "learned_ppo",
            "formula": "(x-mean)/(std+eps)",
            "eps": model.obs_normalizer.eps,
            "eps_fallback": eps is None,
            "eps_source": eps_sources
            or ["rsl_rl.modules.normalization.EmpiricalNormalization default"],
            "producer_default_source": (
                None
                if eps_sources
                else "/opt/venv/lib/python3.11/site-packages/rsl_rl/modules/normalization.py:18,48"
            ),
            "buffers": list(normalizer),
        },
        {
            "iteration": iteration,
            "transitions": row["transitions"],
            "transition_convention": transition_convention,
            "training_run": row.get("training_run"),
        },
    )


def _repr_value(text, prefix):
    """Read one balanced repr value without executing historical Python text."""
    start = text.find(prefix)
    if start < 0:
        raise ValueError("recorded environment lacks " + prefix)
    start += len(prefix)
    stack, quote, escaped = [], None, False
    pairs = {"}": "{", ")": "(", "]": "["}
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch in "{([":
            stack.append(ch)
        elif ch in "})]":
            if not stack or stack.pop() != pairs[ch]:
                raise ValueError("malformed recorded environment repr")
            if not stack:
                return text[start : i + 1]
    raise ValueError("unterminated recorded environment repr")


def validate_recorded_inputs(payload, spec):
    """Validate captured input/action recipes and refuse unknown overrides.

    Legacy producers saved a Python repr. Compare balanced actor/action/sensor
    values with the approved training factory, stripping only memory addresses.
    Never eval that text or infer compatibility from its dimensions.
    """
    from mjlab.tasks.registry import load_env_cfg
    from .common import plain_recipe

    config = payload["resolved_config"]
    metadata = payload.get("metadata") or {}
    forbidden = {
        "actor_observation",
        "actor_observation_signature",
        "actor_inputs",
        "observation_schema_override",
        "observation_overrides",
        "action_overrides",
        "environment_overrides",
        "env_cfg",
        "env_config",
        "history",
        "observation_history",
        "action_schema",
        "input_schema",
        "actor_observation_schema",
        "joint_order",
        "control_hz",
        "observation_schema",
        "history_length",
        "camera_shape",
        "sim",
        "decimation",
        "control_frequency_hz",
    }
    for owner in (config, metadata):
        unknown = forbidden & owner.keys()
        if unknown:
            raise UnsupportedActor(
                "recorded actor override needs an approved source descriptor: "
                + ", ".join(sorted(unknown))
            )
    if "observation_schema" in payload and not spec.camera_shape:
        raise UnsupportedActor(
            "flat checkpoint carries an unrecognized observation_schema"
        )
    contract = config["contract"]
    if "history_length" in contract or "history" in contract:
        raise UnsupportedActor(
            "checkpoint contract history override needs an approved source descriptor"
        )
    if (
        "observation_schema_version" in contract
        and contract["observation_schema_version"] != spec.observation_schema_version
    ):
        raise ValueError("checkpoint source observation schema version mismatch")
    train = load_env_cfg(config["task_id"], play=False)
    for owner in (config, metadata):
        for key in ("observations", "actions"):
            if key not in owner:
                continue
            # PF4-fix A: the privfb `observations` block is the trainer-side
            # window contract, not a recorded env-observations recipe; only the
            # config (never metadata) may carry it, and only in its exact
            # parsed shape (fail-closed above).
            if (
                key == "observations"
                and owner is config
                and _is_privfb_observations_block(owner[key], config)
            ):
                continue
            if plain_recipe(owner[key]) != plain_recipe(getattr(train, key)):
                raise ValueError("recorded source " + key + " override mismatch")
        if "observation" in owner or "action" in owner or "environment" in owner:
            raise UnsupportedActor(
                "recorded actor input/action/environment override has no admitted schema"
            )
    recorded = metadata.get("resolved_environment_config")
    if recorded is not None:
        if (
            not isinstance(recorded, Mapping)
            or set(recorded) != {"type", "repr"}
            or not isinstance(recorded["repr"], str)
        ):
            raise UnsupportedActor(
                "recorded environment needs the legacy type/repr or a reviewed structured source descriptor"
            )
        expected_type = type(train).__module__ + "." + type(train).__qualname__
        if recorded["type"] != expected_type:
            raise ValueError("recorded source environment type mismatch")

        def normalized(text):
            return re.sub(r" at 0x[0-9a-f]+", "", text)

        observations = _repr_value(recorded["repr"], "observations=")
        for name in ("actor", "camera") if spec.camera_shape else ("actor",):
            actual = _repr_value(observations, repr(name) + ": ")
            if normalized(actual) != normalized(repr(train.observations[name])):
                raise ValueError("recorded source actor recipe mismatch: " + name)
        actions = _repr_value(recorded["repr"], "actions=")
        if normalized(actions) != normalized(repr(train.actions)):
            raise ValueError("recorded source action recipe mismatch")
        used = (
            {"front_depth"}
            if spec.camera_shape
            else {"terrain_scan"}
            if spec.has_twist_command
            else set()
        )
        sensors = _repr_value(recorded["repr"], "sensors=") if used else ""
        for sensor in train.scene.sensors or ():
            if sensor.name in used and normalized(repr(sensor)) not in normalized(
                sensors
            ):
                raise ValueError(
                    "recorded source actor sensor recipe mismatch: " + sensor.name
                )


def validate_base_source(ref, payload, spec, action):
    config = payload["resolved_config"]
    if config.get("task_id") != ref.provenance["training_task_id"]:
        raise ValueError("checkpoint source training task mismatch")
    validate_dimensions(config, spec)
    validate_recorded_inputs(payload, spec)
    if (
        config.get("seed") != ref.provenance["training_seed"]
        or payload.get("global_transitions") != ref.provenance["transitions"]
    ):
        raise ValueError("checkpoint training seed/transition clock mismatch")
    metadata = payload.get("metadata") or {}
    if metadata.get("task_id", config["task_id"]) != config["task_id"]:
        raise ValueError("checkpoint metadata source task conflicts")
    if (
        "observation_dimensions" in metadata
        and metadata["observation_dimensions"].get("actor") != spec.actor_obs_dim
    ):
        raise ValueError("checkpoint metadata actor schema conflicts")
    if metadata.get("action_dimension", spec.action_dim) != spec.action_dim:
        raise ValueError("checkpoint metadata action dimension conflicts")
    teacher = config.get("guided_distillation", {}).get("teacher")
    if teacher:
        for key, expected in (
            ("joint_order", action["joint_order"]),
            ("action_scale", action["resolved_scale"]),
            ("action_offset", action["resolved_offset"]),
            ("action_term", action["term"]),
        ):
            from scaldp.inference.contracts import facts

            if facts(teacher.get(key)) != facts(expected):
                raise ValueError(f"checkpoint source action {key} mismatch")
    bounds = config.get("diffusion", {}).get("action_bounds")
    if isinstance(bounds, Mapping) and tuple(bounds.get("joints", ())) != tuple(
        action["joint_order"]
    ):
        raise ValueError("checkpoint action bounds joint order mismatch")
    # Stored camera/history overrides cannot masquerade as registered flat inputs.
    if config.get("perception") and spec.camera_shape is None:
        raise UnsupportedActor(
            "flat checkpoint perception override needs an approved source recipe"
        )
    if payload.get("training_mode") is not None or ref.loader == "trudi_student":
        from scaldp.config_action_matching import (
            ACTION_MATCHING_MODE,
            ACTION_MATCHING_OBJECTIVE,
            validate_shaping_contract,
        )

        if (
            payload.get("training_mode") != ACTION_MATCHING_MODE
            or payload.get("objective") != ACTION_MATCHING_OBJECTIVE
        ):
            raise ValueError("single-policy action-matching marker mismatch")
        if (metadata.get("training_mode"), metadata.get("objective")) != (
            ACTION_MATCHING_MODE,
            ACTION_MATCHING_OBJECTIVE,
        ):
            raise ValueError("action-matching metadata marker mismatch")
        allowed_profiles = (
            {"canonical_reverse_base", "gaussian_reverse_base"}
            if spec.camera_shape
            else {"canonical_reverse_base"}
        )
        if config.get("algorithm_profile") not in allowed_profiles:
            raise ValueError("action-matching requires canonical_reverse_base")
        validate_shaping_contract(metadata, config)
        scaling = metadata["shaping_contract"]["action_scaling"]
        for key, expected in (
            ("joint_order", action["joint_order"]),
            ("scale", action["resolved_scale"]),
            ("offset", action["resolved_offset"]),
        ):
            from scaldp.inference.contracts import facts

            recorded = facts(scaling.get(key))
            expected = facts(expected)
            if key in {"scale", "offset"}:
                # Live action-manager tensors are float32; Python recipe floats
                # must compare in those same coordinates (e.g. -0.1's encoding).
                recorded = torch.as_tensor(recorded, dtype=torch.float32)
                expected = torch.as_tensor(expected, dtype=torch.float32)
                same = recorded.shape == expected.shape and torch.equal(
                    recorded, expected
                )
            else:
                same = recorded == expected
            if not same:
                raise ValueError(
                    "action-matching recorded source action " + key + " mismatch"
                )


def construct(ref, payload, device):
    source = read_source(ref)
    spec, cfg, observation, action = source_recipe(ref)
    if spec.camera_shape:
        raise ValueError("flat loader refuses camera observations")
    if ref.loader in {"ppo_rsl_rl", "ppo_safe_rl"}:
        if ref.sampling != "deterministic_mean":
            raise ValueError("PPO requires deterministic_mean deployment")
        model, architecture, normalization, extra = ppo_model(
            payload, spec, source, ref, device
        )
        described = description(
            ref, spec, observation, action, architecture, normalization, extra=extra
        )
        return (
            described,
            model,
            None,
            lambda groups, context, generator: model(groups["actor"]),
        )
    validate_base_source(ref, payload, spec, action)
    model, normalizer, profile, architecture = base_model(payload, device)
    if ref.loader == "trudi_gaussian" and profile.name != "gaussian_reverse_base":
        raise ValueError("Gaussian loader requires gaussian_reverse_base")
    if ref.sampling not in {"ode", "sde"}:
        raise ValueError("Base/Gaussian requires its original ode or sde sampler")
    described = description(
        ref,
        spec,
        observation,
        action,
        {
            "class": type(model).__name__,
            "profile": profile.name,
            "format_version": profile.format_version,
            "score_architecture": architecture,
            "action_bounds": model.action_bounds.to_config(),
            "denoising_steps": None
            if profile.name == "gaussian_reverse_base"
            else payload["resolved_config"]["diffusion"]["steps"],
            "training_mode": payload.get("training_mode"),
            "guided_kd": payload["resolved_config"]
            .get("guided_distillation", {})
            .get("lambda", 0),
        },
        {
            "kind": type(normalizer).__name__,
            "eps": normalizer.eps,
            "chan_delta": normalizer.chan_delta,
            "buffers": list(normalizer.state_dict()),
            "updates_enabled": False,
        },
        extra={
            "profile": profile.name,
            "checkpoint_format": profile.format_version,
            "wandb_run_id": (payload.get("metadata") or {}).get("wandb_run_id"),
        },
    )
    return (
        described,
        model,
        normalizer,
        lambda groups, context, generator: model.sample(
            normalizer(groups["actor"]), sampler=ref.sampling, generator=generator
        ),
    )


def _depth_encoder(payload, camera_shape):
    """``{'encoder': kind}`` from the checkpoint's architecture record on a camera task.

    The record selects the encoder (PF6); validate_base_checkpoint_payload has
    already checked it against resolved_config. A scan task passes nothing, so
    its construction stays the pre-PF6 call.
    """
    if not camera_shape:
        return {}
    graph = payload.get("score_architecture")
    record = graph.get("depth_encoder") if isinstance(graph, Mapping) else None
    if not isinstance(record, Mapping) or not isinstance(record.get("kind"), str):
        raise ValueError(
            "depth checkpoint carries no depth_encoder architecture record"
        )
    return {"encoder": record["kind"]}


def _is_privfb_observations_block(value, config):
    """True for the PF1 trainer-side ``observations`` block, never a recipe.

    The privfb block (streams / history_semantics / inputs / student_encoder)
    shares the key name with the mjlab env's observations recipe, so the
    override comparison below must not read it as one. ``parse_observation_block``
    rejects unknown keys, so anything else falls through to the comparison --
    this gate is fail-closed.
    """
    from scaldp.observations.specs import parse_observation_block

    contract = config.get("contract") if isinstance(config, Mapping) else None
    control_hz = (
        contract.get("control_frequency_hz") if isinstance(contract, Mapping) else None
    )
    if type(control_hz) is not int:
        return False
    try:
        probe = {**config, "observations": value}
        return parse_observation_block(probe, control_hz=control_hz) is not None
    except ValueError:
        return False


from scaldp.inference.loading import base_model
