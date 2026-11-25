"""Grouped depth actors; source validation precedes separate target admission."""

from __future__ import annotations
import torch
import copy

from scaldp.inference.contracts import facts
from .common import (
    UnsupportedActor,
    description,
    freeze_module,
    plain_recipe,
    read_source,
    source_recipe,
    validate_normalizer_state,
)
from .flat import base_model, validate_base_source


def ppo_model(payload, task_id, device):
    from scaldp.inference.inputs import _groups
    from scaldp.checkpoints.depth import native_depth_checkpoint_stamp
    from rsl_rl.models import CNNModel
    from src.tasks.velocity.config.go2.depth_rl_cfg import (
        unitree_go2_depth_ppo_runner_cfg,
    )

    stamp = (payload.get("infos") or {}).get("depth_schema")
    if stamp != native_depth_checkpoint_stamp(task_id):
        raise ValueError("depth PPO source checkpoint stamp mismatch")
    cfg = unitree_go2_depth_ppo_runner_cfg()
    obs = _groups(
        {
            "actor": torch.zeros(1, 47, device=device),
            "camera": torch.zeros(1, 1, 58, 87, device=device),
        }
    )
    model = CNNModel(
        obs,
        {"actor": ["actor", "camera"]},
        "actor",
        12,
        hidden_dims=cfg.actor.hidden_dims,
        activation=cfg.actor.activation,
        obs_normalization=True,
        distribution_cfg=copy.deepcopy(cfg.actor.distribution_cfg),
        cnn_cfg=copy.deepcopy(cfg.actor.cnn_cfg),
    ).to(device)
    state = payload.get("actor_state_dict") or {
        k[6:]: v
        for k, v in payload.get("model_state_dict", {}).items()
        if k.startswith("actor.")
    }
    if not state or not any(k.startswith("obs_normalizer.") for k in state):
        raise ValueError("depth PPO actor/learned normalizer missing")
    validate_normalizer_state(
        {
            k[len("obs_normalizer.") :]: v
            for k, v in state.items()
            if k.startswith("obs_normalizer.")
        },
        47,
        rsl=True,
    )
    model.load_state_dict(state, strict=True)
    freeze_module(model)
    return model, cfg


def validate_ppo_source(ref, payload, source, cfg):
    from mjlab.tasks.registry import load_env_cfg

    baseline = source.get("baseline_config")
    if not isinstance(baseline, dict):
        raise UnsupportedActor(
            "depth PPO needs its pinned ppo_run_identity baseline config"
        )
    agent, env = baseline.get("agent", {}), baseline.get("env", {})
    if (
        agent.get("seed") != ref.provenance["training_seed"]
        or agent.get("obs_groups", {}).get("actor") != ["actor", "camera"]
        or agent.get("clip_actions") is not None
    ):
        raise ValueError("depth PPO producer seed/groups/action convention mismatch")
    for key in (
        "hidden_dims",
        "activation",
        "cnn_cfg",
        "obs_normalization",
        "distribution_cfg",
    ):
        # R9 retained: getattr only in validate_ppo_source. Read only the recorded source attribute
        # roster to verify or reconstruct the admitted actor. Never import lifecycle runners,
        # construct trainers/teachers, or broaden the accepted source schema.
        if plain_recipe(agent.get("actor", {}).get(key)) != plain_recipe(
            getattr(cfg.actor, key)
        ):
            raise ValueError(f"depth PPO producer actor {key} mismatch")
    # Compare recorded training inputs against the TRAINING factory, rather
    # than falsely relabelling play settings as training configuration.
    train_cfg = load_env_cfg(ref.provenance["training_task_id"], play=False)
    for name in ("actor", "camera"):
        if plain_recipe(env.get("observations", {}).get(name)) != plain_recipe(
            train_cfg.observations[name]
        ):
            raise ValueError(f"depth PPO recorded source {name} recipe mismatch")
    if plain_recipe(env.get("actions")) != plain_recipe(train_cfg.actions):
        raise ValueError("depth PPO recorded source action execution mismatch")
    camera = next(s for s in train_cfg.scene.sensors if s.name == "front_depth")
    recorded = [
        s
        for s in env.get("scene", {}).get("sensors", ())
        if s.get("name") == "front_depth"
    ]
    if len(recorded) != 1 or plain_recipe(recorded[0]) != plain_recipe(camera):
        raise ValueError("depth PPO recorded source camera mismatch")
    if (
        env.get("decimation") != train_cfg.decimation
        or env.get("sim", {}).get("mujoco", {}).get("timestep")
        != train_cfg.sim.mujoco.timestep
    ):
        raise ValueError("depth PPO recorded source control rate mismatch")
    iteration = payload.get("iter")
    n, steps = env.get("scene", {}).get("num_envs"), agent.get("num_steps_per_env")
    if (
        type(iteration) is not int
        or iteration < 0
        or any(type(v) is not int or v <= 0 for v in (n, steps))
    ):
        raise ValueError("depth PPO producer clock fields missing")
    transitions = (iteration + 1) * n * steps
    if transitions != ref.provenance["transitions"]:
        raise ValueError("depth PPO transition clock mismatch")
    return {
        "iteration": iteration,
        "transitions": transitions,
        "transition_convention": "(iter+1)*num_envs*num_steps_per_env",
        "source_run_name": source.get("run_name"),
        "wandb_run_id": source.get("wandb_run_id"),
        "producer_provenance": source.get("producer_provenance"),
    }


def dagger_model(payload, device):
    """Pure DAgger model reconstruction; no runner, teachers, optimizer or storage."""
    from scaldp.checkpoints.depth import validate_dagger_payload
    from scaldp.checkpoints.contracts import config_depth_encoder_kind
    from scaldp.inference.loading import make_dagger_student
    from scaldp.inference.inputs import _groups

    config, schemas = validate_dagger_payload(payload, inference_only=True)
    model = make_dagger_student(
        _groups(
            {
                "actor": torch.zeros(1, 47, device=device),
                "camera": torch.zeros(1, 1, 58, 87, device=device),
            }
        ),
        device,
        encoder_kind=config_depth_encoder_kind(config),
    )
    validate_normalizer_state(
        {
            k[len("obs_normalizer.") :]: v
            for k, v in payload["student"].items()
            if k.startswith("obs_normalizer.")
        },
        47,
        rsl=True,
    )
    model.load_state_dict(payload["student"], strict=True)
    return freeze_module(model), config, schemas


def construct(ref, payload, device):
    from scaldp.inference.inputs import _groups
    from scaldp.checkpoints.depth import depth_policy_schema

    source = read_source(ref)
    spec, cfg, observation, action = source_recipe(ref)
    if spec.camera_shape is None:
        raise ValueError("depth loader requires a grouped source task")
    normalizer = None
    if ref.loader == "go2_depth_ppo":
        if ref.sampling != "deterministic_mean":
            raise ValueError("depth PPO requires deterministic_mean")
        model, runner_cfg = ppo_model(
            payload, ref.provenance["training_task_id"], device
        )
        extra = validate_ppo_source(ref, payload, source, runner_cfg)
        architecture = {
            "class": "CNNModel",
            "actor_config": plain_recipe(runner_cfg.actor),
            "groups": ["actor", "camera"],
        }
        normalization = {
            "kind": "rsl_rl.EmpiricalNormalizer",
            "eps": 0.01,
            "groups": ["actor"],
            "camera": "identity",
            "updates_enabled": False,
        }
        predict = lambda groups, context, generator: model(_groups(groups))
    elif ref.loader == "go2_depth_dagger":
        model, config, schemas = dagger_model(payload, device)
        if config["task_id"] != ref.provenance["training_task_id"]:
            raise ValueError("DAgger source task mismatch")
        if config["contract"]["observation_schema_version"] != 2:
            raise UnsupportedActor(
                "historical DAgger schema-1 needs its pinned historical source actor recipe"
            )
        if facts(depth_policy_schema(config)) != facts(
            depth_policy_schema(task_id=config["task_id"])
        ):
            raise ValueError("DAgger source camera/action schema mismatch")
        if (
            config["seed"] != ref.provenance["training_seed"]
            or payload["clocks"]["transitions"] != ref.provenance["transitions"]
        ):
            raise ValueError("DAgger source seed/transitions mismatch")
        if ref.sampling != "deterministic_mean":
            raise ValueError("DAgger requires deterministic_mean")
        for key, expected in (
            ("joint_order", action["joint_order"]),
            ("scale", action["resolved_scale"]),
            ("offset", action["resolved_offset"]),
            ("term", action["term"]),
        ):
            if facts(schemas["action"].get(key)) != facts(expected):
                raise ValueError("DAgger source action " + key + " mismatch")
        architecture, normalization = schemas["model"], schemas["normalization"]
        extra = {
            "checkpoint_format": 1,
            "algorithm": "routed_depth_dagger",
            "clocks": payload["clocks"],
        }
        predict = lambda groups, context, generator: model(_groups(groups))
    else:
        validate_base_source(ref, payload, spec, action)
        config = payload["resolved_config"]
        from scaldp.observations.inputs import actor_camera_shape

        reads_camera = actor_camera_shape(config) is not None
        if config["contract"]["observation_schema_version"] != 2:
            raise UnsupportedActor(
                "historical depth TruDi schema-1 needs its pinned historical source actor recipe"
            )
        source_schema = depth_policy_schema(config)
        # PF4a 3: a schema-3 history stamp is an input-contract extension on top
        # of the pinned camera/action schema; compare the pinned part exactly
        # and rebuild the window from the stamp below.
        history = source_schema["observation"].pop("history", None)
        # PF4-fix A B2: a privileged-teacher student differs from the registered
        # schema-2 identity only in teacher_kind (its teacher reads the critic
        # row); accept exactly that, fail-closed, the way
        # trudi/depth_policy_adapters._registered_schema_matches does.
        from scaldp.checkpoints.depth import _registered_schema_matches

        if not _registered_schema_matches(
            source_schema, depth_policy_schema(task_id=config["task_id"])
        ):
            raise ValueError("depth TruDi source camera/action schema mismatch")
        if ref.loader == "go2_depth_gaussian":
            return _gaussian(ref, payload, device, spec, observation, action, history)
        if payload.get("profile") == GAUSSIAN_PROFILE:
            raise ValueError(
                "depth TruDi loader refuses a gaussian_reverse_base checkpoint; declare go2_depth_gaussian"
            )
        model, normalizer, profile, graph = base_model(payload, device)
        if ref.sampling not in {"ode", "sde"}:
            raise ValueError("depth TruDi requires ode or sde")
        architecture = {
            "class": "DiffusionActor",
            "profile": profile.name,
            "format_version": profile.format_version,
            "score_architecture": graph,
            "action_bounds": model.action_bounds.to_config(),
            "denoising_steps": config["diffusion"]["steps"],
        }
        if not reads_camera:
            architecture["actor_inputs"] = list(config["contract"]["actor_inputs"])
            architecture["actor_groups"] = ["actor"]
        if payload.get("training_mode") == "action_matching":
            architecture["training_mode"] = payload["training_mode"]
            architecture["objective"] = payload["objective"]
        normalization = normalizer.schema() if reads_camera else {"kind": "EmpiricalNormalizer", "statistic_width": 47, "eps": 0.01, "updates_enabled": False}
        extra = {
            "profile": profile.name,
            "checkpoint_format": profile.format_version,
            "wandb_run_id": (payload.get("metadata") or {}).get("wandb_run_id"),
        }
        if history is not None:
            from scaldp.inference.window import (
                WindowEvalPredictor,
                window_layout_from_stamp,
            )
            from .flat import _depth_encoder

            # The window's fused row width follows the checkpoint's encoder record,
            # exactly as base_model built the actor's window (PF7 fix).
            window_predictor = WindowEvalPredictor(
                model,
                normalizer,
                window_layout_from_stamp(
                    history, **_depth_encoder(payload, spec.camera_shape)
                ),
                sampler=ref.sampling,
            )
            last_seed: list = [None]

            def predict(groups, context, generator):
                # A new actor batch starts fresh trials (one per env) and may
                # carry a different env count: the last plan_batches batch is
                # shorter (eval/interfaces.py:218). Drop the carry so the next
                # call rebuilds it -- a full reset (repeat_first) that also
                # survives the batch-size change (PF4-fix A B1).
                if context.actor_seed != last_seed[0]:
                    window_predictor.carry = None
                    last_seed[0] = context.actor_seed
                return window_predictor(groups, generator=generator)
        else:

            def predict(groups, context, generator):
                obs = _groups(groups)
                packed = (torch.cat((obs["actor"], obs["camera"].flatten(1)), dim=1)
                          if reads_camera else obs["actor"])
                return model.sample(
                    normalizer(packed), sampler=ref.sampling, generator=generator
                )

    return (
        description(
            ref, spec, observation, action, architecture, normalization, extra=extra
        ),
        model,
        normalizer,
        predict,
    )


GAUSSIAN_PROFILE = "gaussian_reverse_base"


def _gaussian(ref, payload, device, spec, observation, action, history):
    """PF7: the tanh-Gaussian depth student on the depth TruDi input path.

    Source and schema checks ran in ``construct`` exactly as for depth TruDi.
    The actor reads the same packed 5093-D row (proprio 47 + camera) through the
    same DepthNormalizer, and acts with ``sample(sampler='ode')``: tanh of the
    mean through the per-joint box, the deterministic path the flat Gaussian
    loader uses. No noise is drawn, so the generator is unused.
    """
    from scaldp.checkpoints.contracts import config_depth_encoder_kind
    from scaldp.observations.depth_encoder_ids import ENCODER_PHP
    from scaldp.inference.inputs import _groups

    if payload.get("profile") != GAUSSIAN_PROFILE:
        raise ValueError(
            "depth Gaussian loader requires gaussian_reverse_base, got "
            + repr(payload.get("profile"))
        )
    if history is not None:
        raise UnsupportedActor("the depth Gaussian student takes no history window")
    if ref.sampling != "ode":
        raise ValueError("depth Gaussian requires ode (deterministic tanh of the mean)")
    graph = payload.get("score_architecture")
    recorded = (
        (graph.get("depth_encoder") or {}).get("kind")
        if isinstance(graph, dict)
        else None
    )
    selected = config_depth_encoder_kind(payload["resolved_config"])
    from scaldp.observations.inputs import actor_camera_shape

    reads_camera = actor_camera_shape(payload["resolved_config"]) is not None
    if reads_camera and (recorded != ENCODER_PHP or selected != ENCODER_PHP):
        raise ValueError(
            f"depth Gaussian requires encoder {ENCODER_PHP!r}; checkpoint records "
            f"{recorded!r}, resolved_config selects {selected!r}"
        )
    model, normalizer, profile, graph = base_model(payload, device)
    if type(model).__name__ != "GaussianActor" or (model.depth_encoder is not None) != reads_camera:
        raise ValueError(
            "depth Gaussian checkpoint did not rebuild a camera GaussianActor"
        )
    architecture = {
        "class": "GaussianActor",
        "profile": profile.name,
        "format_version": profile.format_version,
        "score_architecture": graph,
        "action_bounds": model.action_bounds.to_config(),
        "denoising_steps": None,
        "deterministic_action": "box(tanh(mean))",
    }
    if not reads_camera:
        architecture["actor_inputs"] = list(payload["resolved_config"]["contract"]["actor_inputs"])
        architecture["actor_groups"] = ["actor"]
    if payload.get("training_mode") == "action_matching":
        architecture["training_mode"] = payload["training_mode"]
        architecture["objective"] = payload["objective"]
    extra = {
        "profile": profile.name,
        "checkpoint_format": profile.format_version,
        "wandb_run_id": (payload.get("metadata") or {}).get("wandb_run_id"),
    }

    def predict(groups, context, generator):
        obs = _groups(groups)
        packed = (torch.cat((obs["actor"], obs["camera"].flatten(1)), dim=1)
                  if reads_camera else obs["actor"])
        return model.sample(normalizer(packed), sampler="ode")

    return (
        description(
            ref,
            spec,
            observation,
            action,
            architecture,
            normalizer.schema() if reads_camera else {"kind": "EmpiricalNormalizer", "statistic_width": 47, "eps": 0.01, "updates_enabled": False},
            extra=extra,
        ),
        model,
        normalizer,
        predict,
    )


from pathlib import Path
from collections.abc import Mapping
from scaldp.checkpoints.source import sha256
from scaldp.checkpoints.depth import (
    depth_policy_schema,
    depth_policy_schema_version,
    native_depth_checkpoint_stamp,
)
from scaldp.inference.inputs import _groups


def load_depth_model(
    path, expected_hash, schema, algorithm, device, generator=None, return_model=False
):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"depth policy checkpoint missing: {path}")
    digest = sha256(path)
    if not isinstance(expected_hash, str) or digest != expected_hash:
        raise ValueError(f"depth policy SHA-256 mismatch for {path}")
    task_id = schema.get("task_id") if isinstance(schema, Mapping) else None
    version = (
        depth_policy_schema_version(schema, task_id)
        if task_id
        in {"Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"}
        else None
    )
    if version is None:
        raise ValueError("depth policy schema mismatch")
    if version == 3 and algorithm != "go2_depth_trudi":
        # PF4a 3: history stamps describe guided depth actors; the PPO and
        # DAgger loaders have no window construction. Schema 2 loads unchanged.
        raise ValueError(
            "depth history checkpoints load only through the guided depth actor"
        )
    payload = torch.load(path, map_location=device, weights_only=False)
    if "inference_only" in payload:
        raise ValueError("inference-only checkpoint requires managed evaluation --accept-stripped with a pinned manifest")
    runner = None
    window_predictor = None
    from scaldp.inference.window import WindowEvalPredictor

    if algorithm == "go2_depth_dagger":
        from scaldp.checkpoints.depth import validate_dagger_payload
        from scaldp.inference.loading import load_dagger_actor

        config, _ = validate_dagger_payload(payload)
        if depth_policy_schema(config) != schema:
            raise ValueError("DAgger checkpoint depth schema mismatch")
        runner = load_dagger_actor(payload, device=device)
        model = runner.student
    elif algorithm == "go2_depth_ppo":
        from rsl_rl.models import CNNModel
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )

        stamp = (payload.get("infos") or {}).get("depth_schema")
        if version == 2 and stamp != native_depth_checkpoint_stamp(task_id):
            raise ValueError("schema-2 depth PPO checkpoint stamp mismatch")
        if (
            version == 1
            and stamp is not None
            and stamp != native_depth_checkpoint_stamp(task_id)
        ):
            raise ValueError(
                "historical depth PPO checkpoint carries a conflicting stamp"
            )
        cfg = unitree_go2_depth_ppo_runner_cfg()
        obs = _groups(
            {
                "actor": torch.zeros(1, 47, device=device),
                "camera": torch.zeros(1, 1, 58, 87, device=device),
            }
        )
        model = CNNModel(
            obs,
            {"actor": ["actor", "camera"]},
            "actor",
            12,
            hidden_dims=cfg.actor.hidden_dims,
            activation=cfg.actor.activation,
            obs_normalization=True,
            distribution_cfg=cfg.actor.distribution_cfg,
            cnn_cfg=cfg.actor.cnn_cfg,
        ).to(device)
        state = payload.get("actor_state_dict") or {
            k[6:]: v
            for k, v in payload.get("model_state_dict", {}).items()
            if k.startswith("actor.")
        }
        if not isinstance(state, dict) or not state:
            raise ValueError("depth PPO checkpoint lacks actor CNNModel state")
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise ValueError("depth PPO CNNModel architecture mismatch") from error
    elif algorithm == "go2_depth_trudi":
        from scaldp.checkpoints.contracts import (
            depth_checkpoint_schemas,
            validate_base_checkpoint_payload,
        )
        from scaldp.observations.normalizer import DepthNormalizer

        profile = validate_base_checkpoint_payload(payload)
        c = payload["resolved_config"]
        if (
            profile.format_version != 5
            or depth_policy_schema(c) != schema
            or depth_checkpoint_schemas(c)["observation_schema"]
            != payload["observation_schema"]
        ):
            raise ValueError("guided depth checkpoint schema mismatch")
        d, n, k = c["diffusion"], c["network"], c["contract"]
        if generator is None:
            generator = torch.Generator(device=device).manual_seed(
                int(d.get("deployment_seed", 0))
            )
        from scaldp.policies.factory import build_actor
        from scaldp.policies.specs import actor_spec_from_checkpoint

        model = build_actor(actor_spec_from_checkpoint(payload)).to(device)
        window = actor_spec_from_checkpoint(payload).window
        try:
            model.load_state_dict(payload["actor"], strict=True)
        except RuntimeError as error:
            raise ValueError("guided depth CNN architecture mismatch") from error
        from scaldp.inference.loading import make_actor_normalizer
        from scaldp.observations.inputs import actor_camera_shape

        reads_camera = actor_camera_shape(c) is not None
        normalizer = make_actor_normalizer(
            k["actor_observation_dim"], actor_camera_shape(c),
            chan_delta=c["training"].get("normalizer_chan_delta", "pre")
        ).to(device)
        try:
            normalizer.load_state_dict(payload["actor_normalizer"], strict=True)
        except RuntimeError as error:
            raise ValueError("guided depth normalizer schema mismatch") from error
        if window is not None:
            window_predictor = WindowEvalPredictor(
                model, normalizer, window, sampler="ode", generator=generator
            )
            predictor = window_predictor
        else:
            predictor = lambda obs: model.sample(
                normalizer(torch.cat((obs["actor"], obs["camera"].flatten(1)), dim=1)
                           if reads_camera else obs["actor"]),
                sampler="ode",
                generator=generator,
            )
        metadata = {
            "sampler": "ode",
            "denoising_steps": d["steps"],
            "action_bounds": payload["action_bounds"],
        }
    else:
        raise ValueError(f"unknown depth actor algorithm: {algorithm}")
    model.eval().requires_grad_(False)
    if algorithm != "go2_depth_trudi":
        predictor = None

    def act(groups):
        obs = _groups(groups)
        with torch.no_grad():
            result = (
                runner.act(obs)
                if runner
                else predictor(obs)
                if predictor
                else model(obs)
            )
        if result.shape != (obs.batch_size[0], 12) or not torch.isfinite(result).all():
            raise ValueError("depth policy produced an invalid action batch")
        return result

    if window_predictor is not None:
        # PF4a 3: callers that see episode boundaries (the post-hoc depth eval
        # runner) reset the per-env carry here; repeat_first then fills the
        # window from the first post-reset frame.
        setattr(act, "reset", window_predictor.reset)
    result = (
        act,
        digest,
        {
            "loader": algorithm,
            "observation_groups": {"actor": [47], "camera": [1, 58, 87]},
            **(
                {
                    "actor_parameters": tuple(
                        name for name, _ in model.named_parameters()
                    )
                }
                if algorithm == "go2_depth_trudi"
                else {}
            ),
            "action_representation": "raw_ppo_space_mean",
            "evaluation_labels_required": False,
            **(metadata if algorithm == "go2_depth_trudi" else {}),
        },
    )
    return (*result, model) if return_model else result
