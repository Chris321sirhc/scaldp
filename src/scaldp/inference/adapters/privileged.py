"""Managed inference for the stamped Go2 PPO actor over clean critic inputs."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

from .common import (
    UnsupportedActor,
    description,
    freeze_module,
    plain_recipe,
    read_source,
    validate_normalizer_state,
)
from .flat import _ppo_normalizer_eps

TASKS = {
    "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
    "Unitree-Go2-Rough-G1Cmd-Depth-Privileged",
}


def construct(ref, payload, device):
    from mjlab.tasks.registry import load_env_cfg
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    from src.tasks.velocity.config.go2.depth_rl_cfg import (
        unitree_go2_depth_privileged_ppo_runner_cfg,
    )
    from scaldp.tasks import get_task_spec
    from scaldp.inference.contracts import _contract_from_stamp

    # R9 retained: scaldp.eval.protocols.native.describe_config,
    # scaldp.eval.protocols.native.actor_observation_signature,
    # scaldp.eval.protocols.native.policy_observation_signature only. This exact frozen source
    # record/receipt or actor-factory interface preserves source admission. Keep lazy construction
    # scope. Never import managed eval.runner, lifecycle runners or construct a
    # trainer/teacher/optimizer here.
    from scaldp.eval.protocols.native import (
        describe_config,
        actor_observation_signature,
        policy_observation_signature,
    )

    task = ref.provenance["training_task_id"]
    if task not in TASKS or ref.observation_profile != "depth":
        raise ValueError(
            "privileged PPO requires a registered Go2 Depth-Privileged source task"
        )
    if ref.sampling != "deterministic_mean":
        raise ValueError("privileged PPO requires deterministic_mean")
    source = read_source(ref)
    baseline = source.get("baseline_config")
    if not isinstance(baseline, dict):
        raise UnsupportedActor(
            "privileged PPO needs pinned ppo_run_identity baseline_config"
        )
    agent, env = baseline.get("agent", {}), baseline.get("env", {})
    cfg = unitree_go2_depth_privileged_ppo_runner_cfg()
    if (
        agent.get("seed") != ref.provenance["training_seed"]
        or agent.get("obs_groups") != {"actor": ["critic"], "critic": ["critic"]}
        or agent.get("clip_actions") is not None
    ):
        raise ValueError(
            "privileged PPO producer seed/groups/action convention mismatch"
        )
    for key in (
        "class_name",
        "hidden_dims",
        "activation",
        "obs_normalization",
        "distribution_cfg",
        "cnn_cfg",
    ):
        # R9 retained: getattr only in construct. Read only the recorded source attribute roster to
        # verify or reconstruct the admitted actor. Never import lifecycle runners, construct
        # trainers/teachers, or broaden the accepted source schema.
        if plain_recipe(agent.get("actor", {}).get(key)) != plain_recipe(
            getattr(cfg.actor, key)
        ):
            raise ValueError("privileged PPO producer actor " + key + " mismatch")
    train = load_env_cfg(task, play=False)
    if plain_recipe(env.get("observations", {}).get("critic")) != plain_recipe(
        train.observations["critic"]
    ):
        raise ValueError("privileged PPO recorded source critic recipe mismatch")
    if plain_recipe(env.get("actions")) != plain_recipe(train.actions):
        raise ValueError("privileged PPO recorded source action execution mismatch")
    for sensor in train.scene.sensors:
        if sensor.name in {"terrain_scan", "forward_terrain_scan"}:
            recorded = [
                s
                for s in env.get("scene", {}).get("sensors", ())
                if s.get("name") == sensor.name
            ]
            if len(recorded) != 1 or plain_recipe(recorded[0]) != plain_recipe(sensor):
                raise ValueError(
                    "privileged PPO recorded source scan mismatch: " + sensor.name
                )
    if (
        env.get("decimation") != train.decimation
        or env.get("sim", {}).get("mujoco", {}).get("timestep")
        != train.sim.mujoco.timestep
    ):
        raise ValueError("privileged PPO recorded source control rate mismatch")
    iteration, n, steps = (
        payload.get("iter"),
        env.get("scene", {}).get("num_envs"),
        agent.get("num_steps_per_env"),
    )
    if (
        type(iteration) is not int
        or iteration < 0
        or any(type(v) is not int or v <= 0 for v in (n, steps))
    ):
        raise ValueError("privileged PPO producer clock fields missing")
    transitions = (iteration + 1) * n * steps
    if transitions != ref.provenance["transitions"]:
        raise ValueError("privileged PPO transition clock mismatch")
    contract = _contract_from_stamp(
        (payload.get("infos") or {}).get("privileged_teacher")
    )
    spec = get_task_spec(task)
    # Describe source inputs from the producing task, then compare the target separately.
    cell = SimpleNamespace(
        condition=SimpleNamespace(observation_profiles={"depth": {"task_id": task}}),
        policy=ref,
    )
    _, observation, action = describe_config(
        copy.deepcopy(load_env_cfg(task, play=True)), cell
    )
    observation = policy_observation_signature(observation, ref.loader)
    for key, value in (
        ("joint_order", contract.joint_order),
        ("resolved_scale", contract.action_scale),
        ("resolved_offset", contract.action_offset),
    ):
        # Producer stamps resolve float32 action tensors; config facts use Python floats.
        if key == "joint_order":
            equal = list(value) == action[key]
        else:
            equal = torch.equal(
                torch.tensor(value, dtype=torch.float32),
                torch.tensor(action[key], dtype=torch.float32),
            )
        if not equal:
            raise ValueError("privileged PPO stamp action " + key + " mismatch")
    state = payload.get("actor_state_dict") or {
        k[6:]: v
        for k, v in payload.get("model_state_dict", {}).items()
        if k.startswith("actor.")
    }
    weight = state.get("mlp.0.weight") if isinstance(state, dict) else None
    if not torch.is_tensor(weight) or weight.ndim != 2 or weight.shape[1] != 1222:
        raise ValueError(
            "privileged PPO requires a 1222-input MLP; camera/depth CNN and flat 234 checkpoints refused"
        )
    normalizer = {
        k[len("obs_normalizer.") :]: v
        for k, v in state.items()
        if k.startswith("obs_normalizer.")
    }
    validate_normalizer_state(normalizer, 1222, rsl=True)
    obs = TensorDict(
        {"critic": torch.zeros(1, 1222, device=device)}, batch_size=[1], device=device
    )
    model = MLPModel(
        obs,
        {"actor": ["critic"]},
        "actor",
        12,
        hidden_dims=cfg.actor.hidden_dims,
        activation=cfg.actor.activation,
        obs_normalization=True,
        distribution_cfg=copy.deepcopy(cfg.actor.distribution_cfg),
    ).to(device)
    preflight = (payload.get("infos") or {}).get("eval_preflight")
    eps_record = {}
    if preflight and preflight.get("mode") == "managed":
        if (
            preflight.get("training_task_id") != task
            or preflight.get("actor_family") != ref.loader
        ):
            raise ValueError("privileged PPO checkpoint preflight identity mismatch")
        normalization = preflight.get("normalization", {})
        if (
            normalization.get("formula") != "(x-mean)/(std+eps)"
            or normalization.get("statistic_width") != 1222
        ):
            raise ValueError(
                "privileged PPO checkpoint normalization semantics mismatch"
            )
        eps_record = {"normalizer_eps": normalization.get("eps")}
    eps, eps_sources = _ppo_normalizer_eps(payload, source, eps_record)
    eps_sources = [
        name.replace(
            "producer.row.normalizer_eps",
            "checkpoint.infos.eval_preflight.normalization.eps",
        )
        for name in eps_sources
    ]
    if eps is not None:
        model.obs_normalizer.eps = eps
    model.load_state_dict(state, strict=True)
    freeze_module(model)
    normalization = {
        "kind": "rsl_rl.EmpiricalNormalization",
        "formula": "(x-mean)/(std+eps)",
        "eps": model.obs_normalizer.eps,
        "eps_source": eps_sources or ["rsl_rl producer default"],
        "groups": ["critic"],
        "statistic_width": 1222,
        "camera": None,
        "updates_enabled": False,
    }
    architecture = {
        "class": "MLPModel",
        "actor_config": plain_recipe(cfg.actor),
        "groups": ["critic"],
    }
    described = description(
        ref,
        spec,
        actor_observation_signature(observation),
        action,
        architecture,
        normalization,
        extra={
            "iteration": iteration,
            "transitions": transitions,
            "transition_convention": "(iter+1)*num_envs*num_steps_per_env",
        },
    )
    return (
        described,
        model,
        None,
        lambda groups, context, generator: model(
            TensorDict(
                {"critic": groups["critic"]},
                batch_size=[groups["critic"].shape[0]],
                device=groups["critic"].device,
            )
        ),
    )


from pathlib import Path
from scaldp.checkpoints.source import sha256
from scaldp.inference.contracts import _contract_from_stamp, STAMP_KEY

PRIVILEGED_ACTOR_HIDDEN_DIMS = (512, 256, 128)
PRIVILEGED_ACTOR_ACTIVATION = "elu"


def load_privileged_ppo_actor(path, sha256_digest, *, device="cpu"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"privileged teacher checkpoint missing: {path}")
    digest = sha256(path)
    if not isinstance(sha256_digest, str) or digest != sha256_digest:
        raise ValueError(f"privileged teacher SHA-256 mismatch for {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    contract = _contract_from_stamp((payload.get("infos") or {}).get(STAMP_KEY))
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = TensorDict(
        {"critic": torch.zeros(1, contract.observation_dim, device=device)},
        batch_size=[1],
        device=device,
    )
    model = MLPModel(
        obs,
        {"actor": ("critic",)},
        "actor",
        contract.action_dim,
        hidden_dims=PRIVILEGED_ACTOR_HIDDEN_DIMS,
        activation=PRIVILEGED_ACTOR_ACTIVATION,
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ).to(device)
    state = payload.get("actor_state_dict") or {
        key[6:]: value
        for key, value in payload.get("model_state_dict", {}).items()
        if key.startswith("actor.")
    }
    if not isinstance(state, dict) or not state:
        raise ValueError("privileged PPO checkpoint lacks actor MLPModel state")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError("privileged PPO MLPModel architecture mismatch") from error
    return model, digest, contract
