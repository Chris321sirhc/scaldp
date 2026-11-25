"""Checkpoint-free training admission. Evaluation recipes never mutate training."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from .interfaces import EvalCell, FileRef, PolicyRef
from .spec import DeclarationError, _keys, _read, load_suite


class PreflightError(ValueError):
    """A managed producer cannot fulfil its declared evaluation contract."""


@dataclass(frozen=True)
class TrainingIntent:
    suite: FileRef
    conditions: tuple[str, ...]
    # The TRAINING family of the producing runner, never the eval loader:
    # both depth arms (canonical and gaussian_reverse_base) train under
    # go2_depth_trudi; the profile field tells them apart. go2_depth_gaussian
    # is an eval-side checkpoint loader picked from that profile
    # (eval/checkpoint_grid.py, inference/adapters/depth.py), not a family.
    actor_family: str
    profile: str
    observation_profile: str
    robot: str
    control_hz: int
    input_schema: Mapping[str, Any]
    action: Mapping[str, Any]
    history: Mapping[str, Any]
    normalization: Mapping[str, Any]
    metadata_promises: tuple[str, ...]
    training_task_id: str
    actor_reads_camera: bool | None = None


PROMISES = ("training_task_id", "input_schema", "action", "normalization", "suite")
FAMILIES = {
    "ppo_rsl_rl": {"ppo"},
    "go2_depth_ppo": {"ppo"},
    "go2_depth_privileged_ppo": {"ppo"},
    "ctrudi": {
        "canonical_reverse_base",
        "forward_trajectory_kl_base",
        "gaussian_reverse_base",
    },
    # PF7: the depth Gaussian student trains under the go2_depth_trudi family,
    # as the flat Gaussian arm trains under ctrudi; the profile tells them
    # apart. The eval_preflight record's actor_family is therefore this
    # training family even when the evaluation loads the checkpoint through
    # the go2_depth_gaussian loader -- that loader is a checkpoint reader
    # selected by profile (checkpoint_grid.py), not a family, and a
    # declaration naming it as a family is refused right here.
    "go2_depth_trudi": {"canonical_reverse_base", "gaussian_reverse_base"},
}
_FWDSCAN_PPO_TASKS = frozenset(
    f"Unitree-Go2-{family}-G1Cmd-FwdScan"
    for family in ("Stairs", "Slopes", "Rough", "Waves")
)


def _same(actual, expected, label):
    from .protocols.native import facts

    if facts(actual) != facts(expected):
        raise PreflightError(
            f"{label} mismatch; declare a compatible suite/actor or use a separate run"
        )


def _profile(task_id):
    from scaldp.tasks import get_task_spec

    spec = get_task_spec(task_id)
    return (
        spec,
        "depth" if spec.camera_shape else "scan" if spec.has_twist_command else "state",
    )


def describe_training_config(task_id, cfg):
    from .protocols.native import actor_observation_signature, describe_config

    spec, profile = _profile(task_id)
    cell = SimpleNamespace(
        condition=SimpleNamespace(observation_profiles={profile: {"task_id": task_id}}),
        policy=SimpleNamespace(observation_profile=profile),
    )
    _, observation, action = describe_config(cfg, cell)
    hz = 1 / (cfg.sim.mujoco.timestep * cfg.decimation)
    _same(hz, float(spec.control_frequency_hz), "control rate")
    return spec, actor_observation_signature(observation), action


def _history(observation):
    return {
        name: {
            key: value
            for key, value in group["fields"].items()
            if "history" in key or "flatten" in key
        }
        for name, group in observation["manager"].items()
    }


def _interface(observation):
    """Corruption enablement is a train/eval intervention, not input layout.

    Keep noise distributions, delays, term order, shapes and camera preprocessing.
    Only the group switch may differ between native training and play factories.
    """
    value = copy.deepcopy(observation)
    for group in value["manager"].values():
        group["fields"].pop("enable_corruption", None)
    return value


def trudi_normalization(config, spec):
    reads_camera = config.get("contract", {}).get("actor_reads_camera", bool(spec.camera_shape))
    return {
        "kind": "DepthNormalizer" if reads_camera else "EmpiricalNormalizer",
        "formula": "(x-mean)/sqrt(var+eps)",
        "eps": 0.01,
        "chan_delta": config["training"].get("normalizer_chan_delta", "pre"),
        "statistic_width": 47 if reads_camera else spec.actor_obs_dim,
        "camera": "identity" if reads_camera else None,
    }


def ppo_normalization(agent, spec):
    enabled = agent["actor"]["obs_normalization"]
    # The normalizer's width is the actor input width: the 1-D group for the
    # depth CNN actor, the whole critic group for the privileged MLP actor.
    width = spec.critic_obs_dim if reads_critic_group(agent) else spec.actor_obs_dim
    return {
        "kind": "EmpiricalNormalization" if enabled else "Identity",
        "formula": "(x-mean)/(std+eps)" if enabled else "identity",
        "eps": 0.01 if enabled else None,
        "statistic_width": width if enabled else 0,
        "camera": "identity" if spec.camera_shape else None,
    }


def check_intent(intent: TrainingIntent):
    """CPU factory check with no future checkpoint, optimizer or simulator."""
    from .protocols.native import (
        build_native_config,
        actor_observation_signature,
        describe_config,
    )

    if (
        intent.actor_family not in FAMILIES
        or intent.profile not in FAMILIES[intent.actor_family]
    ):
        raise PreflightError(
            "unsupported actor family/profile for the managed evaluator"
        )
    spec = None
    if intent.actor_family == "ppo_rsl_rl":
        spec, _ = _profile(intent.training_task_id)
        if (
            spec.analysis_profile != "go2_fwdscan_velocity"
            or intent.training_task_id not in _FWDSCAN_PPO_TASKS
        ):
            raise PreflightError(
                "native flat PPO normalization unsupported except for the four "
                "Go2 FwdScan expert tasks"
            )
    if intent.actor_family.startswith("go2_depth_") != (
        intent.observation_profile == "depth"
    ):
        raise PreflightError("actor family/input profile mismatch")
    if set(PROMISES) != set(intent.metadata_promises) or len(
        intent.metadata_promises
    ) != len(PROMISES):
        raise PreflightError(
            "unfulfilled metadata requirement: declare exactly " + ", ".join(PROMISES)
        )
    if not isinstance(intent.normalization, Mapping):
        raise PreflightError("normalization descriptor must be a mapping")
    if spec is None:
        spec, _ = _profile(intent.training_task_id)
    if intent.actor_family in {"ctrudi", "go2_depth_trudi"}:
        chan = intent.normalization.get("chan_delta")
        if chan not in {"pre", "post"}:
            raise PreflightError("unsupported normalizer Chan delta convention")
        normalization_config = {"training": {"normalizer_chan_delta": chan}}
        if intent.actor_reads_camera is not None:
            if type(intent.actor_reads_camera) is not bool:
                raise PreflightError("actor camera use must be a boolean")
            normalization_config["contract"] = {
                "actor_reads_camera": intent.actor_reads_camera
            }
        expected_normalization = trudi_normalization(normalization_config, spec)
    elif intent.actor_family == "ppo_rsl_rl":
        expected_normalization = {
            "kind": "EmpiricalNormalization",
            "formula": "(x-mean)/(std+eps)",
            "eps": 0.01,
            "statistic_width": 388,
            "camera": None,
        }
    else:
        # statistic_width is the actor normalizer's width: the 47 proprio terms
        # for the depth CNN actor, the whole critic group for the privileged
        # MLP actor (privfb PF4).
        expected_normalization = {
            "kind": "EmpiricalNormalization",
            "formula": "(x-mean)/(std+eps)",
            "eps": 0.01,
            "statistic_width": (
                spec.critic_obs_dim
                if intent.actor_family == "go2_depth_privileged_ppo"
                else 47
            ),
            "camera": "identity",
        }
    _same(intent.normalization, expected_normalization, "normalization")
    suite = load_suite(intent.suite.path)
    if suite.source.sha256 != intent.suite.sha256:
        raise PreflightError(f"suite SHA-256 mismatch: {intent.suite.path}")
    if not intent.conditions or len(set(intent.conditions)) != len(intent.conditions):
        raise PreflightError("declare nonempty unique evaluation conditions")
    for name in intent.conditions:
        if name not in suite.conditions:
            raise PreflightError(f"unknown suite condition {name!r}")
        condition = suite.conditions[name]
        if intent.observation_profile not in condition.observation_profiles:
            raise PreflightError(f"{name}: input profile not admitted")
        _same(intent.robot, condition.robot, "robot")
        _same(intent.control_hz, condition.control_hz, "control rate")
        # FileRef is an opaque placeholder here. It is never opened or hashed.
        policy = PolicyRef(
            "training-intent",
            intent.actor_family,
            intent.observation_profile,
            FileRef(Path("future-checkpoint"), ""),
            "deterministic_mean",
            {},
        )
        cell = EvalCell(
            "training-preflight",
            "training-preflight",
            suite.id,
            policy,
            condition,
            (condition.rows or (None,))[0],
            condition.episodes,
            1.0,
        )
        if condition.protocol in {"mixed_grid_v1", "terrain_subset_v1"}:
            from scaldp.eval.protocols.mixed import build_mixed_config

            cfg = build_mixed_config(cell)
        else:
            cfg = build_native_config(cell)
        _, obs, action = describe_config(cfg, cell)
        obs = actor_observation_signature(obs)
        _same(
            _interface(intent.input_schema),
            _interface(obs),
            "actor input/schema/history",
        )
        _same(intent.history, _history(obs), "actor history")
        _same(intent.action, action, "action/joint order/execution")
    return suite


def prepare_training(
    declaration,
    *,
    task_id,
    env_cfg,
    actor_family,
    profile,
    normalization,
    resume=None,
    legacy_resume=False,
    guided_teacher=None,
    actor_reads_camera=None,
):
    """Check the declaration before allocation; legacy requires checkpoint evidence."""
    if legacy_resume:
        if declaration:
            raise PreflightError(
                "legacy-resume cannot bypass a declared evaluation suite"
            )
        if not resume or not Path(resume).is_file():
            raise PreflightError(
                "legacy-resume requires an existing historical checkpoint"
            )
        import torch

        payload = torch.load(resume, map_location="cpu", weights_only=False)
        previous = (payload.get("metadata") or {}).get("eval_preflight") or (
            payload.get("infos") or {}
        ).get("eval_preflight")
        if previous and previous.get("mode") != "legacy_resume":
            raise PreflightError(
                "managed checkpoint requires its original suite declaration"
            )
        if (payload.get("resolved_config") or {}).get("eval_preflight"):
            raise PreflightError("managed checkpoint cannot resume as legacy")
        return {
            "schema": "training-preflight/v1",
            "mode": "legacy_resume",
            "source_checkpoint": str(Path(resume).resolve()),
            "source_sha256": hashlib.sha256(Path(resume).read_bytes()).hexdigest(),
            "compatibility": "unknown; no suite provenance inferred",
        }
    if not declaration:
        raise PreflightError(
            "fresh managed launch requires eval_preflight (training-intent/v1 YAML); historical continuation requires --legacy-eval-resume and an existing checkpoint"
        )
    path, obj, ref = _read(resolve_declaration(declaration))
    _keys(obj, {"schema", "suite", "conditions", "actor", "metadata_promises"})
    if obj["schema"] != "training-intent/v1":
        raise PreflightError("expected training-intent/v1")
    _keys(obj["suite"], {"path", "sha256"})
    a = obj["actor"]
    _keys(
        a,
        {
            "family",
            "profile",
            "observation_profile",
            "robot",
            "control_hz",
            "schema_version",
            "normalization",
            "history",
        },
    )
    spec, observation, action = describe_training_config(task_id, env_cfg)
    for actual, expected, label in (
        (actor_family, a["family"], "actor family"),
        (profile, a["profile"], "actor profile"),
        (observation["profile"], a["observation_profile"], "input profile"),
        (spec.robot, a["robot"], "robot"),
        (spec.control_frequency_hz, a["control_hz"], "control rate"),
        (observation["schema_version"], a["schema_version"], "schema version"),
        (normalization, a["normalization"], "normalization"),
        (_history(observation), a["history"], "history"),
    ):
        _same(actual, expected, label)
    if not isinstance(obj["conditions"], list) or not all(
        isinstance(x, str) for x in obj["conditions"]
    ):
        raise PreflightError("conditions must be a list of suite condition IDs")
    if not isinstance(obj["metadata_promises"], list) or not all(
        isinstance(x, str) for x in obj["metadata_promises"]
    ):
        raise PreflightError("metadata_promises must be a list")
    intent = TrainingIntent(
        FileRef((path.parent / obj["suite"]["path"]).resolve(), obj["suite"]["sha256"]),
        tuple(obj["conditions"]),
        actor_family,
        profile,
        observation["profile"],
        spec.robot,
        spec.control_frequency_hz,
        observation,
        action,
        _history(observation),
        normalization,
        tuple(obj["metadata_promises"]),
        task_id,
        actor_reads_camera=actor_reads_camera,
    )
    suite = check_intent(intent)
    record = {
        "schema": "training-preflight/v1",
        "mode": "managed",
        "declaration": {"path": str(ref.path), "sha256": ref.sha256},
        "suite": {
            "schema": "eval-suite/v1",
            "id": suite.id,
            "path": str(suite.source.path),
            "sha256": suite.source.sha256,
        },
        "conditions": list(intent.conditions),
        "actor_family": actor_family,
        "profile": profile,
        "training_task_id": task_id,
        "robot": spec.robot,
        "control_hz": spec.control_frequency_hz,
        "input_schema": observation,
        "action": action,
        "history": intent.history,
        "normalization": normalization,
        "metadata_promises": list(intent.metadata_promises),
    }
    if guided_teacher is not None:
        # A privileged guided teacher is part of the run's input identity; recorded
        # (and resume-compared) only when set, so older records compare unchanged.
        record["teacher_kind"] = guided_teacher.get("kind")
        record["teacher_loader"] = guided_teacher.get("loader")
    if resume:
        import torch

        payload = torch.load(resume, map_location="cpu", weights_only=False)
        previous = (payload.get("metadata") or {}).get("eval_preflight") or (
            payload.get("infos") or {}
        ).get("eval_preflight")
        if not previous:
            raise PreflightError(
                "historical checkpoint has no managed intent; use explicit legacy-resume without a declaration"
            )
        for key in (
            "suite",
            "conditions",
            "actor_family",
            "profile",
            "training_task_id",
            "input_schema",
            "action",
            "normalization",
        ):
            _same(previous.get(key), record[key], "resume " + key)
        for key in ("teacher_kind", "teacher_loader"):
            if key in record:
                _same(previous.get(key), record[key], "resume " + key)
    return record


def prepare_trudi(config, *, resume=None, legacy_resume=False):
    # Existing checkpoints alone permit historical continuation; fresh omissions
    # still fail. A declaration always selects the managed checks.
    legacy_resume = not config.get("eval_preflight") and (legacy_resume or bool(resume))
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    spec, p = _profile(config["task_id"])
    contract = config["contract"]
    for key, value in (
        ("actor_observation_dim", spec.actor_obs_dim),
        ("action_dim", spec.action_dim),
        ("control_frequency_hz", spec.control_frequency_hz),
    ):
        _same(contract[key], value, "training contract " + key)
    if "observation_schema_version" in contract:
        _same(
            contract["observation_schema_version"],
            spec.observation_schema_version,
            "training schema version",
        )
    if spec.camera_shape:
        _same(
            contract.get("camera_shape"),
            list(spec.camera_shape),
            "training camera shape",
        )
    teacher_block = (config.get("guided_distillation") or {}).get("teacher") or {}
    guided_teacher = None
    if teacher_block.get("loader") == "privileged_ppo":
        guided_teacher = {
            "kind": contract.get("teacher_kind"),
            "loader": teacher_block.get("loader"),
        }
    return prepare_training(
        config.get("eval_preflight"),
        task_id=spec.task_id,
        env_cfg=load_env_cfg(spec.task_id, play=False),
        actor_family="go2_depth_trudi" if p == "depth" else "ctrudi",
        profile=config["algorithm_profile"],
        normalization=trudi_normalization(config, spec),
        resume=resume,
        legacy_resume=legacy_resume,
        guided_teacher=guided_teacher,
        actor_reads_camera=contract.get("actor_reads_camera"),
    )


def _live_env(env):
    visited = set()
    while id(env) not in visited:
        visited.add(id(env))
        if hasattr(env, "cfg") and hasattr(env, "step_dt"):
            return env
        env = getattr(env, "unwrapped", None) or getattr(env, "env", None)
        if env is None:
            break
    raise PreflightError("constructed environment exposes no cfg/step_dt descriptor")


def check_environment(record, env):
    """Check the allocated environment before opening the training logger."""
    if record["mode"] == "legacy_resume":
        return record
    raw = _live_env(env)
    _, observation, action = describe_training_config(
        record["training_task_id"], raw.cfg
    )
    for actual, expected, label in (
        (observation, record["input_schema"], "actual input/schema/history"),
        (action, record["action"], "actual action/joint execution"),
        (1 / float(raw.step_dt), float(record["control_hz"]), "actual control rate"),
    ):
        _same(actual, expected, label)
    return record


def check_live(record, env, actor, normalization, *, family, profile):
    """Verify actual configured inputs/actions and actor dimensions before updates."""
    if record["mode"] == "legacy_resume":
        return record
    check_environment(record, env)
    spec, observation, _ = describe_training_config(
        record["training_task_id"], _live_env(env).cfg
    )
    for actual, expected, label in (
        (family, record["actor_family"], "actual actor family"),
        (profile, record["profile"], "actual actor profile"),
        (normalization, record["normalization"], "actual normalization"),
    ):
        _same(actual, expected, label)
    expected_class = (
        "CNNModel"
        if family == "go2_depth_ppo"
        else "MLPModel"
        if family in ("ppo_rsl_rl", "go2_depth_privileged_ppo")
        else "GaussianActor"
        if profile == "gaussian_reverse_base"
        else "DiffusionActor"
    )
    _same(type(actor).__name__, expected_class, "actual actor class")
    if family in {"ctrudi", "go2_depth_trudi"}:
        _same(actor.observation_dim, spec.actor_obs_dim, "actual actor input width")
        _same(actor.action_dim, spec.action_dim, "actual actor action width")
    else:
        import torch
        from tensordict import TensorDict

        if family == "go2_depth_privileged_ppo":
            # The privileged actor is an MLP over the clean critic group; the
            # declared input schema stays the depth env's actor+camera interface.
            _same(actor.obs_dim, spec.critic_obs_dim, "actual actor input width")
            groups = {
                "critic": torch.zeros(
                    (1, spec.critic_obs_dim), device=next(actor.parameters()).device
                )
            }
        else:
            _same(
                actor.obs_dim,
                47 if spec.camera_shape else spec.actor_obs_dim,
                "actual actor input width",
            )
            groups = {
                name: torch.zeros((1, *shape), device=next(actor.parameters()).device)
                for name, shape in observation["groups"].items()
            }
        training = actor.training
        try:
            actor.eval()
            with torch.no_grad():
                output = actor(TensorDict(groups, batch_size=[1]))
            _same(list(output.shape), [1, spec.action_dim], "actual actor action width")
        finally:
            actor.train(training)
    return dict(record, actual_checked=True, actor_class=type(actor).__name__)


def check_trudi_live(record, env, runner):
    trainer = getattr(runner.trainer, "base", runner.trainer)
    normalizer = trainer.actor_normalizer
    spec, _ = _profile(record.get("training_task_id", runner.config["task_id"]))
    reads_camera = runner.config.get("contract", {}).get("actor_reads_camera", bool(spec.camera_shape))
    normalization = {
        "kind": type(normalizer).__name__,
        "formula": "(x-mean)/sqrt(var+eps)",
        "eps": normalizer.eps,
        "chan_delta": normalizer.chan_delta,
        "statistic_width": normalizer.mean.numel(),
        "camera": "identity" if reads_camera else None,
    }
    return check_live(
        record,
        env,
        trainer.actor,
        normalization,
        family="go2_depth_trudi" if spec.camera_shape else "ctrudi",
        profile=trainer.PROFILE_NAME,
    )


def stamp_runner(runner, record):
    """Stamp future saves, including trainers rebuilt by boundary restarts."""
    original_save = runner.save

    def save(*args, **kwargs):
        trainer = runner.trainer
        # R9 retained: stamp_runner installs a persistent runner.save wrapper that calls the
        # captured original. It stamps each trainer once by replacing checkpoint_payload and setting
        # _eval_preflight_stamped; no restoration is promised. Keep the private stamp check and both
        # assignments together. Never create a new attempt identity, alter payload math, or import a
        # learner to verify a receipt.
        if not getattr(trainer, "_eval_preflight_stamped", False):
            original_payload = trainer.checkpoint_payload

            def payload(metadata=None):
                metadata = dict(metadata or {})
                metadata["eval_preflight"] = copy.deepcopy(record)
                return original_payload(metadata)

            # R9 retained: stamp_runner installs a persistent runner.save wrapper that calls the
            # captured original. It stamps each trainer once by replacing checkpoint_payload and
            # setting _eval_preflight_stamped; no restoration is promised. Keep the private stamp
            # check and both assignments together. Never create a new attempt identity, alter
            # payload math, or import a learner to verify a receipt.
            trainer.checkpoint_payload = payload
            trainer._eval_preflight_stamped = True
        return original_save(*args, **kwargs)

    runner.save = save


def write_record(directory, record):
    path = Path(directory) / "eval_preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def resume_candidate(explicit, directory):
    if explicit:
        return explicit
    if not directory:
        return None
    import re

    candidates = [
        (int(m.group(1)), p)
        for p in Path(directory).glob("model_*.pt")
        if (m := re.fullmatch(r"model_(\d+)\.pt", p.name)) and p.is_file()
    ]
    return str(max(candidates)[1]) if candidates else None


def prepare_ppo(task_id, cfg, *, resume=None):
    from dataclasses import asdict
    from mjlab.tasks.registry import load_rl_cfg

    legacy_resume = not cfg.eval_preflight and (cfg.legacy_eval_resume or bool(resume))
    if legacy_resume or not cfg.eval_preflight:
        # Historical tasks need no invented registry/suite identity. A fresh
        # omission fails with the same actionable message before task lookup.
        return prepare_training(
            cfg.eval_preflight,
            task_id=task_id,
            env_cfg=cfg.env,
            actor_family="unknown",
            profile="ppo",
            normalization={},
            resume=resume,
            legacy_resume=legacy_resume,
        )
    spec, profile = _profile(task_id)
    agent = asdict(cfg.agent)
    # The privileged teacher route (privfb PF4) has its own actor family: an MLP
    # over the critic group, not the depth CNN actor of the schema-2 student.
    actor_family = (
        "go2_depth_privileged_ppo"
        if reads_critic_group(agent)
        else "go2_depth_ppo"
        if profile == "depth"
        else "ppo_rsl_rl"
    )
    record = prepare_training(
        cfg.eval_preflight,
        task_id=task_id,
        env_cfg=cfg.env,
        actor_family=actor_family,
        profile="ppo",
        normalization=ppo_normalization(agent, spec),
        resume=resume,
        legacy_resume=legacy_resume,
    )
    if record["mode"] == "legacy_resume":
        return record
    expected = load_rl_cfg(task_id)
    for key in ("actor", "obs_groups", "clip_actions"):
        _same(agent[key], asdict(expected)[key], "PPO " + key)
    return record


def check_ppo_live(record, env, runner):
    if record["mode"] == "legacy_resume":
        return record
    actor = runner.alg.actor
    spec, _ = _profile(record["training_task_id"])
    n = actor.obs_normalizer
    enabled = type(n).__name__ != "Identity"
    normalization = {
        "kind": type(n).__name__,
        "formula": "(x-mean)/(std+eps)" if enabled else "identity",
        "eps": float(n.eps) if enabled else None,
        "statistic_width": actor.obs_dim if enabled else 0,
        "camera": "identity" if spec.camera_shape else None,
    }
    return check_live(
        record, env, actor, normalization, family=record["actor_family"], profile="ppo"
    )


REPO_ROOT = Path(__file__).resolve().parents[3]


def reads_critic_group(agent) -> bool:
    """The privileged teacher route: its actor MLP reads the clean critic group only.

    The producing runner cfg (unitree_rl_mjlab .../go2/depth_rl_cfg.py
    `unitree_go2_depth_privileged_ppo_runner_cfg`) sets
    obs_groups={'actor': ('critic',), 'critic': ('critic',)}, which is what
    makes the actor's normalizer 1222-wide instead of the depth CNN actor's
    47 proprio terms (privfb PF4).
    """
    return tuple((agent.get("obs_groups") or {}).get("actor", ())) == ("critic",)


def resolve_declaration(declaration):
    """Locate a training-intent YAML given as a path relative to cwd or the scaldp root.

    The PPO launcher runs scripts/train.py from unitree_rl_mjlab/, so the
    campaign's ``configs/trudi/...`` does not exist under cwd (PF4 KIT K2). A
    relative path is tried against cwd first, then the scaldp repo root; both
    are named when neither exists.
    """
    path = Path(declaration)
    if path.is_absolute():
        tried = [path]
    else:
        tried = [Path.cwd() / path, REPO_ROOT / path]
    for candidate in tried:
        if candidate.is_file():
            return candidate.resolve()
    raise PreflightError(
        "training-intent YAML not found; tried " + ", ".join(str(p) for p in tried)
    )
