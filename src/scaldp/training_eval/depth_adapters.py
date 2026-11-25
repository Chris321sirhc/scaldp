"""Scope: evaluation.depth_adapters; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

Strict grouped-observation loaders for Go2 depth PPO and DAgger.
"""

from __future__ import annotations
from scaldp.observations.history import history_stamp
import logging
from collections.abc import Mapping
from pathlib import Path
import torch
import yaml
from scaldp.training_eval.policy_adapters import sha256

from scaldp.resources import source_root


def __getattr__(name):
    if name == "ROOT":
        return source_root()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make_depth_eval_runner(policy, config, device, logger=None):
    """Assemble the post-hoc runner without training, storage or teacher allocation."""
    from dataclasses import replace
    from types import SimpleNamespace
    from scaldp.observations.depth_transport import (
        CAMERA_SHAPE,
        PROPRIO_DIM,
        TRANSPORT_DIM,
    )
    from scaldp.config_guided import parse_guided_settings
    from scaldp.training_eval.routed_stratified import (
        POSTHOC_ATTRIBUTE,
        SinglePpoTrainer,
    )
    from scaldp.runs.runner import CTrudiMjlabRunner

    if (
        config.get("task_id")
        not in {"Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"}
        or not callable(policy.act_groups)
        or (policy.actor_obs_dim, policy.action_dim, policy.control_hz) != (47, 12, 50)
    ):
        raise ValueError(
            "depth evaluation requires a grouped Go2 depth policy and task"
        )
    validate_depth_eval_config(config)
    settings = parse_guided_settings(config)
    if settings is None:
        raise ValueError("depth evaluation requires protocol settings")
    settings = replace(
        settings, lambda_=0.0, teacher_action_distance=False, sde_pass=False
    )

    def sample(raw, sampler=None, generator=None):
        if sampler not in (None, "ode"):
            raise ValueError("depth evaluation requires the deterministic ODE protocol")
        if raw.ndim != 2 or raw.shape[1] != TRANSPORT_DIM:
            raise ValueError(
                "depth evaluation requires packed proprioception and camera"
            )
        return policy.act_groups(
            {
                "actor": raw[:, :PROPRIO_DIM],
                "camera": raw[:, PROPRIO_DIM:].reshape(-1, *CAMERA_SHAPE),
            }
        )

    runner = object.__new__(CTrudiMjlabRunner)
    runner.condition_report_extras = {
        "teacher_action_distance_unavailable_reason": "evaluation-only depth policy; teacher not constructed"
    }
    runner.config, runner.env = config, SimpleNamespace(device=torch.device(device))
    runner.logger = logger if logger is not None else SimpleNamespace(run_id=None)
    runner.trainer = SinglePpoTrainer(SimpleNamespace(sample=sample), settings)
    # R9 retained: runner.trainer.global_transitions only in make_depth_eval_runner. Populate only
    # the legacy checkpoint clocks used by the existing clip/evaluation protocol. Never claim a
    # resumed training clock or managed-attempt identity, import offline analysis, or alter the
    # learner state.
    runner.trainer.global_transitions = int(
        policy.metadata.get("global_transitions", 0)
    )
    runner._expected_contract = tuple(
        config["contract"][key]
        for key in ("actor_observation_dim", "critic_observation_dim", "action_dim")
    )
    runner._expected_step_dt = 1.0 / config["contract"]["control_frequency_hz"]
    runner._twist_metrics, runner._fix_evaluation_terrain, runner._guided_gate = (
        True,
        True,
        None,
    )
    setattr(runner, POSTHOC_ATTRIBUTE, True)
    return runner


def load_historical_depth_eval_config(path, shared=None, *, config_root=None):
    """Read a recorded schema-1 rough-depth overlay for evaluation only."""
    from scaldp.config import _merge, default_shared_path
    from scaldp.config_logging import resolve_logging

    path = Path(path)
    shared_path = Path(shared) if shared else default_shared_path(path)
    with shared_path.open(encoding="utf-8") as stream:
        base = yaml.safe_load(stream)
    with path.open(encoding="utf-8") as stream:
        overlay = yaml.safe_load(stream)
    if not isinstance(base, Mapping) or not isinstance(overlay, Mapping):
        raise ValueError("historical depth evaluation documents must be mappings")
    contract = overlay.get("contract")
    version = (
        contract.get("observation_schema_version")
        if isinstance(contract, Mapping)
        else None
    )
    if (
        overlay.get("task_id") != "Unitree-Go2-Rough-G1Cmd-Depth"
        or type(version) is not int
        or version != 1
    ):
        raise ValueError("historical depth reader requires rough task schema 1")
    config = _merge(dict(base), dict(overlay))
    resolve_logging(config, overlay=overlay, config_root=config_root)
    validate_depth_eval_config(config, config_root=config_root)
    return config


def validate_depth_eval_config(config, *, config_root=None):
    """Validate recorded depth identity without weakening training admission."""
    from scaldp.actions.bounds import resolve_action_bounds
    from scaldp.checkpoints.depth import _depth_reference_config
    from scaldp.checkpoints.contracts import (
        depth_checkpoint_schemas,
    )
    from scaldp.config import _validate_depth_contract
    from scaldp.config_guided import parse_guided_settings
    from scaldp.tasks import get_task_spec

    contract = config.get("contract") if isinstance(config, Mapping) else None
    version = (
        contract.get("observation_schema_version")
        if isinstance(contract, Mapping)
        else None
    )
    if type(version) is not int or version not in (1, 2):
        raise ValueError("depth evaluation requires integer observation schema 1 or 2")
    task_id = config.get("task_id")
    if version == 1:
        if task_id != "Unitree-Go2-Rough-G1Cmd-Depth":
            raise ValueError(
                "historical depth evaluation requires the rough depth task"
            )
        try:
            depth_checkpoint_schemas(config)
            bounds = config["diffusion"]["action_bounds"]
            if (
                not isinstance(bounds, Mapping)
                or not {"b", "c", "joints"} <= bounds.keys()
            ):
                raise ValueError(
                    "historical depth evaluation requires explicit union action bounds"
                )
            resolved = resolve_action_bounds(bounds, 12)
            if (
                len(resolved.joint_names or ()) != 12
                or parse_guided_settings(config) is None
            ):
                raise ValueError(
                    "historical depth evaluation requires 12-joint teacher settings"
                )
            if depth_policy_schema(config) != depth_policy_schema(
                _depth_reference_config(config_root=config_root),
                task_id=task_id,
                schema_version=1,
            ):
                raise ValueError(
                    "historical depth observation/action identity mismatch"
                )
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError("malformed historical depth evaluation config") from error
        return
    _validate_depth_contract(config, get_task_spec(task_id))


__all__ = [
    "Mapping",
    "Path",
    "ROOT",
    "_groups",
    "depth_policy_schema",
    "depth_policy_schema_version",
    "load_depth_model",
    "load_historical_depth_eval_config",
    "logging",
    "make_depth_eval_runner",
    "native_depth_checkpoint_stamp",
    "sha256",
    "torch",
    "validate_depth_eval_config",
    "yaml",
]


from scaldp.checkpoints.depth import (
    depth_policy_schema,
    native_depth_checkpoint_stamp,
    depth_policy_schema_version,
    _registered_schema_matches,
)

from scaldp.inference.inputs import _groups


def load_depth_model(
    path, expected_hash, schema, algorithm, device, generator=None, return_model=False
):
    """Keep the historical diagnostic log above actor-only reconstruction."""
    from scaldp.inference.adapters.depth import load_depth_model as load_source_model

    result = load_source_model(
        path, expected_hash, schema, algorithm, device, generator, return_model
    )
    logging.getLogger(__name__).info(
        "loaded %s observation groups actor=(N,47) camera=(N,1,58,87)", algorithm
    )
    return result
