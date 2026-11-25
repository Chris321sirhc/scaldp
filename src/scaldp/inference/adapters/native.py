"""Recorded training task recipes; resolves native definitions without an env."""

from __future__ import annotations
from types import SimpleNamespace

# R9 retained: scaldp.eval.protocols.native.actor_observation_signature,
# scaldp.eval.protocols.native.describe_config only. This exact frozen source record/receipt or
# actor-factory interface preserves source admission. Keep lazy construction scope. Never import
# managed eval.runner, lifecycle runners or construct a trainer/teacher/optimizer here.
from scaldp.eval.protocols.native import actor_observation_signature, describe_config


def source_recipe(ref):
    """Resolve the recorded TRAINING task through approved source, never the target.

    No environment is instantiated. Actor recipes come from the registered source
    task; historical overrides need a pinned complete source descriptor.
    """
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from scaldp.tasks import get_task_spec
    from scaldp.envs.recipe import _restore_bare_actor_unoise
    import copy

    task = ref.provenance.get("training_task_id")
    spec = get_task_spec(task)
    profile = (
        "depth" if spec.camera_shape else "scan" if spec.has_twist_command else "state"
    )
    if profile != ref.observation_profile:
        raise ValueError("source observation profile mismatch")
    cfg = copy.deepcopy(load_env_cfg(task, play=True))
    if profile == "scan":
        _restore_bare_actor_unoise(cfg, load_env_cfg(task, play=False))
    cell = SimpleNamespace(
        condition=SimpleNamespace(observation_profiles={profile: {"task_id": task}}),
        policy=SimpleNamespace(observation_profile=profile),
    )
    _, observation, action = describe_config(cfg, cell)
    hz = 1 / (cfg.sim.mujoco.timestep * cfg.decimation)
    if abs(hz - spec.control_frequency_hz) > 1e-9:
        raise ValueError("source rate mismatch")
    return spec, cfg, actor_observation_signature(observation), action
