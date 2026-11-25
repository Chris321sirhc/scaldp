"""Compose run guidance and optional supervision over environment recipes.
Scope: Run-boundary environment composition; build_routed_mixed_env and
build_mixed_run_env resolve a frozen run config, build_mixed_family_env adds
oracle labels, build_flat_task_env wraps a flat adapter, and build_run_env
selects among them.
Non-goals: No trainer construction, teacher loading, checkpoint IO, logging or
playback; routed guidance parsing defers to supervision.config.parse_guided_settings.
Shapes: Grid geometry (num_rows, num_cols, difficulty_range) comes from the
config terrain block; adapters keep their registry observation/action contracts;
the action recipe applies the configured action_dim.
Dtype/device: The device string is forwarded to the underlying builders; no
tensor work happens here.
RNG: Seeds pass through to the mixed/mjlab builders unchanged; no extra draws,
and build_flat_task_env preserves the historical second reset after
build_mjlab_env.
Gradients: Composition adds no learner graph.
State identity: Routed and unguided builds freeze the config snapshot before
composing and never mutate the caller's mapping; mixed worlds wrap their
simulator exactly once, and the flat path keeps its documented double reset.
Configuration: build_run_env dispatches on task_id and terrain families: mixed
depth runs refuse teacher routing and explicit difficulty overrides, routed
Candidate-A runs require a routed guided_distillation block, and everything else
goes to build_mjlab_env. terrain.spawn_lift is opt-in (default off) and reaches only the trainer's
own environment: build_run_env reads it and passes waves_spawn_lift to
build_mixed_run_env, build_routed_mixed_env, or build_mjlab_env. The mixed
builders take waves_spawn_lift explicitly (default False), so in-training
evaluation, qualitative media, playback and diagnostics retain native resets.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from scaldp.config_guided import parse_guided_settings
from scaldp.actions.specs import ActionRecipe
from scaldp.envs.recipe import freeze_config
from scaldp.envs.spawn_lift import spawn_lift_requested
from scaldp.envs.mixed import build_mixed_env


def build_routed_mixed_env(
    config: Mapping[str, Any],
    num_envs: int,
    device: str,
    seed: int,
    *,
    terrain_levels_curriculum: bool = True,
    capture_twist_snapshot: bool = False,
    render_mode: str | None = None,
    configure_env_cfg: Callable[[Any], None] | None = None,
    waves_spawn_lift: bool = False,
) -> Any:
    """Resolve legacy routed declarations at the run boundary, then compose labels."""
    from scaldp.rewards.specs import config_action_rate_half_widths

    snapshot = freeze_config(config)
    settings = parse_guided_settings(snapshot)
    if settings is None or settings.routing is None:
        raise ValueError(
            "the routed mixed grid requires a routed guided_distillation block"
        )
    terrain = snapshot["terrain"]
    route = config_action_rate_half_widths(snapshot)
    action_recipe = ActionRecipe.from_config(
        snapshot, int(snapshot["contract"]["action_dim"])
    )

    def configure_metrics(env_cfg: Any) -> None:
        if configure_env_cfg is not None:
            configure_env_cfg(env_cfg)
        action_recipe.apply(env_cfg)
        if snapshot.get("contract", {}).get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
            from scaldp.envs.recipe import configure_scan_teacher_input

            configure_scan_teacher_input(
                env_cfg,
                "Unitree-Go2-Rough-G1Cmd-FwdScan"
                if snapshot["contract"]["teacher_kind"] == "fwdscan_actor"
                else "Unitree-Go2-Rough-G1Cmd",
            )

    return build_mixed_family_env(
        num_envs,
        device,
        int(seed),
        task_id=str(snapshot["task_id"]),
        families=settings.routing.families,
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        terrain_seed=int(terrain["seed"]),
        difficulty_range=tuple(float(value) for value in terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(
            terrain["restrict_to_teacher_subterrains"]
        ),
        family_allocation=str(terrain.get("family_allocation", "proportional")),
        terrain_levels_curriculum=terrain_levels_curriculum,
        capture_twist_snapshot=capture_twist_snapshot,
        render_mode=render_mode,
        configure_env_cfg=configure_metrics,
        **({"actor_reads_camera": False} if snapshot["contract"].get("actor_reads_camera") is False else {}),
        **({"action_rate_half_widths": route} if route is not None else {}),
        **({"waves_spawn_lift": waves_spawn_lift}),
    )


def build_mixed_run_env(
    config: Mapping[str, Any],
    num_envs: int,
    device: str,
    seed: int,
    *,
    terrain_levels_curriculum: bool = True,
    capture_twist_snapshot: bool = False,
    render_mode: str | None = None,
    viewer_size: tuple[int, int] | None = None,
    configure_env_cfg: Callable[[Any], None] | None = None,
    waves_spawn_lift: bool = False,
) -> Any:
    """Build a declared mixed geometry recipe, independent of teacher routing."""
    from scaldp.rewards.specs import config_action_rate_half_widths

    snapshot = freeze_config(config)
    terrain = snapshot["terrain"]
    families = tuple(terrain["families"])
    route = config_action_rate_half_widths(snapshot)
    action_recipe = ActionRecipe.from_config(
        snapshot, int(snapshot["contract"]["action_dim"])
    )

    def configure_metrics(env_cfg: Any) -> None:
        if configure_env_cfg is not None:
            configure_env_cfg(env_cfg)
        action_recipe.apply(env_cfg)
        if snapshot.get("contract", {}).get("teacher_kind") in {"scan_actor", "fwdscan_actor"}:
            from scaldp.envs.recipe import configure_scan_teacher_input

            configure_scan_teacher_input(
                env_cfg,
                "Unitree-Go2-Rough-G1Cmd-FwdScan"
                if snapshot["contract"]["teacher_kind"] == "fwdscan_actor"
                else "Unitree-Go2-Rough-G1Cmd",
            )

    return build_mixed_family_env(
        num_envs,
        device,
        int(seed),
        task_id=str(snapshot["task_id"]),
        families=families,
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        terrain_seed=int(terrain["seed"]),
        difficulty_range=tuple(float(value) for value in terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(
            terrain["restrict_to_teacher_subterrains"]
        ),
        family_allocation=str(terrain.get("family_allocation", "proportional")),
        terrain_levels_curriculum=terrain_levels_curriculum,
        capture_twist_snapshot=capture_twist_snapshot,
        render_mode=render_mode,
        viewer_size=viewer_size,
        configure_env_cfg=configure_metrics,
        **({"actor_reads_camera": False} if snapshot["contract"].get("actor_reads_camera") is False else {}),
        **({"action_rate_half_widths": route} if route is not None else {}),
        **({"waves_spawn_lift": waves_spawn_lift}),
    )


def build_mixed_family_env(*args: Any, **kwargs: Any) -> Any:
    """Compose the plain mixed world with oracle labels for a learning/diagnostic run."""
    from scaldp.envs.oracle import with_oracle

    return with_oracle(build_mixed_env(*args, **kwargs))


def build_flat_task_env(
    num_envs: int,
    device: str,
    seed: int,
    *,
    task_id: str,
    family: str,
    expected_contract: tuple[int, int, int],
    expected_step_dt: float,
    render_mode: str | None = None,
    trudi_config: dict[str, Any] | None = None,
) -> Any:
    """Build a flat adapter and add its constant single-family labels.

    The historical path made two adapter constructions over the same simulator:
    ``build_mjlab_env`` reset once and ``FlatTaskEnv`` reset a second time. Keep
    that second reset explicit until checkpoint A reviews a measured correction.
    """
    from scaldp.envs.mjlab import build_mjlab_env
    from scaldp.envs.oracle import with_constant_family

    adapter = build_mjlab_env(
        task_id,
        num_envs,
        device,
        seed,
        expected_contract=expected_contract,
        expected_step_dt=expected_step_dt,
        render_mode=render_mode,
        trudi_config=trudi_config,
    )
    adapter.reset()  # Preserve the former FlatTaskEnv adapter's second reset.
    return with_constant_family(adapter, family)


def build_run_env(
    config: dict,
    num_envs: int,
    device: str,
    training_difficulty_range: tuple[float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Select the run's environment composition while keeping geometry recipe-owned."""
    from scaldp.envs.mjlab import build_mjlab_env

    lift = kwargs.pop("waves_spawn_lift", None)
    if lift is None:
        lift = spawn_lift_requested(config)
    settings = parse_guided_settings(config)
    if (config.get("recipe_parameters") or {}).get("scope") == "h1a":
        if training_difficulty_range is not None:
            raise ValueError("H1a difficulty comes from the explicit terrain recipe")
        kwargs.pop("expected_contract", None)
        kwargs.pop("expected_step_dt", None)
        return build_mixed_run_env(
            config, num_envs, device, config["seed"], waves_spawn_lift=lift, **kwargs
        )
    if config.get(
        "task_id"
    ) == "Unitree-Go2-Rough-G1Cmd-Depth" and "families" in config.get("terrain", {}):
        if (
            settings is not None
            and settings.routing is not None
            and config.get("contract", {}).get("teacher_kind") not in {"scan_actor", "fwdscan_actor"}
        ):
            raise ValueError(
                "teacher-free mixed depth uses its explicit terrain recipe, not teacher routing"
            )
        if training_difficulty_range is not None:
            raise SystemExit(
                "an explicit mixed run takes its difficulty range from its terrain block"
            )
        kwargs.pop("expected_contract", None)
        kwargs.pop("expected_step_dt", None)
        return build_mixed_run_env(
            config, num_envs, device, config["seed"], waves_spawn_lift=lift, **kwargs
        )
    if settings is not None and settings.routing is not None:
        if training_difficulty_range is not None:
            raise SystemExit(
                "a routed Candidate-A run takes its difficulty range from its terrain block"
            )
        kwargs.pop("expected_contract", None)
        kwargs.pop("expected_step_dt", None)
        return build_routed_mixed_env(
            config, num_envs, device, config["seed"], waves_spawn_lift=lift, **kwargs
        )
    return build_mjlab_env(
        config["task_id"],
        num_envs,
        device,
        config["seed"],
        training_difficulty_range=training_difficulty_range,
        trudi_config=config,
        waves_spawn_lift=lift,
        **kwargs,
    )


__all__ = [
    "build_routed_mixed_env",
    "build_mixed_run_env",
    "build_mixed_family_env",
    "build_flat_task_env",
    "build_run_env",
]


# Preserve historical pickle lookup paths after the owner move.
build_routed_mixed_env.__module__ = "scaldp.runs.environments"
build_mixed_run_env.__module__ = "scaldp.runs.environments"
build_mixed_family_env.__module__ = "scaldp.runs.environments"
build_flat_task_env.__module__ = "scaldp.runs.environments"
build_run_env.__module__ = "scaldp.runs.environments"
