"""Registry recipe composition for playback terrain interventions."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from scaldp.tasks import get_task_spec, CANONICAL_FAMILIES
from scaldp.envs.recipe import resolve_mjlab_recipe
from scaldp.envs.mixed_recipe import mixed_task_for, configure_mixed_family_terrain


@dataclass
class World:
    config: object
    columns: tuple
    source: object
    interventions: tuple[str, ...]


def resolve_world(source, *, all_terrains=False):
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from scaldp.actions.specs import ActionRecipe

    spec = get_task_spec(source.task_id)
    config = source.config
    terrain = config.get("terrain", {})
    baseline = source.records.get("ppo_run_identity.json", {}).get(
        "baseline_config", {}
    )
    recorded_grid = (
        baseline.get("env", {})
        .get("scene", {})
        .get("terrain", {})
        .get("terrain_generator")
        or {}
    )
    seed = int(config.get("seed", baseline.get("agent", {}).get("seed", 0)))
    columns = ()
    interventions = []

    def configure(cfg):
        nonlocal columns
        # Compare recorded producer input and action recipes, never guess a replacement.
        from scaldp.checkpoints.source import plain_recipe

        baseline = source.records.get("ppo_run_identity.json", {}).get(
            "baseline_config", {}
        )
        recorded = baseline.get("env", {})
        for name in ("actor", "camera", "critic"):
            actual = cfg.observations.get(name)
            expected = recorded.get("observations", {}).get(name)
            if expected is not None and plain_recipe(actual) != plain_recipe(expected):
                raise ValueError(
                    f"producer {name} observation recipe differs from registered source"
                )
        if recorded.get("actions") is not None and plain_recipe(
            cfg.actions
        ) != plain_recipe(recorded["actions"]):
            raise ValueError("producer action recipe differs from registered source")
        if config:
            ActionRecipe.from_config(config, spec.action_dim).apply(cfg)
        if not spec.has_terrain_grid:
            if all_terrains:
                raise ValueError(
                    "terrain controls unavailable: registered task has no terrain grid"
                )
            return
        grid = cfg.scene.terrain.terrain_generator
        if all_terrains:
            mixed = load_env_cfg(mixed_task_for(spec.robot), play=False)
            grid = copy.deepcopy(mixed.scene.terrain.terrain_generator)
            cfg.scene.terrain.terrain_generator = grid
            interventions.append("terrain transfer: all compatible registered families")
        families = (
            CANONICAL_FAMILIES
            if all_terrains
            else (
                terrain.get("families")
                or (config.get("guided_distillation") or {})
                .get("teacher", {})
                .get("families")
            )
        )
        if families is None:
            from scaldp.envs.terrain import family_for_subterrain

            families = tuple(
                dict.fromkeys(family_for_subterrain(n) for n in grid.sub_terrains)
            )
        columns = configure_mixed_family_terrain(
            grid,
            families=families,
            num_rows=int(
                terrain.get("num_rows", recorded_grid.get("num_rows", grid.num_rows))
            ),
            num_cols=int(
                terrain.get("num_cols", recorded_grid.get("num_cols", grid.num_cols))
            ),
            seed=int(
                terrain.get(
                    "seed",
                    recorded_grid.get("seed")
                    if recorded_grid.get("seed") is not None
                    else seed,
                )
            ),
            difficulty_range=tuple(
                terrain.get(
                    "difficulty_range",
                    recorded_grid.get("difficulty_range", grid.difficulty_range),
                )
            ),
            restrict_to_teacher_subterrains=bool(
                terrain.get("restrict_to_teacher_subterrains", False)
            ),
            family_allocation=terrain.get("family_allocation", "proportional"),
        )
        if isinstance(cfg.curriculum, dict):
            cfg.curriculum.pop("terrain_levels", None)
        # Playback receives a training config when it replays a slopes run;
        # the paired stateful metric leaves with the curriculum term.
        if isinstance(cfg.metrics, dict):
            cfg.metrics.pop("command_progress_rate", None)

    recipe = resolve_mjlab_recipe(
        source.task_id,
        1,
        "cpu",
        seed,
        trudi_config=config or None,
        configure_env_cfg=configure,
    )
    return World(recipe.config, columns, source, tuple(interventions))


def start_world(world, device):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg

    env = ManagerBasedRlEnv(world.config, device=device, render_mode=None)
    agent = (
        world.source.records.get("ppo_run_identity.json", {})
        .get("baseline_config", {})
        .get("agent", {})
    )
    clip = agent.get("clip_actions", load_rl_cfg(world.source.task_id).clip_actions)
    return RslRlVecEnvWrapper(env, clip_actions=clip)
