"""CPU environment configuration checks: terrain changes preserve actor inputs."""

from types import SimpleNamespace
import copy

import pytest

from scaldp.playback.shared import prepare_repo_paths
from scaldp.playback.world import resolve_world
from scaldp.checkpoints.source import plain_recipe


@pytest.mark.parametrize(
    "task",
    [
        "Unitree-G1-Stairs",
        "Unitree-Go2-Stairs-G1Cmd",
        "Unitree-Go2-Stairs-G1Cmd-Depth",
        "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
    ],
)
def test_terrain_transfer_preserves_registered_actor_and_action_recipe(task):
    prepare_repo_paths()
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    source = SimpleNamespace(task_id=task, config={}, records={})
    baseline = copy.deepcopy(load_env_cfg(task, play=False))
    world = resolve_world(source, all_terrains=True)
    for group in ("actor", "camera", "critic"):
        assert plain_recipe(world.config.observations.get(group)) == plain_recipe(
            baseline.observations.get(group)
        )
    assert plain_recipe(world.config.actions) == plain_recipe(baseline.actions)
    assert plain_recipe(world.config.scene.sensors) == plain_recipe(
        baseline.scene.sensors
    )
    assert set(c.family for c in world.columns) == {
        "stairs",
        "slopes",
        "rough",
        "waves",
    }
    assert world.config.curriculum.get("terrain_levels") is None


def test_ant_keeps_flat_registered_world_and_refuses_grid_intervention():
    prepare_repo_paths()
    source = SimpleNamespace(task_id="Ant-Flat", config={}, records={})
    world = resolve_world(source)
    assert world.columns == ()
    assert "twist" not in world.config.commands
    with pytest.raises(ValueError, match="unavailable"):
        resolve_world(source, all_terrains=True)


def test_ppo_replay_uses_recorded_seed_and_grid_extent():
    prepare_repo_paths()
    source = SimpleNamespace(
        task_id="Unitree-Go2-Stairs-G1Cmd",
        config={},
        records={
            "ppo_run_identity.json": {
                "baseline_config": {
                    "agent": {"seed": 7},
                    "env": {
                        "scene": {
                            "terrain": {
                                "terrain_generator": {
                                    "num_rows": 3,
                                    "num_cols": 12,
                                    "seed": 19,
                                    "difficulty_range": [0.2, 0.7],
                                }
                            }
                        }
                    },
                }
            }
        },
    )
    world = resolve_world(source)
    grid = world.config.scene.terrain.terrain_generator
    assert world.config.seed == 7
    assert (grid.num_rows, grid.num_cols, grid.seed) == (3, 12, 19)
    assert tuple(grid.difficulty_range) == (0.2, 0.7)
