"""Viewer sensor overrides and waves-only dispatch to the shared spawn protocol."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from scaldp.playback.shared import prepare_repo_paths
from scaldp.playback.visuals import configure_scan_vis, install_waves_spawn_lift
from scaldp.playback.world import resolve_world


@pytest.mark.parametrize("suffix", ["FwdScan", "Depth"])
def test_scan_drawing_is_local_to_viewer(suffix):
    prepare_repo_paths()
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    task = f"Unitree-Go2-Stairs-G1Cmd-{suffix}"
    source = NS(task_id=task, config={}, records={})
    world = resolve_world(source)
    configure_scan_vis(world.config)
    scan = next(
        s for s in world.config.scene.sensors if s.name == "forward_terrain_scan"
    )
    assert scan.debug_vis
    assert not scan.viz.show_rays
    # Independent training and evaluation recipes retain their native setting.
    from scaldp.envs.recipe import resolve_mjlab_recipe

    for config in (
        load_env_cfg(task, play=False),
        resolve_mjlab_recipe(task, 1, "cpu", 0).config,
    ):
        assert not next(
            s for s in config.scene.sensors if s.name == "forward_terrain_scan"
        ).debug_vis
    configure_scan_vis(world.config, enabled=False)
    assert not scan.debug_vis


def test_waves_hook_filters_current_tile_on_every_reset():
    calls = []
    terrain = NS(terrain_types=torch.tensor([0, 1]))
    base = NS(num_envs=2, device="cpu", scene=NS(terrain=terrain))
    base._reset_idx = lambda ids: calls.append(("native", ids.tolist()))
    env = NS(unwrapped=base)
    columns = (NS(column=0, family="stairs"), NS(column=1, family="waves"))

    class OwnerLift:
        def __init__(self, env):
            self.env = env

        def install(self):
            native = self.env._reset_idx

            def lifted(ids):
                native(ids)
                calls.append(("lift", ids.tolist()))

            self.env._reset_idx = lifted

    with patch("scaldp.playback.visuals.EveryResetWavesSpawnLift", OwnerLift):
        assert install_waves_spawn_lift(env, columns) is not None
    base._reset_idx()
    assert calls == [("native", [1]), ("lift", [1]), ("native", [0])]
    calls.clear()
    # TileChooser family/row selection changes terrain_types before reset.
    terrain.terrain_types[0] = 1
    terrain.terrain_types[1] = 0
    base._reset_idx(torch.tensor([0]))
    base._reset_idx(torch.tensor([1]))
    assert calls == [("native", [0]), ("lift", [0]), ("native", [1])]
    calls.clear()
    base._reset_idx(torch.tensor([], dtype=torch.long))
    assert calls == []


@pytest.mark.parametrize(
    "enabled, families", [(False, ["waves"]), (True, ["stairs"]), (True, [])]
)
def test_spawn_hook_absent_when_disabled_or_no_waves(enabled, families):
    with patch("scaldp.playback.visuals.EveryResetWavesSpawnLift") as owner:
        assert (
            install_waves_spawn_lift(NS(), [NS(family=f) for f in families], enabled)
            is None
        )
    owner.assert_not_called()
