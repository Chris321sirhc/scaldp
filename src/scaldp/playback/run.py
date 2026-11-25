"""Run-driven Viser playback and the same bounded headless execution path."""

from __future__ import annotations

import json
import random

from scaldp.tasks import get_task_spec
from scaldp.inference.interactive import load_interactive_actor
from scaldp.playback.session import ControlPolicy, SessionEnv, depth_display_image
from scaldp.playback.world import resolve_world, start_world
from scaldp.playback.visuals import configure_scan_vis, install_waves_spawn_lift
from scaldp.eval.protocols.spawn import SPAWN_RULE
from scaldp.playback.tiles import (
    TileChooser,
    choose_tile,
    place_env_on_tile,
    family_columns,
)
from scaldp.playback.shared import TeleopCfg, _patch_velocity_gui, hold_command


class HeadlessTiles:
    def __init__(self, terrain, columns, num_rows, family, row, seed):
        self.terrain, self.columns, self.num_rows = terrain, columns, num_rows
        self.family, self.row = family, row
        self.rng = random.Random(seed)
        self.last_tile = None

    def select(self, family, row):
        self.family, self.row = family, row

    def before_reset(self):
        self.last_tile = choose_tile(
            self.columns, self.num_rows, self.family, self.row, self.rng
        )
        place_env_on_tile(self.terrain, *self.last_tile)

    def after_reset(self):
        return self.last_tile


def main(source, args):
    spec = get_task_spec(source.task_id)
    if not spec.has_terrain_grid and (
        args.terrain_family or args.terrain_row is not None or args.all_terrains
    ):
        raise ValueError("terrain controls unavailable for this registered task")
    if not spec.has_twist_command and (args.hold_command or args.lateral_max):
        raise ValueError(
            "velocity command controls unavailable for this registered task"
        )
    actor = load_interactive_actor(source, device=args.device, sampler=args.sampler)
    world = resolve_world(source, all_terrains=args.all_terrains)
    if spec.has_twist_command:
        if args.lateral_max:
            world.config.commands["twist"].ranges.lin_vel_y = (
                -args.lateral_max,
                args.lateral_max,
            )
        if args.hold_command:
            hold_command(world.config, args.hold_lin_x, args.hold_ang_z)
    configure_scan_vis(world.config, enabled=not args.no_scan_vis)
    camera_display = [None]

    def show_camera(camera):
        if camera_display[0] is not None:
            camera_display[0].image = depth_display_image(camera)

    policy = ControlPolicy(
        actor,
        spec.action_dim,
        device=args.device,
        camera_callback=show_camera if actor.camera_shape else None,
    )
    if world.columns:
        grid = world.config.scene.terrain.terrain_generator
        choose_tile(
            world.columns,
            grid.num_rows,
            args.terrain_family or "random",
            args.terrain_row if args.terrain_row is not None else "random",
            random.Random(args.seed),
        )
    env = start_world(world, args.device)
    server = None
    try:
        spawn_lift = install_waves_spawn_lift(
            env, world.columns, enabled=not args.no_waves_spawn_lift
        )
        if args.headless_steps:
            chooser = None
            if world.columns:
                grid = world.config.scene.terrain.terrain_generator
                chooser = HeadlessTiles(
                    env.unwrapped.scene.terrain,
                    world.columns,
                    grid.num_rows,
                    args.terrain_family or "random",
                    args.terrain_row if args.terrain_row is not None else "random",
                    args.seed,
                )
            session = SessionEnv(env, policy, chooser)
            session.reset()
            for _ in range(args.headless_steps):
                session.step(policy(session.get_observations()))
            first = chooser.last_tile if chooser else None
            if chooser:
                families = tuple(family_columns(world.columns))
                old = world.columns[first[1]].family
                other = next((f for f in families if f != old), old)
                chooser.select(other, (first[0] + 1) % chooser.num_rows)
                session.reset()
                for _ in range(args.headless_steps):
                    session.step(policy(session.get_observations()))
            policy.set_zero(True)
            session.step(policy(session.get_observations()))
            policy.set_zero(False)
            session.step(policy(session.get_observations()))
            print(
                json.dumps(
                    dict(
                        source=source.describe(),
                        first_tile=first,
                        second_tile=chooser.last_tile if chooser else None,
                        headless_steps=args.headless_steps,
                        zero_action_checked=True,
                        camera_panel=bool(actor.camera_shape),
                        interventions=world.interventions,
                    )
                ),
                flush=True,
            )
            return
        import viser
        from mjlab.viewer import ViserPlayViewer

        if spec.has_twist_command:
            _patch_velocity_gui(
                TeleopCfg(args.lin_x, args.ang_z, args.lateral_max, not args.no_teleop)
            )
        server = viser.ViserServer(port=args.port)
        server.gui.add_markdown(
            "**Playback source**\n```json\n"
            + json.dumps(source.describe(), indent=2)
            + "\n```\nspawn rule: "
            + (SPAWN_RULE["id"] if spawn_lift else "native reset (no waves lift)")
        )
        server.gui.add_markdown(
            "**World interventions**\n"
            + ("; ".join(world.interventions) or "source terrain recipe")
            + f"\nSampler: `{args.sampler}`; lateral override: `{args.lateral_max}`; held command: `{args.hold_command}`"
        )
        if not spec.has_twist_command:
            server.gui.add_markdown(
                "Velocity controls unavailable: this task has no command input."
            )
        if not world.columns:
            server.gui.add_markdown(
                "Terrain family/row controls unavailable: registered flat task."
            )
        chooser = None
        if world.columns:
            grid = world.config.scene.terrain.terrain_generator
            chooser = TileChooser(
                server.gui,
                env.unwrapped.scene.terrain,
                world.columns,
                grid.num_rows,
                random.Random(args.seed),
                family=args.terrain_family or "random",
                row=args.terrain_row if args.terrain_row is not None else "random",
            )
            lo, hi = grid.difficulty_range
            server.gui.add_markdown(
                f"Rows: `0..{grid.num_rows - 1}`; difficulty range `{lo}..{hi}`. "
                "Row r selects difficulty [lo + (hi-lo) × r/rows, lo + (hi-lo) × (r+1)/rows). "
                "Select family/row, then apply reset. Use --all-terrains for a compatible family transfer grid."
            )
        session = SessionEnv(env, policy, chooser)
        viewer = ViserPlayViewer(session, policy, viser_server=server)
        if chooser:
            apply = server.gui.add_button("Apply terrain selection and reset")

            @apply.on_click
            def apply_terrain(_):
                viewer.request_reset()

        zero = server.gui.add_checkbox(
            "Zero action (bypass policy)", initial_value=False
        )

        @zero.on_update
        def change_mode(event):
            policy.set_zero(event.target.value)

        if actor.camera_shape:
            import numpy as np

            image = server.gui.add_image(
                np.zeros((*actor.camera_shape[1:], 3), dtype=np.uint8),
                label="Consumed depth (noisy/delayed)",
            )
            camera_display[0] = image
        session.reset()
        viewer.run()
    finally:
        env.close()
        if server is not None:
            server.stop()
