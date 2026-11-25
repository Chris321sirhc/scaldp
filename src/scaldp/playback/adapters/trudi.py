"""The trudi family: view a Base TruDi diffusion checkpoint with Viser.

Moved from `scripts/view_trudi_viser.py` (Batch F1, plan
`.agent/plans/readability/06-code.md`); the GUI patch, teleop banner,
fixed-command helpers, seeded sampler generator, and play-env construction live
in `viewers/shared.py` now and are shared with the ppo family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from threading import Lock

from scaldp.playback.shared import (
    TeleopCfg,
    _patch_velocity_gui,
    deployment_generator,
    hold_command,
    make_play_env,
    play_env_cfg,
    teleop_banner,
    unwrap_actor_obs,
)

SUPPORTED_PROFILES = ("canonical_reverse_base", "forward_trajectory_kl_base")

# Training grid rows; row r spans difficulty [r/10, (r+1)/10). The play env
# otherwise samples every tile from the full [0, 1] range, which is far harder
# than anything a curriculum-trained policy actually stood on.
TERRAIN_ROWS = 10


class LiveSampler:
    """Bind the GUI selection to sampling without replacing the deployment RNG."""

    def __init__(self, gui, generator) -> None:
        self._generator = generator
        self._mode = "ode"
        self._lock = Lock()
        control = gui.add_dropdown(
            "Sampler", options=("ode", "sde"), initial_value="ode"
        )
        status = gui.add_markdown("Selected sampler: `ode`")

        @control.on_update
        def select(event) -> None:
            with self._lock:
                mode = event.target.value
                if mode not in {"ode", "sde"}:
                    return
                self._mode = mode
                status.content = f"Selected sampler: `{mode}`"

    def sample(self, actor, observation):
        # Release the lock before inference; a GUI update applies to the next call.
        with self._lock:
            mode = self._mode
        return actor.sample(observation, sampler=mode, generator=self._generator)


def checkpoint_sha256(checkpoint: str | Path, payload: dict) -> str:
    """Return the loaded checkpoint identity, hashing only when it is absent."""
    metadata = payload.get("metadata")
    candidates = (
        payload.get("checkpoint_sha256"),
        metadata.get("checkpoint_sha256") if isinstance(metadata, dict) else None,
    )
    for digest in candidates:
        if (
            isinstance(digest, str)
            and len(digest) == 64
            and all(character in "0123456789abcdefABCDEF" for character in digest)
        ):
            return digest.lower()

    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_identity(
    profile: str, checkpoint_format: int, digest: str
) -> tuple[str, str, str]:
    return (
        f"profile: `{profile}`",
        f"checkpoint format: `v{checkpoint_format}`",
        f"checkpoint SHA-256: `{digest}`",
    )


def _requested_profile(cli_profile: str | None) -> str | None:
    env_profile = os.environ.get("PROFILE")
    if cli_profile and env_profile and cli_profile != env_profile:
        raise SystemExit(
            f"profile mismatch: --profile {cli_profile!r} != PROFILE={env_profile!r}"
        )
    requested = cli_profile or env_profile
    if requested is not None and requested not in SUPPORTED_PROFILES:
        raise SystemExit(
            f"unsupported Base profile {requested!r}; choose from {SUPPORTED_PROFILES}"
        )
    return requested


def find_monitor_json(checkpoint: str | Path) -> Path | None:
    """Newest terminal monitor report next to the checkpoint, if one was pulled."""

    def transitions(path: Path) -> int:
        try:
            return int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            return -1

    candidates = list(Path(checkpoint).parent.glob("monitor_current_*.json"))
    return max(candidates, key=transitions) if candidates else None


def load_curriculum_occupancy(path: str | Path) -> list[float]:
    """Terminal per-row occupancy fractions from a monitor_current report.

    Prefers `source_occupancy` (live counts from the 4096 training envs) and falls
    back to the `sampled_row_fraction_*` keys. Row r spans difficulty
    [r/10, (r+1)/10).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    occupancy = data.get("source_occupancy")
    if isinstance(occupancy, list) and occupancy:
        # The writer emits a rows x columns grid, one count per terrain tile
        # (`trudi/runner.py`, `grid_rows: 10` and `grid_columns: 20`). Summing the outer
        # list directly raises TypeError on every real report, so collapse the columns
        # first. A flat list is still accepted: the stub reports the tests build are
        # per-row already.
        rows = [
            float(sum(row)) if isinstance(row, list) else float(row)
            for row in occupancy
        ]
        total = float(sum(rows))
        if total <= 0:
            raise SystemExit(f"{path}: source_occupancy sums to {total}")
        return [count / total for count in rows]
    fractions = [
        data.get("sampled_row_fraction_%d" % row, 0.0) for row in range(TERRAIN_ROWS)
    ]
    if not any(fractions):
        raise SystemExit(
            f"{path}: no source_occupancy and no sampled_row_fraction_* keys"
        )
    return [float(value) for value in fractions]


def resolve_terrain_level(
    cli_level: int | None, fractions: list[float] | None
) -> int | None:
    """Explicit --terrain-level wins; otherwise the curriculum's modal row."""
    if cli_level is not None:
        if not 0 <= cli_level < TERRAIN_ROWS:
            raise SystemExit(
                f"--terrain-level {cli_level} outside 0..{TERRAIN_ROWS - 1}"
            )
        return cli_level
    if fractions:
        return max(range(len(fractions)), key=lambda row: fractions[row])
    return None


def narrow_play_terrain(env_config, level: int) -> tuple[float, float]:
    """Span the whole play grid over training curriculum band `level`.

    Delegates to the robot-generic subset factory's own helper so the band math
    has one source (G1's `env_cfgs` re-exports the same function, pinned by
    test); play keeps its curriculum off, so every tile draws from the band and
    the robot stays inside it while walking across tiles.
    """
    from src.tasks.velocity.config.terrain_subset import _set_play_levels

    _set_play_levels(env_config, level, level)
    return env_config.scene.terrain.terrain_generator.difficulty_range


def curriculum_markdown(
    fractions: list[float] | None, level: int | None, band: tuple[float, float] | None
) -> str:
    """The viser panel describing the checkpoint's terminal curriculum."""
    lines = ["**Training curriculum (terminal)**"]
    if fractions:
        for row, fraction in enumerate(fractions):
            if fraction <= 0.0 and row != level:
                continue
            viewing = " **← viewing**" if row == level else ""
            lines.append(f"row {row}: {fraction * 100:.1f}%{viewing}")
    if level is not None and band is not None:
        lines.append(
            f"viewing band: row {level} = difficulty [{band[0]:.2f}, {band[1]:.2f})"
        )
    elif level is None:
        lines.append(
            "viewing band: full difficulty range (no monitor found, no --terrain-level)"
        )
    return "  \n".join(lines)


def pin_trained_lateral_command(env_config) -> tuple[float, float]:
    """Re-pin `lin_vel_y` to the range the specialists actually trained under.

    The four terrain tasks train at `lin_vel_y = (0, 0)` (`env_cfgs.py:104`), but the
    play factory widens it to +-0.5 for viser's sliders (`env_cfgs.py:198`) and the
    restore at `env_cfgs.py:276-282` only fires when `play_levels` is passed, which no
    registration does. So a bare play build resamples a strafe command every 3-8 s that
    the policy has never seen, and the "lateral locked" slider does nothing about it --
    the slider only wins while Enable is ticked.

    The evaluation path already patches this (`trudi/mjlab.py:302-304`); without the
    same patch here, viser judges the policy on a command no measurement uses. Returns
    the range it replaced so the caller can say what it changed.
    """
    twist = env_config.commands["twist"]
    previous = tuple(float(value) for value in twist.ranges.lin_vel_y)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    return previous


def routed_playback_requested(config, args) -> bool:
    from scaldp.config_guided import parse_guided_settings

    settings = parse_guided_settings(config)
    routed = settings is not None and settings.routing is not None
    if routed and (args.terrain_level is not None or args.monitor_current_json):
        raise SystemExit(
            "routed playback preserves the checkpoint grid; --terrain-level and "
            "--monitor-current-json row narrowing are not supported"
        )
    return routed


def reject_depth_viewer(config) -> None:
    from scaldp.tasks import get_task_spec

    if get_task_spec(config["task_id"]).camera_shape is not None:
        raise SystemExit("the flat RSL viewer does not support depth observations")


def configure_routed_playback(cfg, args) -> None:
    if args.lateral_max <= 0.0:
        pin_trained_lateral_command(cfg)
    else:
        cfg.commands["twist"].ranges.lin_vel_y = (-args.lateral_max, args.lateral_max)
    if args.hold_command:
        hold_command(cfg, args.hold_lin_x, args.hold_ang_z)


def main(args: argparse.Namespace) -> None:
    if not args.task:
        raise SystemExit(
            "--family trudi needs --task (the task the checkpoint trained on)"
        )
    if not args.ckpt:
        raise SystemExit(
            "--family trudi needs --ckpt (path to the diffusion checkpoint)"
        )
    requested_profile = _requested_profile(args.profile)

    teleop = TeleopCfg(
        lin_x=args.lin_x,
        ang_z=args.ang_z,
        lateral_max=args.lateral_max,
        hotkeys=not args.no_teleop,
    )

    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    import torch
    import viser
    from mjlab.viewer import ViserPlayViewer
    from scaldp.inference.loading import load_base_actor_payload
    from scaldp.checkpoints.io import (
        load_checkpoint,
    )

    payload = load_checkpoint(args.ckpt, map_location=args.device)
    config = payload["resolved_config"]
    reject_depth_viewer(config)
    checkpoint_format = int(payload.get("format_version", 1))
    profile = str(payload.get("profile") or f"legacy_reverse_v{checkpoint_format}")
    digest = checkpoint_sha256(args.ckpt, payload)
    identity = checkpoint_identity(profile, checkpoint_format, digest)
    evaluation_only = checkpoint_format in {1, 2}
    if requested_profile is not None and requested_profile != profile:
        if not (evaluation_only and requested_profile == "canonical_reverse_base"):
            raise SystemExit(
                f"checkpoint profile {profile!r} != requested profile {requested_profile!r}"
            )
    if config["task_id"] != args.task:
        raise SystemExit("checkpoint task does not match requested task")
    trainer = load_base_actor_payload(payload, args.device, num_envs=1)
    trainer.actor.eval()
    generator = deployment_generator(config, args.device)

    from scaldp.envs.builders import build_routed_mixed_env

    routed = routed_playback_requested(config, args)
    env_config = None if routed else play_env_cfg(args.task)
    # Default to the trained command contract. `--lateral-max` is the deliberate
    # opt-out: it unlocks the slider, so leaving the env range open is what the flag
    # asks for. Without the flag, a widened lateral is a play-factory artefact, not a
    # choice anyone made.
    if not routed and args.lateral_max <= 0.0:
        replaced = pin_trained_lateral_command(env_config)
        if replaced != (0.0, 0.0):
            print(
                f"[trudi] lateral command re-pinned to (0.0, 0.0) from {replaced} — "
                "the play factory widens it, the specialists never trained on it; "
                "pass --lateral-max to keep it open",
                flush=True,
            )
    monitor_path = (
        Path(args.monitor_current_json)
        if args.monitor_current_json
        else (None if routed else find_monitor_json(args.ckpt))
    )
    fractions = load_curriculum_occupancy(monitor_path) if monitor_path else None
    terrain_level = resolve_terrain_level(args.terrain_level, fractions)
    terrain_band: tuple[float, float] | None = None
    if terrain_level is not None:
        terrain_band = narrow_play_terrain(env_config, terrain_level)
        terrain_source = args.monitor_current_json or (
            str(monitor_path) if monitor_path else "--terrain-level"
        )
        print(
            f"[trudi] terrain: row {terrain_level} band "
            f"[{terrain_band[0]:.2f}, {terrain_band[1]:.2f}) source={terrain_source}",
            flush=True,
        )
    if not routed and args.hold_command:
        hold_command(env_config, args.hold_lin_x, args.hold_ang_z)
    if routed:
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_rl_cfg

        def configure_env_cfg(cfg):
            configure_routed_playback(cfg, args)

        adapter = build_routed_mixed_env(
            config,
            1,
            args.device,
            int(config["seed"]),
            terrain_levels_curriculum=False,
            configure_env_cfg=configure_env_cfg,
        )
        env = RslRlVecEnvWrapper(
            adapter.env, clip_actions=load_rl_cfg(args.task).clip_actions
        )
        grid = adapter.env.cfg.scene.terrain.terrain_generator
        grid_info = (
            f"**Routed checkpoint grid**  \n{grid.num_rows} rows × {grid.num_cols} columns  "
            f"\nseed: `{grid.seed}`  \ndifficulty: `{grid.difficulty_range}`  "
            f"\nallocation: `{config['terrain'].get('family_allocation', 'proportional')}`  "
            f"\nsubterrains: `{', '.join(grid.sub_terrains)}`"
        )
        print(f"[trudi] {grid_info}", flush=True)
    else:
        env = make_play_env(args.task, args.device, env_config)

    class Policy:
        def __call__(self, observation) -> object:
            with torch.inference_mode():
                normalized = trainer.actor_normalizer(
                    unwrap_actor_obs(observation).to(args.device)
                )
                return sampler.sample(trainer.actor, normalized)

    _patch_velocity_gui(teleop)
    server = viser.ViserServer(port=args.port)
    status = server.gui.add_markdown(
        f"**C-TruDi**  \n{identity[0]}  \n{identity[1]}  \n{identity[2]}  "
        f"({'evaluation-only' if evaluation_only else 'trainable'})  \n"
        f"training task: `{config['task_id']}`  \nrequested task: `{args.task}`"
    )
    del status
    sampler = LiveSampler(server.gui, generator)
    curriculum = server.gui.add_markdown(
        grid_info
        if routed
        else curriculum_markdown(fractions, terrain_level, terrain_band)
    )
    del curriculum
    if routed:
        # Without this, env 0 always respawns in column 0 (stairs); see viewers/tiles.py.
        from scaldp.playback.tiles import TileChooser, TileResetEnv

        robot = adapter.env.scene["robot"]
        chooser = TileChooser(
            server.gui, adapter.env.scene.terrain, adapter.column_map, grid.num_rows
        )
        env = TileResetEnv(env, chooser, lambda: robot.data.root_link_pos_w[0].tolist())
        env.reset()
    print(
        f"[trudi] Viser: http://localhost:{args.port} profile={profile} "
        f"format=v{checkpoint_format} sha256={digest} initial_sampler=ode training_task={config['task_id']} "
        f"requested_task={args.task}",
        flush=True,
    )
    for line in teleop_banner("trudi", teleop):
        print(line, flush=True)
    ViserPlayViewer(env, Policy(), viser_server=server).run()
    env.close()
