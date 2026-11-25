"""Interactive viser demonstrator for the teacher-side MoE env.

The distinction from ``scripts/view_ppo_oracle_router.py`` is where the
specialists live.  There, the four frozen PPO actors sit *outside* the
environment and ``OraclePpoDispatcher`` hands the winner's 29-D joint action
straight to a plain velocity env.  Here the specialists ARE the action space:
``unitree_g1_moe_env_cfg`` installs :class:`SpecialistSelectAction`, the policy
emits one score per specialist, and the env turns those scores into joint
targets — by argmax (hard) or by a softmax mixture of the specialists' output
actions (soft).  This module is the first caller that factory has ever had.

What drives the scores is the oracle: the robot's live world position resolves
to a terrain-grid tile, the tile's column names a family, and that family gets
the score.  There is no learned router and none is to be trained (D10/T21,
reaffirmed 2026-08-22) — the oracle IS the router here, exactly as in the
dispatcher demonstrator.

Two knobs exist because the env's own code path exposes them and nothing else
in the tree ever has:

* **hard vs soft** — ``SpecialistSelectActionCfg.blend``, flipped live.  Hard is
  ``one_hot(argmax(scores))``; soft is ``softmax(scores / T)`` applied to the
  specialists' *output actions*, a mixture in action space.
* **blend temperature** — ``blend_temperature``, live while soft.

The score vector is ``margin * one_hot(oracle family)``.  That is the honest
minimal encoding of a hard label: under argmax it is exactly the oracle's
choice, and under softmax it sweeps the routed specialist's weight from 1
(``T -> 0``) to ``1/4`` (``T -> inf``) through ``exp(m/T) / (exp(m/T) + 3)``.
No graded or distance-weighted score is invented — the oracle knows a label,
not a confidence.

Steering is the repository's keyboard contract, *imported* from
``scripts/viewers/shared.py`` rather than copied: ``I``/``K`` forward/back,
``J``/``L`` turn, ``X`` stop, ``M`` toggle manual, and ``--no-teleop`` for
sliders only.  Those keys stay clear of viser's own ``W``/``A``/``S``/``D``,
``Q``/``E`` and arrows, and the MoE controls above are widgets with no hotkeys,
so no keypress ever drives two things at once.

Nothing here is a thesis result.  It is a demonstrator, it runs on the terrain
``docs/reports/2026-08-22-w0d-parity-audit/README.md`` found to be broken (Slopes trains at 45
degrees, RandomRough has no difficulty gradient), and no number it prints may
be quoted.

Moved from ``scripts/view_moe_viser.py`` (Batch F2, plan
`.agent/plans/readability/06-code.md`); the flags moved onto
``scripts/view.py``'s one parser and the module kept its torch-free import
surface so ``tests/trudi/test_moe_viewer.py`` still runs on a bare host.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from scripts.ppo_router_demo import (
    FAMILIES,
    OutOfGridError,
    Tile,
    TerrainColumn,
    build_column_map,
    git_commit,
    load_manifest,
    terrain_fingerprint,
    tile_from_world_position,
)
from scaldp.supervision.manifests import (
    DEFAULT_TEACHER_MANIFEST,
    load_teacher_records,
    ordered_families,
    verify_record,
)

from .shared import REPO_ROOT, TeleopCfg, _patch_velocity_gui, teleop_banner

GRID_ROWS = 5
GRID_COLS = 10
ORACLE = "oracle"
# The specialists' locked observation contract; the MoE action term asserts the
# same width at its first inference, but a build-time check names the cause.
SPECIALIST_OBS_DIM = 285


@dataclass(frozen=True)
class Route:
    """One env's resolved route for one control step."""

    family: str
    index: int
    source: str  # "oracle" | "manual" | "held"
    tile: Tile | None
    sub_terrain: str | None
    switched: bool


class OracleScoreRouter:
    """Turns live world positions into the MoE env's score vector.

    Deliberately torch-free and per-env in plain Python, matching
    :class:`~scripts.ppo_router_demo.OraclePpoDispatcher`: the env count here is
    a handful, and keeping it importable on a host without torch is what makes
    ``tests/trudi/test_moe_viewer.py`` runnable outside the sim container.

    Out-of-grid handling differs from the dispatcher on purpose.  The dispatcher
    fails closed because it backs a *recording*, where a guessed label would
    corrupt a reported switch count.  This is a joystick demo — a human will
    drive the robot off the grid — so the default is to hold the last resolved
    route and say so in the status readout.  ``strict_grid=True`` restores the
    fail-closed behaviour.
    """

    def __init__(
        self,
        names: Sequence[str],
        column_map: Sequence[TerrainColumn],
        *,
        num_rows: int,
        num_cols: int,
        size_x: float,
        size_y: float,
        margin: float = 1.0,
        strict_grid: bool = False,
    ) -> None:
        self.names = tuple(names)
        if len(self.names) != len(set(self.names)):
            raise ValueError(f"specialist names must be unique: {self.names}")
        if len(column_map) != num_cols:
            raise ValueError("column map length must equal num_cols")
        unroutable = {c.family for c in column_map} - set(self.names)
        if unroutable:
            raise ValueError(
                f"grid exposes families with no specialist: {sorted(unroutable)}"
            )
        self.column_map = tuple(column_map)
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.size_x = size_x
        self.size_y = size_y
        self.margin = float(margin)
        self.strict_grid = bool(strict_grid)
        self.override: str | None = None
        self.routes: list[Route] = []
        self.switch_count = 0
        self.step_count = 0
        self.held_steps = 0

    def set_override(self, name: str | None) -> None:
        """Force one specialist for every env, or return to the oracle."""
        if name is not None and name != ORACLE and name not in self.names:
            raise ValueError(f"unknown specialist {name!r}; expected one of {self.names}")
        self.override = None if name in (None, ORACLE) else name

    def _resolve(self, index: int, x: float, y: float) -> Route:
        previous = self.routes[index] if index < len(self.routes) else None
        if self.override is not None:
            family, source, tile = self.override, "manual", None
            sub_terrain = None
        else:
            try:
                tile = tile_from_world_position(
                    x,
                    y,
                    num_rows=self.num_rows,
                    num_cols=self.num_cols,
                    size_x=self.size_x,
                    size_y=self.size_y,
                )
            except OutOfGridError:
                if self.strict_grid or previous is None:
                    raise
                self.held_steps += 1
                return Route(
                    family=previous.family,
                    index=previous.index,
                    source="held",
                    tile=previous.tile,
                    sub_terrain=previous.sub_terrain,
                    switched=False,
                )
            column = self.column_map[tile.col]
            family, source, sub_terrain = column.family, "oracle", column.sub_terrain
        return Route(
            family=family,
            index=self.names.index(family),
            source=source,
            tile=tile,
            sub_terrain=sub_terrain,
            switched=previous is not None and previous.family != family,
        )

    def step(self, positions: Sequence[Sequence[float]]) -> list[list[float]]:
        """Resolve every env's route and return its score row.

        The row is ``margin`` on the routed specialist and 0 elsewhere — see the
        module docstring for why it is not graded.
        """
        routes = [
            self._resolve(index, float(item[0]), float(item[1]))
            for index, item in enumerate(positions)
        ]
        self.switch_count += sum(1 for route in routes if route.switched)
        self.routes = routes
        self.step_count += 1
        return [
            [self.margin if column == route.index else 0.0 for column in range(len(self.names))]
            for route in routes
        ]


def routed_weight(margin: float, temperature: float, num_specialists: int) -> float:
    """Softmax weight the routed specialist receives under a one-hot score row.

    The env computes the real weights; this mirrors the arithmetic so the GUI can
    label the temperature slider honestly before a step has run, and so a test can
    pin the hard/soft relationship without a simulator.
    """
    if temperature <= 0.0:
        raise ValueError("blend temperature must be positive")
    scaled = math.exp(margin / temperature)
    return scaled / (scaled + (num_specialists - 1))


def resolve_specialist_paths(
    manifest_path: str | Path, repo_root: str | Path
) -> dict[str, str]:
    """Family -> sha256-verified checkpoint, in the locked label order.

    The order matters twice over: it fixes the MoE action term's column meaning
    (``policy_paths`` key order becomes ``SpecialistSelectAction.names``) and it
    is the same order every routed tensor in ``trudi/`` already uses.
    """
    records = load_teacher_records(manifest_path)
    return {
        family: str(verify_record(records[family], repo_root))
        for family in ordered_families(records)
    }


def teleop_cfg(args: Any) -> TeleopCfg:
    """The keyboard contract this viewer hands to the shared joystick patch.

    ``lateral_max`` stays 0: this env pins ``lin_vel_y`` to 0 like every terrain
    task, and the "Max lin_vel_y" slider already unlocks strafing at runtime for
    anyone who wants to leave the training distribution on purpose.
    """
    return TeleopCfg(
        lin_x=float(args.lin_x),
        ang_z=float(args.ang_z),
        lateral_max=0.0,
        hotkeys=not args.no_teleop,
    )


def _patch_large_renderer() -> None:
    import mujoco

    base_renderer = mujoco.Renderer

    class BigRenderer(base_renderer):
        def __init__(self, model, height=240, width=320, max_geom=300_000, **kwargs):
            super().__init__(model, height, width, max_geom, **kwargs)

    mujoco.Renderer = BigRenderer


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_fixed_command(cfg: Any, *, seconds: float = 3600.0) -> None:
    """Pin the velocity command so the joystick is the only thing steering.

    Identical to ``view_ppo_oracle_router.py``'s: the play config resamples a
    fresh random command every few seconds, which makes a demonstrator lurch
    between unrelated goals.
    """
    command = cfg.commands["twist"]
    command.ranges.lin_vel_x = (-1.0, 2.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (-1.0, 1.0)
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.init_velocity_prob = 0.0
    command.resampling_time_range = (seconds, seconds)


def build_moe_runtime(args: Any, *, render_mode: str | None = None) -> dict[str, Any]:
    """Construct the MoE env, its oracle score router, and the frozen specialists."""
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_moe_env_cfg

    configure_torch_backends()
    _seed_everything(args.seed)

    manifest_path = REPO_ROOT / DEFAULT_TEACHER_MANIFEST
    manifest = load_manifest(manifest_path)
    policy_paths = resolve_specialist_paths(manifest_path, REPO_ROOT)

    # The one call this factory has ever had. It is deliberately unregistered as a
    # task id -- registering one would be a submodule write -- which is why it takes
    # `policy_paths` as an argument.
    cfg = unitree_g1_moe_env_cfg(
        policy_paths, play=True, blend=bool(args.blend)
    )
    cfg.scene.num_envs = int(args.num_envs)
    cfg.episode_length_s = 1.0e9
    actor_cfg = cfg.observations["actor"]
    if actor_cfg.enable_corruption:
        raise AssertionError("MoE play configuration unexpectedly enables actor corruption")
    if cfg.observations["specialists"].enable_corruption:
        raise AssertionError("the specialists' observation group must never be corrupted")
    if "push_robot" in cfg.events:
        raise AssertionError("MoE play configuration unexpectedly retains push_robot")
    _configure_fixed_command(cfg)

    terrain_cfg = getattr(getattr(cfg.scene, "terrain", None), "terrain_generator", None)
    if terrain_cfg is None:
        raise AssertionError("the MoE env has no procedural terrain generator")
    # play=True clears the curriculum and shrinks the grid to 5x5; the oracle needs
    # the deterministic one-family-per-column layout back.
    terrain_cfg.curriculum = True
    terrain_cfg.num_rows = GRID_ROWS
    terrain_cfg.num_cols = GRID_COLS
    terrain_cfg.seed = args.seed
    column_map = build_column_map(terrain_cfg.sub_terrains, terrain_cfg.num_cols)
    routed_families = {column.family for column in column_map}
    if routed_families != set(FAMILIES):
        raise AssertionError(
            f"deterministic grid does not expose all routed families: {routed_families}"
        )
    terrain_hash, terrain_payload = terrain_fingerprint(
        size=terrain_cfg.size,
        border_width=terrain_cfg.border_width,
        num_rows=terrain_cfg.num_rows,
        num_cols=terrain_cfg.num_cols,
        curriculum=terrain_cfg.curriculum,
        seed=terrain_cfg.seed,
        sub_terrains=terrain_cfg.sub_terrains,
    )

    base_env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=render_mode)
    # No clipping: `clip_actions` is an rsl_rl knob sized for joint actions, and the
    # MoE action is a score vector with no registered rl cfg of its own.
    env = RslRlVecEnvWrapper(base_env, clip_actions=None)

    term = base_env.action_manager.get_term("specialists")
    if tuple(term.names) != tuple(policy_paths):
        raise AssertionError(
            f"specialist column order drifted: {tuple(term.names)} != {tuple(policy_paths)}"
        )
    if term.action_dim != len(policy_paths):
        raise AssertionError(f"MoE action dim is {term.action_dim}, expected {len(policy_paths)}")
    specialist_width = int(base_env.observation_manager.compute_group("specialists").shape[-1])
    if specialist_width != SPECIALIST_OBS_DIM:
        raise AssertionError(
            f"the 'specialists' observation group is {specialist_width}-dim, expected "
            f"{SPECIALIST_OBS_DIM}; its 'actions' term must be last_specialist_action"
        )
    actor_width = int(base_env.observation_manager.compute_group("actor").shape[-1])

    router = OracleScoreRouter(
        tuple(policy_paths),
        column_map,
        num_rows=terrain_cfg.num_rows,
        num_cols=terrain_cfg.num_cols,
        size_x=float(terrain_cfg.size[0]),
        size_y=float(terrain_cfg.size[1]),
        margin=args.oracle_margin,
        strict_grid=bool(args.strict_grid),
    )
    router.set_override(args.force_specialist)

    env.seed(args.seed)
    env.reset()
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "policy_paths": policy_paths,
        "cfg": cfg,
        "terrain_cfg": terrain_cfg,
        "terrain_hash": terrain_hash,
        "terrain_payload": terrain_payload,
        "column_map": column_map,
        "base_env": base_env,
        "env": env,
        "term": term,
        "router": router,
        "actor_obs_dim": actor_width,
        "specialist_obs_dim": specialist_width,
        "device": args.device,
        "torch": torch,
    }


def _root_xy(base_env: Any) -> list[list[float]]:
    positions = base_env.scene["robot"].data.root_link_pos_w[:, :2]
    return positions.detach().cpu().tolist()


def _weights(runtime: dict[str, Any], env_index: int = 0) -> list[float]:
    """The weights the env actually used, not a re-derivation of them.

    ``_weights`` is private and there is no public accessor; reading it is
    preferable to recomputing the softmax here, because a status readout that
    disagreed with the simulator would be worse than an ugly attribute access.
    Adding a property would be a submodule write.
    """
    return runtime["term"]._weights[env_index].detach().cpu().tolist()


def _command(base_env: Any, env_index: int = 0) -> tuple[float, float, float]:
    values = base_env.command_manager.get_term("twist").vel_command_b[env_index]
    return tuple(float(value.item()) for value in values[:3])


def _actual_vx(base_env: Any, env_index: int = 0) -> float:
    return float(base_env.scene["robot"].data.root_link_lin_vel_b[env_index, 0].item())


def _mode_text(runtime: dict[str, Any]) -> str:
    cfg = runtime["term"].cfg
    if not cfg.blend:
        return "**HARD** (argmax — one specialist drives)"
    router: OracleScoreRouter = runtime["router"]
    share = routed_weight(router.margin, cfg.blend_temperature, len(router.names))
    return (
        f"**SOFT** (softmax mixture, T={cfg.blend_temperature:.2f}) — "
        f"routed share {share:.2f}"
    )


def _status_text(runtime: dict[str, Any], env_index: int = 0) -> str:
    router: OracleScoreRouter = runtime["router"]
    terrain_cfg = runtime["terrain_cfg"]
    if not router.routes:
        return "**route:** pending first step"
    route = router.routes[min(env_index, len(router.routes) - 1)]
    weights = _weights(runtime, env_index)
    bars = "  \n".join(
        f"`{name:<7}` {'█' * int(round(weight * 20)):<20} {weight:.3f}"
        for name, weight in zip(router.names, weights)
    )
    if route.source == "manual":
        origin = "MANUAL override — the oracle is bypassed"
    elif route.source == "held":
        origin = "HELD — robot is outside the grid, last route retained"
    else:
        origin = "ORACLE simulator tile, not learned prediction"
    tile = (
        f"row {route.tile.row} / col {route.tile.col} / `{route.sub_terrain}`"
        if route.tile is not None
        else "n/a"
    )
    counts = ", ".join(
        f"{name} {sum(1 for item in router.routes if item.family == name)}"
        for name in router.names
    )
    return (
        f"**route:** {route.family}  \n"
        f"**source:** {origin}  \n"
        f"**tile:** {tile}  \n"
        f"**mode:** {_mode_text(runtime)}  \n"
        f"**weights (env {env_index}, as applied by the env):**  \n{bars}  \n"
        f"**cmd vx:** {_command(runtime['base_env'], env_index)[0]:+.2f}    "
        f"**actual vx:** {_actual_vx(runtime['base_env'], env_index):+.2f}  \n"
        f"**switches:** {router.switch_count}    **held steps:** {router.held_steps}  \n"
        f"**env routes:** {counts}  \n"
        f"grid: {terrain_cfg.num_rows} rows x {terrain_cfg.num_cols} cols; "
        "flat/random_rough -> rough  \n"
        "_demonstrator only — no number here is a thesis result_"
    )


def _scores_tensor(runtime: dict[str, Any]) -> Any:
    torch = runtime["torch"]
    rows = runtime["router"].step(_root_xy(runtime["base_env"]))
    return torch.tensor(rows, dtype=torch.float32, device=runtime["env"].device)


def _run_smoke(runtime: dict[str, Any], steps: int) -> None:
    """Step hard, then soft, and report what the env did with the scores."""
    torch = runtime["torch"]
    env = runtime["env"]
    term = runtime["term"]
    router: OracleScoreRouter = runtime["router"]
    phases = []
    for blend in (False, True):
        term.cfg.blend = blend
        start_switches = router.switch_count
        routes: list[str] = []
        weights: list[list[float]] = []
        for _ in range(steps):
            actions = _scores_tensor(runtime)
            if actions.shape != (env.num_envs, len(router.names)):
                raise AssertionError(f"score vector is {tuple(actions.shape)}")
            env.step(actions)
            if not torch.isfinite(term.low_level_action).all():
                raise FloatingPointError("non-finite joint action out of the MoE term")
            routes.append(router.routes[0].family)
            weights.append([round(value, 4) for value in _weights(runtime)])
        phases.append(
            {
                "blend": blend,
                "blend_temperature": term.cfg.blend_temperature if blend else None,
                "steps": steps,
                "switches": router.switch_count - start_switches,
                "route_sequence": routes,
                "first_weights": weights[0] if weights else None,
                "last_weights": weights[-1] if weights else None,
                "weights_are_one_hot": all(
                    sorted(row)[-1] == 1.0 for row in weights
                ),
            }
        )
    print(
        json.dumps(
            {
                "specialist_order": list(router.names),
                "policy_paths": runtime["policy_paths"],
                "actor_observation_dim": runtime["actor_obs_dim"],
                "specialist_observation_dim": runtime["specialist_obs_dim"],
                "oracle_margin": router.margin,
                "held_steps": router.held_steps,
                "phases": phases,
                "terrain_config_fingerprint": runtime["terrain_hash"],
                "column_map": [column.__dict__ for column in runtime["column_map"]],
                "parent_commit": git_commit(REPO_ROOT),
                "unitree_rl_mjlab_commit": git_commit(REPO_ROOT / "unitree_rl_mjlab"),
                "note": "demonstrator only; not a thesis result",
            },
            indent=2,
        )
    )


def _build_moe_gui(server: Any, runtime: dict[str, Any]) -> Any:
    """Route override, hard/soft toggle, temperature, and the status readout."""
    router: OracleScoreRouter = runtime["router"]
    term = runtime["term"]
    with server.gui.add_folder("Mixture of specialists"):
        route = server.gui.add_dropdown(
            "Route",
            options=(ORACLE, *router.names),
            initial_value=router.override or ORACLE,
        )
        blend = server.gui.add_checkbox(
            "Soft blend (mixture)", initial_value=bool(term.cfg.blend)
        )
        temperature = server.gui.add_slider(
            "blend_temperature",
            min=0.05,
            max=5.0,
            step=0.05,
            initial_value=float(term.cfg.blend_temperature),
            disabled=not term.cfg.blend,
        )
        margin = server.gui.add_slider(
            "Oracle score margin",
            min=0.5,
            max=10.0,
            step=0.5,
            initial_value=float(router.margin),
            disabled=not term.cfg.blend,
        )
        status = server.gui.add_markdown(_status_text(runtime))

    @route.on_update
    def _(_event) -> None:
        router.set_override(route.value)

    @blend.on_update
    def _(_event) -> None:
        # Read every step by SpecialistSelectAction.process_actions, so flipping
        # this takes effect on the next control step with no rebuild.
        term.cfg.blend = bool(blend.value)
        temperature.disabled = not blend.value
        margin.disabled = not blend.value

    @temperature.on_update
    def _(_event) -> None:
        term.cfg.blend_temperature = float(temperature.value)

    @margin.on_update
    def _(_event) -> None:
        router.margin = float(margin.value)

    return status


def _run_viser(runtime: dict[str, Any], port: int, teleop: TeleopCfg) -> None:
    import viser
    from mjlab.viewer import ViserPlayViewer

    _patch_velocity_gui(teleop)
    server = viser.ViserServer(port=port)
    status = _build_moe_gui(server, runtime)

    class Policy:
        def __call__(self, _observation: Any) -> Any:
            # The oracle reads the simulator, not the observation: the route comes
            # from the robot's live world position, which is what keeps it correct
            # after the robot walks away from its spawn column.
            scores = _scores_tensor(runtime)
            status.content = _status_text(runtime)
            return scores

    print(f"[moe] Viser: http://localhost:{port}", flush=True)
    for line in teleop_banner("moe", teleop):
        print(line, flush=True)
    print(
        "[moe] specialists are the action space (unitree_g1_moe_env_cfg); "
        "route source is simulator ground truth, not a learned router",
        flush=True,
    )
    print("[moe] demonstrator only — no number from this is a thesis result", flush=True)
    ViserPlayViewer(runtime["env"], Policy(), viser_server=server).run()


def main(args: Any) -> None:
    if args.num_envs is None:
        args.num_envs = 1
    if args.blend_temperature <= 0.0:
        raise SystemExit("--blend-temperature must be positive")
    _patch_large_renderer()
    runtime = build_moe_runtime(args, render_mode=None)
    runtime["term"].cfg.blend_temperature = float(args.blend_temperature)
    try:
        if args.smoke_steps > 0:
            _run_smoke(runtime, args.smoke_steps)
        else:
            _run_viser(runtime, args.port, teleop_cfg(args))
    finally:
        runtime["base_env"].close()
