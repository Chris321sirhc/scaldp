"""Scope: training_start records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.

Seeded-resume startup relocation (Fix A of docs/stale/resume-seed-fix.md).

After ``runner.load`` on a seeded resume, the robots still stand where the
construction resets put them while the seed has already rewritten the terrain
assignment. This module relocates them before the first rollout:

1. validate fail-closed, before any mutation: the supported reset event
   *functions* (not just their names), an explicit reset mode, a zero
   ``min_step_count_between_reset`` on both reset terms, finite ``pose_range``
   bounds, an interval-event layout of exactly one plain-function
   ``push_robot`` with a per-environment timer, an explicit
   ``init_velocity_prob`` field, an explicit empty rollout-storage cursor, every
   episode clock exactly zero (collection has not started), normalizers with a
   capturable ``state_dict``, the completion methods, and the tensor shapes the
   postconditions read;
2. capture the learner RNG, seed a derived startup stream (``trudi/checkpoint``
   helpers);
3. snapshot the construction assignment and the pre-reset root state, then
   apply the curriculum seed (``trudi/curriculum_seed.apply_curriculum_seed``);
4. install an instance-local ``curriculum_manager.compute`` suppression, check
   that the installation took effect, and call mjlab's ``_reset_idx`` for
   **all** environments. Why the suppression is load-bearing: ``_reset_idx``
   computes the curriculum term *before* placement
   (``manager_based_rl_env.py:489–492``). Unsuppressed, the administrative reset
   evaluates the robots' stale root positions against the freshly seeded
   origins. That displacement is a tile offset, not zero, so the term can
   promote or demote erroneously;
5. completion phase in the public reset's order: ``write_data_to_sim``,
   ``forward``, the twist command's ``_update_command`` (after forward
   kinematics, so heading-derived commands and standing zeroing are real),
   ``sense``, and exactly one observation compute with a history update;
6. replace the runner's four observation caches with forwards under the
   restored normalizers, with no statistics update;
7. run live postconditions against the mutated environment and raise before
   collection is permitted if any fails: post-reset terrain rows and columns
   against the reference assignment, live ``env_origins`` against the
   terrain-grid lookup, root x/y placement and yaw inside the configured
   ``pose_range`` of the live origins, root state replaced by the reset event,
   every episode clock at its expected value, the push timer inside its window,
   a finite ``(num_envs, 3)`` twist command, observation dimensions
   against the run contract, and unchanged normalizer statistics;
8. restore the learner RNG and the audit attachment in ``finally``.

Fix B (Decision 6, resumed legs only): with ``initial_episode_clocks =
"randomized"`` on the run config (the trainer's ``--initial-episode-clocks
randomized``, refused without ``--resume``), the coordinator verifies that the
administrative reset left every episode clock exactly zero and *then* writes a
uniform integer draw over ``[0, max_episode_length)`` into the live
``episode_length_buf`` tensor (``copy_`` -- the adapter holds an alias), before
the completion phase computes observations, so the gait-phase observation and
the ``feet_gait`` reward see the new clock on the first resumed episode. The
draw uses a local generator seeded from the same derived startup seed as the
relocation, so the same checkpoint and training seed resume with the same
offsets; the learner RNG is restored in ``finally`` either way. A
first-episode guard wraps the live ``terrain_levels`` term so a shortened
first episode is not evaluated as a normal curriculum outcome (see
``_install_first_episode_guard``). The drawn clocks, the horizon and the
pending environments are recorded in the startup record; suppressed first
episodes are appended to ``initial_episode_guard.jsonl`` beside the
diagnostics file when diagnostics are enabled. Without the flag nothing is
drawn and the clocks must be exactly zero, as before.

Without ``TRUDI_CURRICULUM_SEED``, ``maybe_seeded_startup`` returns ``None``
before reading or mutating anything. That is a helper-level no-op; full
trajectory bit-equivalence of the unseeded path has not been tested.

The push-timer write is **hygiene**, not repair: mjlab never resamples
plain-function interval timers at reset (``event_manager.reset`` loops only
class terms), but the stale value is the undecremented construction draw, which
is already inside the configured ``[5, 6]`` s window, so no push can fire before
collection either way. The write makes the startup draw deterministic.

Suppression, command postprocessing, the history update and normalizer
statistics are **measured** (counting wrappers and state snapshots around the
live objects, restored afterwards), not declared: see ``record["measured"]``.

Installed APIs used here (mjlab 1.2.0, the pinned image): the private
``_reset_idx``, ``event_manager._mode_term_names`` /
``_mode_class_term_cfgs`` / ``_interval_term_time_left``, and the public
``EventManager.get_term_cfg`` and ``CommandManager.get_term("twist")``. Every
one is checked before use. A same-named API with different semantics is caught
only where a check or postcondition reads that semantics.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from scaldp.checkpoints.io import (
    capture_rng_state,
    restore_rng_state,
)
from scaldp.envs.curriculum_seed import (
    KNOB,
    apply_curriculum_seed,
    load_curriculum_seed,
    occupancy_assignments,
)

STARTUP_VERSION = "trudi-training-start/v2"
DIAGNOSTICS_KNOB = "TRUDI_STARTUP_DIAGNOSTICS"
PLACEMENT_ATOL = 1e-5
TWIST_COMMAND_WIDTH = 3  # G1 twist: (lin_vel_x, lin_vel_y, ang_vel_z)

CLOCK_MODE_OFF = "off"
CLOCK_MODE_RANDOMIZED = "randomized"
# The trainer copies --initial-episode-clocks into the resolved run config only
# when explicitly given, and the startup reads it from there; the plan forbids
# adding an off-valued key to every existing resolved config.
INITIAL_EPISODE_CLOCKS_CONFIG_FIELD = "initial_episode_clocks"
GUARD_EVIDENCE_FILENAME = "initial_episode_guard.jsonl"
GUARD_REASON = "first_episode_clock_offset_curriculum_suppressed"


class StartupCompatibilityError(RuntimeError):
    """The installed mjlab surface cannot support the bounded startup adapter."""


class StartupPostconditionError(RuntimeError):
    """The live environment does not satisfy the post-relocation contract."""


class InitialEpisodeClocksError(RuntimeError):
    """Randomized initial episode clocks were requested outside a resumed leg."""


def refuse_clocks_without_resume(clock_mode: str | None, resume: str | None) -> None:
    """Decision 6: staggered episode timers exist for resumed legs only.

    ``--initial-episode-clocks randomized`` is refused unless ``--resume`` is
    given; ``off``/absent is the default and unchanged. The trainer calls this
    before any environment is built. The randomized mode randomizes each
    environment's episode clock at startup so resumed episodes do not end in
    synchronized waves; it is never applied to a fresh run.
    """
    mode = clock_mode or CLOCK_MODE_OFF
    if mode == CLOCK_MODE_OFF:
        return
    if mode != CLOCK_MODE_RANDOMIZED:
        raise InitialEpisodeClocksError(
            f"unknown --initial-episode-clocks mode {clock_mode!r}; expected "
            f"{CLOCK_MODE_OFF!r} or {CLOCK_MODE_RANDOMIZED!r}"
        )
    if not resume:
        raise InitialEpisodeClocksError(
            "--initial-episode-clocks randomized requires --resume: staggered "
            "episode timers are never applied to a fresh run (Decision 6)"
        )


def _resolve_underlying(runner: Any) -> Any:
    """The mjlab environment behind the runner's (possibly wrapped) env."""
    resolver = getattr(runner, "_underlying_env", None)
    if callable(resolver):
        return resolver()
    underlying = runner.env
    seen: set[int] = set()
    while hasattr(underlying, "env") and id(underlying) not in seen:
        seen.add(id(underlying))
        underlying = underlying.env
    return underlying


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise StartupCompatibilityError(f"startup relocation: {message}")


def _startup_seed(runner: Any) -> int:
    """A stable digest of version, training seed and restored transitions.

    Deliberately not Python's randomized ``hash()``: two resumes of the same
    checkpoint under the same seed must relocate identically.
    """
    material = (
        f"{STARTUP_VERSION}:{int(runner.config.get('seed', 0))}:"
        f"{int(runner.trainer.global_transitions)}"
    )
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")


def _seed_global_rngs(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _local_generator(device: Any, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) % (2**63 - 1))
    return generator


def _root_yaw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _finite_pair(value: Any, label: str) -> tuple[float, float]:
    """A finite ``(low, high)`` pair with ``low <= high``. Nothing else passes."""
    try:
        low, high = (float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise StartupCompatibilityError(
            f"startup relocation: {label} is not a (low, high) pair ({value!r})"
        ) from error
    _require(
        math.isfinite(low) and math.isfinite(high) and low <= high,
        f"{label} is not a finite (low, high) pair with low <= high ({value!r})",
    )
    return low, high


from scaldp.envs.instrumentation import simulator_override


def _state_snapshot(module: Any) -> dict[str, Any] | None:
    state_dict = getattr(module, "state_dict", None)
    if not callable(state_dict):
        return None
    return {
        key: value.detach().clone() if isinstance(value, torch.Tensor) else value
        for key, value in state_dict().items()
    }


def _same_state(before: dict[str, Any], after: dict[str, Any]) -> bool:
    if before.keys() != after.keys():
        return False
    for key, value in before.items():
        other = after[key]
        if isinstance(value, torch.Tensor):
            if not isinstance(other, torch.Tensor) or not torch.equal(value, other):
                return False
        elif value != other:
            return False
    return True


def _validate_reset_events(events: Any) -> dict[str, tuple[float, float]]:
    """The reset terms the relocation relies on, validated down to their functions.

    Names alone do not bound the contract: an installed event can skip an
    already-triggered term when ``min_step_count_between_reset > 0``
    (``event_manager.py:303–318``), and a same-named function with different
    semantics would silently place the robot somewhere else. Both supported
    events must be mjlab's own, explicitly in reset mode, with a zero minimum
    step count. Returns the finite ``x``/``y``/``yaw`` spawn bounds.
    """
    reset_specs = (
        ("reset_base", "reset_root_state_uniform"),
        ("reset_robot_joints", "reset_joints_by_offset"),
    )
    bounds: dict[str, tuple[float, float]] = {}
    for term_name, function_name in reset_specs:
        try:
            cfg = events.get_term_cfg(term_name)
        except Exception as error:  # noqa: BLE001 - fail closed on any layout drift
            raise StartupCompatibilityError(
                f"startup relocation: reset event {term_name!r} is missing from "
                f"the installed event manager ({error})"
            ) from error
        _require(
            getattr(cfg, "mode", None) == "reset",
            f"event {term_name!r} is not an explicit reset-mode term",
        )
        function = getattr(cfg, "func", None)
        _require(
            callable(function)
            and getattr(function, "__name__", "") == function_name
            and str(getattr(function, "__module__", "")) == "mjlab.envs.mdp.events",
            f"event {term_name!r} is not mjlab.envs.mdp.events.{function_name} "
            f"(got {function!r}); the placement contract depends on its semantics",
        )
        min_step = getattr(cfg, "min_step_count_between_reset", None)
        _require(
            isinstance(min_step, int)
            and not isinstance(min_step, bool)
            and min_step == 0,
            f"event {term_name!r} has min_step_count_between_reset={min_step!r}, "
            "expected 0; a nonzero value lets the installed event manager skip the "
            "reset because the construction passes already triggered it",
        )
        if term_name == "reset_base":
            params = getattr(cfg, "params", None)
            pose_range = params.get("pose_range") if isinstance(params, dict) else None
            _require(
                isinstance(pose_range, dict) and {"x", "y", "yaw"} <= set(pose_range),
                "reset_base params carry no pose_range with x/y/yaw spawn bounds",
            )
            for axis in ("x", "y", "yaw"):
                bounds[axis] = _finite_pair(
                    pose_range[axis], f"reset_base pose_range {axis}"
                )
    return bounds


def _validate_interval_layout(
    events: Any, num_envs: int
) -> tuple[int, tuple[float, float]]:
    """Only the one supported interval layout: plain-function push_robot, no extras."""
    names = getattr(events, "_mode_term_names", None)
    class_cfgs = getattr(events, "_mode_class_term_cfgs", None)
    _require(
        isinstance(names, dict) and isinstance(class_cfgs, dict),
        "the event manager exposes no _mode_term_names/_mode_class_term_cfgs mappings",
    )
    interval_names = list(names.get("interval", []))
    _require(
        interval_names == ["push_robot"],
        f"interval events are {interval_names!r}; the supported layout is exactly "
        "['push_robot'] with no additional or mixed interval terms",
    )
    _require(
        not list(class_cfgs.get("interval", [])),
        "class-based interval terms are present; the installed reset() resamples "
        "their timers through a misaligned index and the relocation does not "
        "support that layout",
    )
    timers = getattr(events, "_interval_term_time_left", None)
    _require(
        isinstance(timers, list)
        and len(timers) == len(interval_names)
        and isinstance(timers[0], torch.Tensor),
        "the interval timer tensor list does not align one-to-one with the interval terms",
    )
    _require(
        tuple(timers[0].shape) == (num_envs,),
        f"the push_robot timer has shape {tuple(timers[0].shape)}, expected ({num_envs},)",
    )
    push_cfg = events.get_term_cfg("push_robot")
    _require(
        getattr(push_cfg, "is_global_time", None) is False,
        "push_robot uses a global timer (or declares none); only per-environment timers are supported",
    )
    interval_range = _finite_pair(
        getattr(push_cfg, "interval_range_s", None), "push_robot interval_range_s"
    )
    return 0, interval_range


def _validate_preconditions(
    runner: Any,
    env: Any,
    seed: dict[str, Any] | None,
    *,
    initial_episode_clocks: str = CLOCK_MODE_OFF,
) -> dict[str, Any]:
    """Every check that must hold before anything is mutated. Fail closed."""
    from scaldp.tasks import get_task_spec

    trainer = runner.trainer
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    _require(terrain is not None, "the environment has no scene.terrain")
    for name in ("terrain_levels", "terrain_types", "env_origins", "terrain_origins"):
        _require(
            isinstance(getattr(terrain, name, None), torch.Tensor),
            f"the terrain has no tensor {name}",
        )
    num_envs = int(env.num_envs)
    for name in ("terrain_levels", "terrain_types"):
        _require(
            tuple(getattr(terrain, name).shape) == (num_envs,),
            f"{name} does not have shape ({num_envs},)",
        )
    _require(
        tuple(terrain.env_origins.shape) == (num_envs, 3),
        f"env_origins has shape {tuple(terrain.env_origins.shape)}, expected ({num_envs}, 3)",
    )
    _require(
        terrain.terrain_origins.dim() == 3
        and int(terrain.terrain_origins.shape[-1]) == 3,
        f"terrain_origins has shape {tuple(terrain.terrain_origins.shape)}, expected (rows, columns, 3)",
    )
    curriculum = getattr(env, "curriculum_manager", None)
    _require(curriculum is not None, "the environment has no curriculum_manager")
    _require(
        hasattr(curriculum, "__dict__")
        and callable(getattr(curriculum, "compute", None)),
        "the curriculum manager has no instance-overridable compute",
    )
    try:
        curriculum.get_term_cfg("terrain_levels")
    except Exception as error:  # noqa: BLE001 - fail closed on any layout drift
        raise StartupCompatibilityError(
            "startup relocation: no 'terrain_levels' curriculum term on the "
            f"installed curriculum manager ({error})"
        ) from error
    events = getattr(env, "event_manager", None)
    _require(events is not None, "the environment has no event_manager")
    pose_bounds = _validate_reset_events(events)
    try:
        events.get_term_cfg("randomize_terrain")
    except Exception:  # noqa: BLE001 - the play-only randomizer must be absent
        pass
    else:
        raise StartupCompatibilityError(
            "startup relocation: 'randomize_terrain' is active, which is the play "
            "configuration; refusing to relocate a training startup under it"
        )
    push_index, interval_range = _validate_interval_layout(events, num_envs)

    commands = getattr(env, "command_manager", None)
    get_term = getattr(commands, "get_term", None)
    _require(
        callable(get_term),
        "command_manager exposes no public get_term; the twist access contract "
        "(mjlab 1.2.0 CommandManager.get_term) has drifted",
    )
    try:
        twist = get_term("twist")
    except Exception as error:  # noqa: BLE001 - fail closed on any layout drift
        raise StartupCompatibilityError(
            f"startup relocation: command_manager.get_term('twist') failed ({error!r})"
        ) from error
    _require(twist is not None, "command_manager.get_term('twist') returned nothing")
    twist_cfg = getattr(twist, "cfg", None)
    _require(
        twist_cfg is not None and hasattr(twist_cfg, "init_velocity_prob"),
        "the twist command term carries no explicit init_velocity_prob field; "
        "defaults are not accepted",
    )
    init_velocity_prob = float(twist_cfg.init_velocity_prob)
    _require(
        init_velocity_prob == 0.0,
        f"twist init_velocity_prob is {init_velocity_prob}, not 0.0; resampling "
        "could move the robot after its state has been forwarded",
    )
    _require(
        callable(getattr(twist, "_update_command", None))
        and hasattr(twist, "__dict__"),
        "the twist command term has no instance-overridable _update_command",
    )
    observations = getattr(env, "observation_manager", None)
    _require(
        observations is not None
        and callable(getattr(observations, "compute", None))
        and hasattr(observations, "__dict__"),
        "the environment has no instance-overridable observation_manager.compute",
    )
    scene = getattr(env, "scene", None)
    _require(
        callable(getattr(scene, "write_data_to_sim", None)),
        "the scene has no write_data_to_sim",
    )
    for sim_method in ("forward", "sense"):
        _require(
            callable(getattr(getattr(env, "sim", None), sim_method, None)),
            f"the simulator has no {sim_method}",
        )
    _require(
        callable(getattr(env, "_reset_idx", None)),
        "the installed env has no _reset_idx (mjlab 1.2.0 surface has drifted)",
    )
    clock = getattr(env, "episode_length_buf", None)
    _require(
        isinstance(clock, torch.Tensor) and tuple(clock.shape) == (num_envs,),
        "the environment has no per-environment episode clock tensor",
    )
    _require(
        bool((clock == 0).all()),
        f"episode clocks are not all zero (min {int(clock.min().item())}, max "
        f"{int(clock.max().item())}); collection has started, and the relocation is only "
        "defined before the first rollout",
    )
    max_episode_length: int | None = None
    if initial_episode_clocks == CLOCK_MODE_RANDOMIZED:
        # Fix B needs a horizon to draw against. The zero-clock check above is
        # deliberately untouched: the randomization may only be written over a
        # verified zeroed clock, after the relocation.
        max_episode_length = getattr(env, "max_episode_length", None)
        _require(
            isinstance(max_episode_length, int)
            and not isinstance(max_episode_length, bool)
            and max_episode_length > 0,
            f"the environment exposes no positive integer max_episode_length "
            f"(got {max_episode_length!r}); the randomized clock draw has no horizon",
        )
    robot_data = getattr(scene["robot"], "data", None)
    _require(robot_data is not None, "the robot has no data facade")
    for tensor_name, width in (("root_link_pos_w", 3), ("root_link_quat_w", 4)):
        tensor = getattr(robot_data, tensor_name, None)
        _require(
            isinstance(tensor, torch.Tensor)
            and tuple(tensor.shape) == (num_envs, width),
            f"robot data {tensor_name} does not have shape ({num_envs}, {width})",
        )
    contract = runner.config.get("contract") or {}
    _require(
        "actor_observation_dim" in contract and "critic_observation_dim" in contract,
        "the run config carries no contract observation dimensions; the observation "
        "postcondition has nothing to check against",
    )
    storage = getattr(trainer, "storage", None)
    _require(
        storage is not None and hasattr(storage, "cursor"),
        "the rollout storage exposes no explicit cursor field; defaults are not accepted",
    )
    storage_cursor = int(storage.cursor)
    _require(
        storage_cursor == 0,
        f"the restored rollout storage cursor is {storage_cursor}, not empty; "
        "refusing to splice old transitions onto a freshly initialized simulator",
    )
    for attribute in (
        "episode_return",
        "episode_length",
        "actor_raw",
        "critic_raw",
        "actor_obs",
        "critic_obs",
    ):
        _require(
            getattr(runner, attribute, None) is not None,
            f"the runner is missing {attribute}",
        )
    for normalizer in ("actor_normalizer", "critic_normalizer"):
        # R9 retained: getattr only in _validate_preconditions. Read only the finite startup
        # normalizer/cache roster for the existing relocation check. Never update statistics, guess
        # absent fields, or import offline analysis/playback through this guard.
        _require(
            callable(getattr(trainer, normalizer, None)),
            f"the trainer has no {normalizer} to refresh caches with",
        )
        # R9 retained: getattr only in _validate_preconditions. Read only the finite startup
        # normalizer/cache roster for the existing relocation check. Never update statistics, guess
        # absent fields, or import offline analysis/playback through this guard.
        _require(
            callable(getattr(getattr(trainer, normalizer), "state_dict", None)),
            f"the trainer's {normalizer} exposes no state_dict; the no-statistics-update "
            "postcondition cannot be measured",
        )
    if seed is not None:
        levels, types = occupancy_assignments(seed["occupancy"], num_envs)
        num_rows = int(terrain.terrain_origins.shape[0])
        num_columns = int(terrain.terrain_origins.shape[1])
        _require(
            max(levels) < num_rows and min(levels) >= 0,
            f"seed levels exceed the terrain grid of {num_rows} rows",
        )
        _require(
            max(types) < num_columns and min(types) >= 0,
            f"seed types exceed the terrain grid of {num_columns} columns",
        )
    else:
        # No seed: the reference assignment is the one at entry. The
        # coordinated reset below must leave it untouched, and the live
        # postconditions check exactly that.
        levels = [int(value) for value in terrain.terrain_levels.tolist()]
        types = [int(value) for value in terrain.terrain_types.tolist()]
    actor_dim = int(contract["actor_observation_dim"])
    task_id = runner.config.get("task_id")
    if task_id is not None:
        actor_dim = int(get_task_spec(task_id).actor_transport_dim)
    return {
        "num_envs": num_envs,
        "levels": levels,
        "types": types,
        "push_index": push_index,
        "interval_range_s": interval_range,
        "init_velocity_prob": init_velocity_prob,
        "pose_bounds": pose_bounds,
        "max_episode_length": max_episode_length,
        "actor_dim": actor_dim,
        "critic_dim": int(contract["critic_observation_dim"]),
    }


def _floats(tensor: torch.Tensor) -> list:
    return tensor.detach().cpu().double().tolist()


def _install_first_episode_guard(
    env: Any,
    offsets: torch.Tensor,
    *,
    evidence_path: str | Path | None = None,
) -> dict[str, Any]:
    """Wrap the live ``terrain_levels`` term so shortened first episodes are
    never evaluated as normal curriculum outcomes (plan §4.2).

    What it does, exactly:

    1. ``pending`` starts as ``offsets > 0`` per environment; offset-zero
       environments are eligible from the start.
    2. When the manager calls the term for a set of reset IDs, the IDs are
       partitioned: the *unchanged original term* (and its
       ``update_env_origins`` and ordinary audit record) runs only for
       eligible IDs.
    3. Pending IDs get no term call and no origin update; one suppression
       record per ID is appended (ID, drawn offset, physical episode length
       read as ``episode_length_buf[id] - offset[id]``, the untouched row, and
       the reason) to ``evidence_path`` when given. The startup record is not
       fabricated into ordinary audit rows -- suppressed resets are separate
       startup evidence, and eligible resets keep the original recorder and
       replay check.
    4. A pending ID is cleared after its first episode end (the call that
       suppressed it), so exactly one shortened first episode per affected
       environment is voided -- an early fall inside it is suppressed with the
       timeout, because the whole episode began under an artificial clock and
       phase. When no pending ID remains, the wrapper restores the original
       term and dismantles itself. If every incoming ID is pending, the
       current terrain-level mean is returned without invoking the term.

    The guard acts inside the curriculum call (mjlab updates the curriculum
    and auto-resets before ``env.step`` returns), restores the original term
    on any exception, and verifies that the installation took effect. The
    critic-support restart path needs no runner change: an administrative
    ``env.reset()`` during that restart reaches the wrapper, still-pending
    IDs are suppressed once more and cleared, the wrapper then dismantles,
    and the restarted task continues fully eligible.
    """
    curriculum = env.curriculum_manager
    cfg = curriculum.get_term_cfg("terrain_levels")
    original_func = getattr(cfg, "func", None)
    _require(
        callable(original_func),
        "the terrain_levels term carries no callable func for the first-episode guard to wrap",
    )
    clock = getattr(env, "episode_length_buf", None)
    _require(
        isinstance(clock, torch.Tensor) and clock.numel() == offsets.numel(),
        "the episode clock tensor does not align with the drawn initial offsets",
    )
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    _require(
        terrain is not None and isinstance(terrain.terrain_levels, torch.Tensor),
        "the guard needs the live terrain_levels tensor",
    )
    pending = (offsets > 0).clone()
    from contextlib import ExitStack

    bridge = ExitStack()
    state = {"removed": False}
    records: list[dict[str, Any]] = []

    def _ids(env_ids: Any) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(pending.numel(), device=pending.device)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.flatten().to(device=pending.device, dtype=torch.long)
        raise StartupCompatibilityError(
            f"first-episode guard: unsupported env_ids payload {env_ids!r}"
        )

    def _guarded_term(env_: Any, env_ids: Any, **params: Any) -> Any:
        # mjlab calls term cfg funcs as func(env, env_ids, **term_cfg.params)
        # (curriculum_manager.py:116); the terrain_levels term carries
        # command_name/asset_cfg params that must reach the original term
        # untouched for eligible IDs.
        if state["removed"]:
            return original_func(env_, env_ids, **params)
        try:
            ids = _ids(env_ids)
            is_pending = pending[ids]
            eligible = ids[~is_pending]
            suppressed = ids[is_pending]
            if bool(is_pending.all()) and eligible.numel() == 0:
                # Every incoming ID is pending: return the current mean
                # without invoking the original term.
                result: Any = terrain.terrain_levels.float().mean()
            elif eligible.numel():
                result = original_func(env_, eligible, **params)
            else:
                result = None
            if suppressed.numel():
                # The progress curriculum's episode accumulators must not leak
                # the artificial shortened episode into the first eligible one:
                # clear them without touching the row and without an ordinary
                # audit row. Old-family terms carry no buffers; the clear is a
                # no-op there (slopes plan 2026-10-27, §5).
                try:
                    from src.tasks.velocity.mdp.command_progress import (
                        clear_progress_buffers,
                    )
                except ImportError:  # pragma: no cover - fork always present in sim
                    clear_progress_buffers = None  # noqa: F811
                if clear_progress_buffers is not None:
                    clear_progress_buffers(env_, suppressed)
                for env_id in suppressed.tolist():
                    record = {
                        "env": int(env_id),
                        "offset": int(offsets[env_id]),
                        "physical_length": int(clock[env_id]) - int(offsets[env_id]),
                        "row": int(terrain.terrain_levels[env_id]),
                        "reason": GUARD_REASON,
                    }
                    records.append(record)
                    if evidence_path is not None:
                        path = Path(evidence_path)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(record, sort_keys=True) + "\n")
                pending[suppressed] = False
            if not bool(pending.any()):
                # Every affected environment has had its one shortened first
                # episode; the original term is live again.
                bridge.close()
                state["removed"] = True
            return result
        except BaseException:
            bridge.close()
            state["removed"] = True
            raise

    try:
        bridge.enter_context(simulator_override(cfg, "func", _guarded_term))
        _require(
            curriculum.get_term_cfg("terrain_levels").func is _guarded_term,
            "the first-episode guard did not install on the live terrain_levels term",
        )
    except BaseException:
        bridge.close()
        raise
    return {
        "pending": pending,
        "offsets": offsets,
        "records": records,
        "state": state,
        "evidence_path": str(evidence_path) if evidence_path is not None else None,
    }


def apply_seeded_startup(
    runner: Any,
    seed: dict[str, Any] | None,
    *,
    initial_episode_clocks: str = CLOCK_MODE_OFF,
    diagnostics_path: str | Path | None = None,
) -> dict[str, Any]:
    """Relocate every robot onto its tile assignment before the first rollout.

    With ``seed`` the recorded occupancy is applied first (Fix A). With
    ``initial_episode_clocks="randomized"`` (Fix B, resumed legs only) the
    reset-zeroed episode clocks are then overwritten with a deterministic
    uniform draw over ``[0, max_episode_length)`` before the completion phase
    computes observations, and a first-episode guard is armed.

    Validation precedes mutation; the learner RNG and the audit attachment are
    restored in ``finally`` even on failure, and any failure -- including a
    failed live postcondition -- raises before the first rollout can start.
    """
    env = _resolve_underlying(runner)
    trainer = runner.trainer
    clocks_randomized = initial_episode_clocks == CLOCK_MODE_RANDOMIZED
    if initial_episode_clocks not in (CLOCK_MODE_OFF, CLOCK_MODE_RANDOMIZED):
        raise InitialEpisodeClocksError(
            f"unknown initial episode clocks mode {initial_episode_clocks!r}; expected "
            f"{CLOCK_MODE_OFF!r} or {CLOCK_MODE_RANDOMIZED!r}"
        )
    if clocks_randomized and int(getattr(trainer, "global_transitions", 0)) <= 0:
        # Defense in depth behind the trainer's --resume refusal: staggered
        # timers are never applied to a run that restored no checkpoint.
        raise InitialEpisodeClocksError(
            "initial episode clocks are randomized but the restored transition "
            "count is 0: staggered timers are never applied to a fresh run "
            "(Decision 6)"
        )
    checked = _validate_preconditions(
        runner, env, seed, initial_episode_clocks=initial_episode_clocks
    )
    num_envs: int = checked["num_envs"]
    device = env.device
    terrain = env.scene.terrain
    robot_data = env.scene["robot"].data

    startup_seed = _startup_seed(runner)
    learner_rng = capture_rng_state(trainer.per_environment_generators)
    audit_existed = runner.curriculum_audit is not None
    runner._detach_curriculum_audit()
    try:
        _seed_global_rngs(startup_seed)
        construction = {
            "levels": [int(value) for value in terrain.terrain_levels.tolist()],
            "types": [int(value) for value in terrain.terrain_types.tolist()],
        }
        pre_reset_pos = robot_data.root_link_pos_w.detach().clone()
        pre_reset_quat = robot_data.root_link_quat_w.detach().clone()
        seed_note: str | None = None
        if seed is not None:
            seed_note = apply_curriculum_seed(env, seed)
        seeded_levels = terrain.terrain_levels.detach().clone()
        seeded_types = terrain.terrain_types.detach().clone()

        curriculum = env.curriculum_manager
        suppression_calls = {"count": 0}

        def _suppressed_compute(env_ids: Any = None) -> dict[str, Any]:
            suppression_calls["count"] += 1
            return {}

        with simulator_override(curriculum, "compute", _suppressed_compute):
            _require(
                curriculum.__dict__.get("compute") is _suppressed_compute
                and curriculum.compute is _suppressed_compute,
                "the curriculum compute suppression did not install on the live "
                "instance; refusing to reset with the curriculum term active",
            )
            all_env_ids = torch.arange(num_envs, device=device, dtype=torch.int64)
            env._reset_idx(all_env_ids)
        assignment_changed_by_reset = not (
            torch.equal(terrain.terrain_levels, seeded_levels)
            and torch.equal(terrain.terrain_types, seeded_types)
        )

        # Fix B: stagger the resumed episode clocks. The write happens only
        # over a verified zeroed clock (the reset's own effect), before the
        # completion phase computes observations, so the gait-phase
        # observation and the feet_gait reward see the new clock on the first
        # resumed episode. copy_, never rebinding: the adapter holds an alias
        # to this exact tensor. The draw is a local generator on the derived
        # startup seed, so the same checkpoint and training seed stagger
        # identically; the learner RNG is restored in finally regardless.
        clock_offsets: torch.Tensor | None = None
        horizon: int | None = checked["max_episode_length"]
        if clocks_randomized:
            clock_now = env.episode_length_buf
            if not bool((clock_now == 0).all()):
                raise StartupPostconditionError(
                    "startup relocation postconditions failed: episode clocks are not all "
                    f"zero after the administrative reset (min "
                    f"{int(clock_now.min().item())}, max {int(clock_now.max().item())}); "
                    "randomized initial clocks may only be written over a verified "
                    "zeroed clock"
                )
            horizon = int(checked["max_episode_length"])
            clock_generator = _local_generator(clock_now.device, startup_seed)
            clock_offsets = torch.randint(
                horizon,
                tuple(clock_now.shape),
                generator=clock_generator,
                device=clock_now.device,
                dtype=torch.long,
            )
            clock_now.copy_(clock_offsets)

        # Push-timer hygiene: a fresh, deterministic draw inside the configured
        # interval. No push is fired. (mjlab leaves the stale construction draw
        # in place; the value is already inside the window, so this is
        # determinism, not danger.)
        events = env.event_manager
        push_timer = events._interval_term_time_left[checked["push_index"]]
        lower, upper = checked["interval_range_s"]
        generator = _local_generator(push_timer.device, startup_seed)
        push_timer.copy_(
            lower
            + (upper - lower)
            * torch.rand(
                push_timer.shape, device=push_timer.device, generator=generator
            )
        )

        # Completion phase, in the public reset's order, with the command
        # postprocess and history update measured by counting passthroughs.
        twist = env.command_manager.get_term("twist")
        observation_manager = env.observation_manager
        original_postprocess = twist._update_command
        original_obs_compute = observation_manager.compute
        postprocess_calls = {"count": 0}
        history_updates = {"count": 0}

        def _counted_postprocess() -> None:
            postprocess_calls["count"] += 1
            original_postprocess()

        def _counted_obs_compute(update_history: bool = False) -> Any:
            if update_history:
                history_updates["count"] += 1
            return original_obs_compute(update_history=update_history)

        with simulator_override(twist, "_update_command", _counted_postprocess):
            with simulator_override(
                observation_manager, "compute", _counted_obs_compute
            ):
                env.scene.write_data_to_sim()
                env.sim.forward()
                twist._update_command()
                env.sim.sense()
                env.obs_buf = observation_manager.compute(update_history=True)

        # _reset_idx reset the observation manager after assigning the relocated tile;
        # this completion compute primes camera delay from the relocated pose.
        refresh = getattr(runner.env, "refresh_observations", None)
        if callable(refresh):
            actor_raw, critic_raw = refresh(env.obs_buf, getattr(env, "extras", None))
        else:
            from scaldp.observations.extract import extract_observation_groups

            actor_raw, critic_raw = extract_observation_groups(
                env.obs_buf,
                getattr(env, "extras", None),
                task_id=runner.config.get("task_id"),
                actor_reads_camera=runner.config.get("contract", {}).get("actor_reads_camera", True),
            )
        # R9 retained: getattr only in apply_seeded_startup, apply_seeded_startup. Read only the
        # finite startup normalizer/cache roster for the existing relocation check. Never update
        # statistics, guess absent fields, or import offline analysis/playback through this guard.
        normalizer_before = {
            name: _state_snapshot(getattr(trainer, name))
            for name in ("actor_normalizer", "critic_normalizer")
        }
        with torch.no_grad():
            runner.actor_raw = actor_raw
            runner.critic_raw = critic_raw
            runner.actor_obs = trainer.actor_normalizer(actor_raw)
            runner.critic_obs = trainer.critic_normalizer(critic_raw)
        # R9 retained: getattr only in apply_seeded_startup, apply_seeded_startup. Read only the
        # finite startup normalizer/cache roster for the existing relocation check. Never update
        # statistics, guess absent fields, or import offline analysis/playback through this guard.
        normalizer_after = {
            name: _state_snapshot(getattr(trainer, name)) for name in normalizer_before
        }
        uncaptured = [
            name
            for name in normalizer_before
            if normalizer_before[name] is None or normalizer_after[name] is None
        ]
        if uncaptured:
            raise StartupPostconditionError(
                f"startup relocation postconditions failed: normalizer state of {uncaptured} "
                "could not be captured, so the no-statistics-update postcondition is unmeasured"
            )
        normalizer_unchanged = all(
            _same_state(normalizer_before[name], normalizer_after[name])
            for name in normalizer_before
        )
        runner.episode_return.zero_()
        runner.episode_length.zero_()
        extras = getattr(env, "extras", None)
        if isinstance(extras, dict) and "log" in extras:
            extras["log"] = {}

        # Live postconditions: the mutated environment itself must prove the
        # relocation before collection is permitted. Any failure raises; the
        # finally below restores RNG and the audit attachment.
        failures: list[str] = []
        live_levels = [int(value) for value in terrain.terrain_levels.tolist()]
        live_types = [int(value) for value in terrain.terrain_types.tolist()]
        if live_levels != checked["levels"] or live_types != checked["types"]:
            failures.append(
                f"live terrain assignment {list(zip(live_levels, live_types))} != seeded "
                f"{list(zip(checked['levels'], checked['types']))}"
            )
        if assignment_changed_by_reset:
            failures.append(
                "the administrative reset changed the seeded terrain assignment"
            )
        num_rows, num_columns = (
            int(terrain.terrain_origins.shape[0]),
            int(terrain.terrain_origins.shape[1]),
        )
        live_origins = terrain.env_origins.detach().clone()
        if all(0 <= level < num_rows for level in live_levels) and all(
            0 <= kind < num_columns for kind in live_types
        ):
            expected_origins = terrain.terrain_origins[
                torch.as_tensor(
                    live_levels, dtype=torch.long, device=live_origins.device
                ),
                torch.as_tensor(
                    live_types, dtype=torch.long, device=live_origins.device
                ),
            ]
            if not torch.allclose(
                live_origins, expected_origins, atol=PLACEMENT_ATOL, rtol=0.0
            ):
                failures.append(
                    "live env_origins disagree with the terrain-grid lookup"
                )
        else:
            failures.append(
                f"live terrain indices fall outside the {num_rows}x{num_columns} grid"
            )
        clock = env.episode_length_buf
        clock_max = int(clock.max().item())
        if clock_offsets is None:
            if not bool((clock == 0).all()):
                failures.append(
                    f"episode clocks are not all zero (min {int(clock.min().item())}, max {clock_max})"
                )
        elif not bool((clock == clock_offsets).all()):
            failures.append(
                f"episode clocks do not equal the drawn initial offsets "
                f"(min {int(clock.min().item())}, max {clock_max}; expected offsets "
                f"min {int(clock_offsets.min().item())}, max {int(clock_offsets.max().item())})"
            )
        if suppression_calls["count"] < 1:
            failures.append(
                "the curriculum suppression wrapper was never invoked during the reset"
            )
        if postprocess_calls["count"] != 1:
            failures.append(
                f"the twist command postprocess ran {postprocess_calls['count']} time(s), expected 1"
            )
        if history_updates["count"] != 1:
            failures.append(
                f"the observation history updated {history_updates['count']} time(s), expected 1"
            )

        position = robot_data.root_link_pos_w.detach().clone()
        quat = robot_data.root_link_quat_w.detach().clone()
        if not bool(torch.isfinite(position).all()) or not bool(
            torch.isfinite(quat).all()
        ):
            failures.append("post-reset root state contains non-finite values")
        pose_bounds = checked["pose_bounds"]
        offsets = position[:, :2] - live_origins[:, :2]
        for axis_index, axis in enumerate(("x", "y")):
            low, high = pose_bounds[axis]
            outside = (
                (offsets[:, axis_index] < low - PLACEMENT_ATOL)
                | (offsets[:, axis_index] > high + PLACEMENT_ATOL)
                | ~torch.isfinite(offsets[:, axis_index])
            )
            for env_id in outside.nonzero().flatten().tolist():
                failures.append(
                    f"env {env_id} root {axis} offset {float(offsets[env_id, axis_index]):.4f} m from "
                    f"its seeded origin is outside reset_base pose_range [{low}, {high}]"
                )
        yaw = _root_yaw(quat)
        yaw_low, yaw_high = pose_bounds["yaw"]
        outside_yaw = (
            (yaw < yaw_low - PLACEMENT_ATOL)
            | (yaw > yaw_high + PLACEMENT_ATOL)
            | ~torch.isfinite(yaw)
        )
        for env_id in outside_yaw.nonzero().flatten().tolist():
            failures.append(
                f"env {env_id} root yaw {float(yaw[env_id]):.4f} rad is outside reset_base "
                f"pose_range yaw [{yaw_low}, {yaw_high}]"
            )
        yaw_width = yaw_high - yaw_low
        replaced = ((quat - pre_reset_quat).abs().amax(dim=1) > 0) | (
            (position - pre_reset_pos).abs().amax(dim=1) > 0
        )
        replaced_count = int(replaced.sum().item())
        if yaw_width > 0 and replaced_count != num_envs:
            failures.append(
                f"root state was not replaced by the reset event for env(s) "
                f"{(~replaced).nonzero().flatten().tolist()}"
            )
        timer_min = float(push_timer.min().item())
        timer_max = float(push_timer.max().item())
        if not (lower <= timer_min <= timer_max <= upper):
            failures.append(
                f"push timer [{timer_min}, {timer_max}] outside its window [{lower}, {upper}]"
            )
        command = getattr(twist, "command", None)
        command_record: dict[str, Any] = {
            "init_velocity_prob": checked["init_velocity_prob"]
        }
        if isinstance(command, torch.Tensor):
            command_record["shape"] = list(command.shape)
            command_record["finite"] = bool(torch.isfinite(command).all())
            if (
                tuple(command.shape) != (num_envs, TWIST_COMMAND_WIDTH)
                or not command_record["finite"]
            ):
                failures.append(
                    f"twist command has shape {list(command.shape)} or non-finite values"
                )
        else:
            failures.append("the twist command term exposes no command tensor")
        actor_dim = int(actor_raw.shape[-1])
        critic_dim = int(critic_raw.shape[-1])
        if (actor_dim, critic_dim) != (checked["actor_dim"], checked["critic_dim"]):
            failures.append(
                f"refreshed observations are ({actor_dim}, {critic_dim}), expected "
                f"({checked['actor_dim']}, {checked['critic_dim']})"
            )
        if tuple(actor_raw.shape[:-1]) != (num_envs,) or tuple(
            critic_raw.shape[:-1]
        ) != (num_envs,):
            failures.append(
                f"refreshed observations cover {tuple(actor_raw.shape[:-1])}/{tuple(critic_raw.shape[:-1])} "
                f"environments, expected ({num_envs},)"
            )
        if normalizer_unchanged is False:
            failures.append("the cache refresh changed normalizer statistics")
        if failures:
            raise StartupPostconditionError(
                "startup relocation postconditions failed: " + "; ".join(failures)
            )

        # Fix B's guard is armed only after initialization passed every live
        # postcondition. Suppressed first episodes are separate startup
        # evidence; eligible resets keep the ordinary audit recorder.
        guard: dict[str, Any] | None = None
        guard_evidence_path: str | None = None
        if clock_offsets is not None:
            if diagnostics_path is not None:
                guard_evidence_path = str(
                    Path(diagnostics_path).parent / GUARD_EVIDENCE_FILENAME
                )
            guard = _install_first_episode_guard(
                env, clock_offsets, evidence_path=guard_evidence_path
            )
            if guard_evidence_path is not None:
                guard_evidence_path = str(guard["evidence_path"])
        pending_envs = (
            (clock_offsets > 0).nonzero().flatten().tolist()
            if clock_offsets is not None
            else []
        )

        record: dict[str, Any] = {
            "version": STARTUP_VERSION,
            "startup_seed": startup_seed,
            "num_envs": num_envs,
            "seed_file": seed.get("path", "unrecorded") if seed is not None else None,
            # Declared input, kept for provenance only; the verifier checks live_*.
            "seed_assignment": {"levels": checked["levels"], "types": checked["types"]},
            "construction_assignment": construction,
            "live_levels": live_levels,
            "live_types": live_types,
            "live_env_origins": _floats(live_origins),
            "terrain_origins": _floats(terrain.terrain_origins),
            "pre_reset_root_pos": _floats(pre_reset_pos),
            "pre_reset_root_yaw": _floats(_root_yaw(pre_reset_quat)),
            "post_reset_root_pos": _floats(position),
            "post_reset_root_yaw": _floats(yaw),
            "reset_base_pose_range": {
                axis: list(bound) for axis, bound in pose_bounds.items()
            },
            "measured": {
                "suppression_wrapper_invocations": suppression_calls["count"],
                "assignment_changed_by_reset": assignment_changed_by_reset,
                "postprocess_calls": postprocess_calls["count"],
                "history_updates": history_updates["count"],
                "episode_clock_max": clock_max,
                "root_state_replaced_envs": replaced_count,
                "normalizer_state_unchanged": normalizer_unchanged,
            },
            "push_robot": {
                "index": checked["push_index"],
                "interval_range_s": list(checked["interval_range_s"]),
                "timer_min": timer_min,
                "timer_max": timer_max,
                "note": "hygiene write; the stale draw was already inside the window",
            },
            "command": command_record,
            "obs_dims": {"actor": actor_dim, "critic": critic_dim},
            "initial_episode_clocks": (
                {
                    "mode": CLOCK_MODE_RANDOMIZED,
                    "max_episode_length": horizon,
                    "offsets": [int(value) for value in clock_offsets.tolist()],
                    "pending_envs": [int(value) for value in pending_envs],
                    "guard": {
                        "term": "terrain_levels",
                        "reason": GUARD_REASON,
                        "evidence_path": guard_evidence_path,
                    },
                }
                if clock_offsets is not None
                else {"mode": CLOCK_MODE_OFF}
            ),
            "seed_note": seed_note,
        }
        if diagnostics_path is not None:
            path = Path(diagnostics_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8"
            )
            record["diagnostics_path"] = str(path)
        return record
    finally:
        restore_rng_state(learner_rng, trainer.per_environment_generators)
        if audit_existed:
            runner._attach_curriculum_audit()


def maybe_seeded_startup(
    runner: Any,
    environ: Mapping[str, str] | None = None,
    *,
    diagnostics_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fix A + Fix B entry point: relocate only when the seed knob is set or
    randomized initial episode clocks are requested.

    Returns None on the default path (knob unset, clocks off) without touching
    anything. The clocks mode comes from the run config
    (``initial_episode_clocks``), which the trainer fills only from an explicit
    ``--initial-episode-clocks`` and refuses without ``--resume``; this helper
    repeats the refusal against the restored transition count as defense in
    depth. Diagnostics run only when ``TRUDI_STARTUP_DIAGNOSTICS`` (or the
    explicit argument) asks -- never by default.
    """
    environ = os.environ if environ is None else environ
    path = environ.get(KNOB)
    clock_mode = (
        runner.config.get(INITIAL_EPISODE_CLOCKS_CONFIG_FIELD) or CLOCK_MODE_OFF
    )
    if clock_mode not in (CLOCK_MODE_OFF, CLOCK_MODE_RANDOMIZED):
        raise InitialEpisodeClocksError(
            f"unknown initial_episode_clocks mode {clock_mode!r}; expected "
            f"{CLOCK_MODE_OFF!r} or {CLOCK_MODE_RANDOMIZED!r}"
        )
    if not path and clock_mode != CLOCK_MODE_RANDOMIZED:
        return None
    if (
        clock_mode == CLOCK_MODE_RANDOMIZED
        and int(getattr(runner.trainer, "global_transitions", 0)) <= 0
    ):
        raise InitialEpisodeClocksError(
            "initial episode clocks are randomized but the restored transition "
            "count is 0: staggered timers are never applied to a fresh run "
            "(Decision 6)"
        )
    seed = load_curriculum_seed(path) if path else None
    diagnostics = environ.get(DIAGNOSTICS_KNOB) or diagnostics_path
    return apply_seeded_startup(
        runner, seed, initial_episode_clocks=clock_mode, diagnostics_path=diagnostics
    )


__all__ = [
    "Any",
    "CLOCK_MODE_OFF",
    "CLOCK_MODE_RANDOMIZED",
    "DIAGNOSTICS_KNOB",
    "GUARD_EVIDENCE_FILENAME",
    "GUARD_REASON",
    "INITIAL_EPISODE_CLOCKS_CONFIG_FIELD",
    "InitialEpisodeClocksError",
    "KNOB",
    "Mapping",
    "PLACEMENT_ATOL",
    "Path",
    "STARTUP_VERSION",
    "StartupCompatibilityError",
    "StartupPostconditionError",
    "TWIST_COMMAND_WIDTH",
    "_finite_pair",
    "_floats",
    "_install_first_episode_guard",
    "_local_generator",
    "_require",
    "_resolve_underlying",
    "_root_yaw",
    "_same_state",
    "_seed_global_rngs",
    "_startup_seed",
    "_state_snapshot",
    "_validate_interval_layout",
    "_validate_preconditions",
    "_validate_reset_events",
    "apply_curriculum_seed",
    "apply_seeded_startup",
    "capture_rng_state",
    "hashlib",
    "json",
    "load_curriculum_seed",
    "math",
    "maybe_seeded_startup",
    "np",
    "occupancy_assignments",
    "os",
    "random",
    "refuse_clocks_without_resume",
    "restore_rng_state",
    "simulator_override",
    "torch",
]
