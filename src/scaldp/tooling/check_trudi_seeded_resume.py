#!/usr/bin/env python3
"""Seeded-resume acceptance fixture for Fix A (docs/stale/resume-seed-fix.md).

``prepare`` writes a disposable 16-environment tiny config, an empty sibling
``shared.yaml`` (the loader looks beside the config file), and a 16-environment
seed file under ``--root``. ``verify`` re-reads the two runs' evidence and fails
nonzero unless the seeded resume satisfies every gating A-only acceptance check.

Gating checks read live, measured evidence from ``training_start.json``: the
post-reset terrain indices, live origins against the captured terrain grid,
roots against the live origins, root state replaced by the reset event, and the
counting wrappers. Every array must have the exact expected shape and finite
values. The first-episode distance ceiling is a **fixture smoke threshold**,
reported but not gating: a correctly placed walker may exceed it, and a smaller
origin mismatch may stay below it. The summary lists what stays unverified.

This is a fixture/assertion tool, not a second trainer. The GPU legs are run by
hand against it; see docs/stale/resume-seed-fix.implementation.md for the exact
commands and results. Nothing here touches campaign artifacts or the cluster.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

from scaldp.config import load_config  # noqa: E402
from scaldp.envs.curriculum_seed import (  # noqa: E402
    SEED_SCHEMA_VERSION,
    load_curriculum_seed,
    occupancy_assignments,
)

TASK = "Unitree-G1-Stairs"
GRID = [10, 20]
SOURCE_KIND = "resume_seed_fix_fixture"
FRESH_ITERATIONS = 2
RESUME_ITERATIONS = 18
EXPECTED_STARTUP_VERSION = "trudi-training-start/v2"
# Fixture smoke threshold, not a correctness invariant: spawn diagonal 0.707 m
# plus room for the 38-72-step first episodes this 16-env fixture produced
# (observed 0.069-1.188 m). A correct walker can exceed it; placement is the
# primary invariant.
FIRST_EP_DISTANCE_SMOKE_THRESHOLD_M = 2.0
ATOL = 1e-5
TWIST_COMMAND_WIDTH = 3  # G1 twist: (lin_vel_x, lin_vel_y, ang_vel_z)
UNVERIFIED = [
    "command values beyond the (num_envs, 3) shape, finiteness and init_velocity_prob == 0",
    "observation values beyond the contract dimensions",
    "sensor and history contents beyond the single measured history update",
    "physics history and realized startup randomizations (not restored by Fix A)",
    "first-episode displacement geometry (the audit supplies the curriculum distance only)",
]


def _root(root: Path) -> Path:
    # The caller's --root IS the fixture root (the plan's commands pass
    # /scratch/gpu-check and expect fresh/resumed beside the fixture files).
    return root


def _prepare(root: Path, num_envs: int) -> None:
    target = _root(root)
    for relative in ("tiny.yaml", "shared.yaml", "seed16.json"):
        if (target / relative).exists():
            raise SystemExit(f"prepare refuses to overwrite {target / relative}")
    for relative in ("fresh", "resumed"):
        if (target / relative).exists():
            raise SystemExit(
                f"prepare refuses to reuse an existing run dir {target / relative}"
            )

    # The campaign overlay lives under configs/campaigns/; the shared task default
    # stayed in configs/trudi/, so name it instead of relying on a sibling file.
    config = load_config(
        REPO_ROOT / "configs/campaigns/2026-09-06-base500m-smoke-stairs.yaml",
        REPO_ROOT / "configs/trudi/shared.yaml",
    )
    rollout = int(config["training"]["rollout_steps"])
    total = num_envs * rollout * RESUME_ITERATIONS
    config["training"].update(
        {
            "total_transitions": total,
            "checkpoint_interval_transitions": 1_000_000_000,
            "evaluation_interval_transitions": 1_000_000_000,
            "video_every_n_evaluations": 0,
            "epochs": 1,
            "minibatches": 1,
            # The restart branch cannot obscure the fixed iteration coverage.
            "critic_boundary_restart_threshold": 1.0,
        }
    )
    config["network"].update(
        {"actor_width": 64, "critic_width": 64, "auxiliary_feature_dim": 64}
    )
    config["monitor_current"]["enabled"] = False

    target.mkdir(parents=True, exist_ok=True)
    (target / "tiny.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    # The loader merges a sibling shared.yaml; an empty mapping keeps the
    # already-resolved config exactly as validated above.
    (target / "shared.yaml").write_text("{}\n", encoding="utf-8")
    reloaded = load_config(target / "tiny.yaml")
    if reloaded != config:
        raise SystemExit(
            "prepare: the written config does not round-trip through the loader"
        )

    occupancy = [[0] * GRID[1] for _ in range(GRID[0])]
    occupancy[0][:num_envs] = [1] * num_envs
    seed = {
        "schema_version": SEED_SCHEMA_VERSION,
        "task_id": TASK,
        "grid_shape": GRID,
        "source": {"kind": SOURCE_KIND},
        "occupancy": occupancy,
    }
    seed_path = target / "seed16.json"
    seed_path.write_text(json.dumps(seed, indent=1) + "\n", encoding="utf-8")
    loaded = load_curriculum_seed(seed_path)
    if loaded["task_id"] != TASK or loaded["grid_shape"] != GRID:
        raise SystemExit(
            "prepare: the seed file does not record the expected task and grid"
        )
    occupancy_assignments(loaded["occupancy"], num_envs)
    (target / "tmp").mkdir(exist_ok=True)
    (target / "cache").mkdir(exist_ok=True)
    print(
        f"prepared fixture under {target}: total_transitions={total}, num_envs={num_envs}"
    )


# -- strict readers: exact shape, finite numbers, no coercion ---------------------------


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _vector(value: Any, length: int) -> list[float] | None:
    if (
        not isinstance(value, list)
        or len(value) != length
        or not all(_is_number(item) for item in value)
    ):
        return None
    return [float(item) for item in value]


def _matrix(value: Any, rows: int, width: int) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) != rows:
        return None
    parsed = [_vector(row, width) for row in value]
    return None if any(row is None for row in parsed) else parsed  # type: ignore[return-value]


def _int_vector(value: Any, length: int) -> list[int] | None:
    if (
        not isinstance(value, list)
        or len(value) != length
        or not all(_is_int(item) for item in value)
    ):
        return None
    return list(value)


def _bound(value: Any) -> tuple[float, float] | None:
    pair = _vector(value, 2)
    if pair is None or pair[0] > pair[1]:
        return None
    return pair[0], pair[1]


def _grid(value: Any) -> list[list[list[float]]] | None:
    if (
        not isinstance(value, list)
        or not value
        or not isinstance(value[0], list)
        or not value[0]
    ):
        return None
    columns = len(value[0])
    parsed = [_matrix(row, columns, 3) for row in value]
    return None if any(row is None for row in parsed) else parsed  # type: ignore[return-value]


def _add(
    checks: dict[str, Any],
    name: str,
    ok: bool,
    detail: Any = "",
    *,
    gating: bool = True,
) -> None:
    checks[name] = {"pass": bool(ok), "gating": gating, "detail": detail}


def check_startup_record(
    start: Any,
    seed_levels: list[int],
    seed_types: list[int],
    num_envs: int,
    contract_dims: tuple[int, int],
) -> dict[str, Any]:
    """Gating checks over one ``training_start.json`` record. Pure; no file access."""
    checks: dict[str, Any] = {}
    if not isinstance(start, dict):
        _add(checks, "start_record_is_object", False, type(start).__name__)
        return checks
    _add(
        checks,
        "start_record_version_and_env_count",
        start.get("version") == EXPECTED_STARTUP_VERSION
        and start.get("num_envs") == num_envs,
        {"version": start.get("version"), "num_envs": start.get("num_envs")},
    )

    live_levels = _int_vector(start.get("live_levels"), num_envs)
    live_types = _int_vector(start.get("live_types"), num_envs)
    _add(
        checks,
        "b_live_assignment_equals_seed",
        live_levels == seed_levels and live_types == seed_types,
        {
            "live_levels": start.get("live_levels"),
            "live_types": start.get("live_types"),
        },
    )

    grid = _grid(start.get("terrain_origins"))
    live_origins = _matrix(start.get("live_env_origins"), num_envs, 3)
    origin_failures: list[Any] = []
    if (
        grid is None
        or live_origins is None
        or live_levels is None
        or live_types is None
    ):
        origin_failures.append(
            "terrain_origins, live_env_origins or live indices are missing, malformed or non-finite"
        )
    else:
        for env_id, (level, kind, origin) in enumerate(
            zip(live_levels, live_types, live_origins, strict=True)
        ):
            if not (0 <= level < len(grid) and 0 <= kind < len(grid[0])):
                origin_failures.append(
                    {
                        "env": env_id,
                        "reason": "index outside grid",
                        "cell": [level, kind],
                    }
                )
                continue
            expected = grid[level][kind]
            if any(abs(a - b) > ATOL for a, b in zip(origin, expected, strict=True)):
                origin_failures.append(
                    {"env": env_id, "origin": origin, "grid": expected}
                )
    _add(
        checks,
        "b_live_origins_match_terrain_grid",
        not origin_failures,
        origin_failures,
    )

    if grid is not None and live_levels is not None and live_types is not None:
        cells = sorted({(level, kind) for level, kind in zip(live_levels, live_types)})
        in_grid = all(
            0 <= level < len(grid) and 0 <= kind < len(grid[0]) for level, kind in cells
        )
        xy = (
            {tuple(grid[level][kind][:2]) for level, kind in cells}
            if in_grid
            else set()
        )
        _add(
            checks,
            "b_seeded_cells_have_distinct_grid_origins",
            in_grid and len(xy) == len(cells),
            {"cells": len(cells), "distinct_xy_origins": len(xy)},
        )
    else:
        _add(
            checks,
            "b_seeded_cells_have_distinct_grid_origins",
            False,
            "grid or live indices unusable",
        )

    pose = start.get("reset_base_pose_range")
    bounds = (
        {axis: _bound(pose.get(axis)) for axis in ("x", "y", "yaw")}
        if isinstance(pose, dict)
        else {}
    )
    positions = _matrix(start.get("post_reset_root_pos"), num_envs, 3)
    yaws = _vector(start.get("post_reset_root_yaw"), num_envs)
    spawn_failures: list[Any] = []
    if (
        positions is None
        or live_origins is None
        or bounds.get("x") is None
        or bounds.get("y") is None
    ):
        spawn_failures.append(
            "post_reset_root_pos, live_env_origins or the x/y pose range is missing, malformed or non-finite"
        )
    else:
        for env_id, (position, origin) in enumerate(
            zip(positions, live_origins, strict=True)
        ):
            for axis_index, axis in enumerate(("x", "y")):
                low, high = bounds[axis]  # type: ignore[misc]
                delta = position[axis_index] - origin[axis_index]
                if not (low - ATOL <= delta <= high + ATOL):
                    spawn_failures.append({"env": env_id, "axis": axis, "delta": delta})
    _add(checks, "a_roots_on_live_origins", not spawn_failures, spawn_failures)

    yaw_failures: list[Any] = []
    if yaws is None or bounds.get("yaw") is None:
        yaw_failures.append(
            "post_reset_root_yaw or the yaw pose range is missing, malformed or non-finite"
        )
    else:
        low, high = bounds["yaw"]  # type: ignore[misc]
        yaw_failures = [
            {"env": env_id, "yaw": yaw}
            for env_id, yaw in enumerate(yaws)
            if not (low - ATOL <= yaw <= high + ATOL)
        ]
    _add(checks, "a_yaws_inside_reset_base_range", not yaw_failures, yaw_failures)

    pre_positions = _matrix(start.get("pre_reset_root_pos"), num_envs, 3)
    pre_yaws = _vector(start.get("pre_reset_root_yaw"), num_envs)
    if positions is None or yaws is None or pre_positions is None or pre_yaws is None:
        _add(
            checks,
            "a_reset_event_replaced_root_state",
            False,
            "pre/post root arrays missing, malformed or non-finite",
        )
    else:
        unchanged = [
            env_id
            for env_id in range(num_envs)
            if pre_yaws[env_id] == yaws[env_id]
            and pre_positions[env_id] == positions[env_id]
        ]
        _add(
            checks,
            "a_reset_event_replaced_root_state",
            not unchanged,
            {"unchanged_envs": unchanged},
        )
        if (
            live_origins is not None
            and bounds.get("x") is not None
            and bounds.get("y") is not None
        ):
            # Informational: how many roots stood off their seeded tile before the
            # reset, i.e. what a label-only seed would have left misplaced.
            off_tile = [
                env_id
                for env_id in range(num_envs)
                if not all(
                    bounds[axis][0] - ATOL
                    <= pre_positions[env_id][index] - live_origins[env_id][index]
                    <= bounds[axis][1] + ATOL  # type: ignore[index]
                    for index, axis in enumerate(("x", "y"))
                )
            ]
            _add(
                checks,
                "info_pre_reset_roots_off_seeded_tile",
                True,
                {"count": len(off_tile), "env_ids": off_tile},
                gating=False,
            )

    measured = start.get("measured")
    measured = measured if isinstance(measured, dict) else {}
    wrapper_calls = measured.get("suppression_wrapper_invocations")
    _add(
        checks,
        "b_curriculum_suppression_measured",
        _is_int(wrapper_calls)
        and wrapper_calls >= 1
        and measured.get("assignment_changed_by_reset") is False,
        {
            "suppression_wrapper_invocations": wrapper_calls,
            "assignment_changed_by_reset": measured.get("assignment_changed_by_reset"),
        },
    )
    completion = {
        key: measured.get(key)
        for key in ("postprocess_calls", "history_updates", "episode_clock_max")
    }
    # Fix B (resumed legs): with randomized initial episode clocks the
    # measured post-reset clock max must equal the recorded draw's max, not
    # zero; the draw itself must sit inside [0, max_episode_length). Fix A
    # records (mode off/absent) keep the zero-clock contract.
    clocks_block = start.get("initial_episode_clocks")
    clocks_block = clocks_block if isinstance(clocks_block, dict) else {}
    clock_offsets = clocks_block.get("offsets")
    clock_horizon = clocks_block.get("max_episode_length")
    clocks_randomized = clocks_block.get("mode") == "randomized"
    offsets_are_ints = (
        isinstance(clock_offsets, list)
        and bool(clock_offsets)
        and all(_is_int(value) for value in clock_offsets)
    )
    horizon_valid = (
        isinstance(clock_horizon, int)
        and not isinstance(clock_horizon, bool)
        and clock_horizon > 0
    )
    if clocks_randomized and offsets_are_ints:
        clock_max_expected: int | None = max(clock_offsets)
    else:
        clock_max_expected = 0 if not clocks_randomized else None
    _add(
        checks,
        "b_completion_phase_measured",
        all(_is_int(value) for value in completion.values())
        and completion
        == {
            "postprocess_calls": 1,
            "history_updates": 1,
            "episode_clock_max": clock_max_expected,
        }
        and measured.get("root_state_replaced_envs") == num_envs,
        completion
        | {
            "root_state_replaced_envs": measured.get("root_state_replaced_envs"),
            "episode_clock_max_expected": clock_max_expected,
            "clock_mode": clocks_block.get("mode", "off"),
        },
    )
    if clocks_randomized:
        offsets_valid = (
            offsets_are_ints
            and horizon_valid
            and len(clock_offsets) == num_envs
            and all(0 <= value < clock_horizon for value in clock_offsets)
        )
        offset_min = min(clock_offsets) if offsets_are_ints else None
        offset_max = max(clock_offsets) if offsets_are_ints else None
        timeout_bins = (
            sorted({value // 128 for value in clock_offsets}) if offsets_valid else []
        )
        _add(
            checks,
            "b_initial_episode_clocks_drawn_within_horizon",
            offsets_valid,
            {
                "max_episode_length": clock_horizon,
                "num_offsets": len(clock_offsets)
                if isinstance(clock_offsets, list)
                else None,
                "min": offset_min,
                "max": offset_max,
            },
        )
        _add(
            checks,
            "b_initial_episode_clocks_have_required_stagger",
            offsets_valid
            and offset_min is not None
            and offset_max is not None
            and offset_max > offset_min
            and len(timeout_bins) >= 2,
            {
                "spread": offset_max - offset_min if offsets_are_ints else None,
                "timeout_bins_128_steps": timeout_bins,
            },
        )
    _add(
        checks,
        "b_normalizer_statistics_unchanged",
        measured.get("normalizer_state_unchanged") is True,
        measured.get("normalizer_state_unchanged"),
    )

    obs = start.get("obs_dims")
    obs = obs if isinstance(obs, dict) else {}
    _add(
        checks,
        "b_observation_dims_match_contract",
        (obs.get("actor"), obs.get("critic")) == tuple(contract_dims),
        {"obs_dims": obs, "contract": list(contract_dims)},
    )

    push = start.get("push_robot")
    push = push if isinstance(push, dict) else {}
    window = _bound(push.get("interval_range_s"))
    timer_min, timer_max = push.get("timer_min"), push.get("timer_max")
    _add(
        checks,
        "b_push_timer_inside_window",
        window is not None
        and _is_number(timer_min)
        and _is_number(timer_max)
        and window[0] - ATOL <= timer_min <= timer_max <= window[1] + ATOL,
        push,
    )

    command = start.get("command")
    command = command if isinstance(command, dict) else {}
    shape = command.get("shape")
    _add(
        checks,
        "b_command_state_shape_and_finite",
        command.get("init_velocity_prob") == 0.0
        and isinstance(shape, list)
        and all(_is_int(value) for value in shape)
        and shape == [num_envs, TWIST_COMMAND_WIDTH]
        and command.get("finite") is True,
        command,
    )
    return checks


def check_first_episodes(
    rows: Any, seed_levels: list[int], num_envs: int
) -> dict[str, Any]:
    """Audit checks over ``curriculum_audit.jsonl`` rows. Pure; no file access."""
    checks: dict[str, Any] = {}
    malformed: list[Any] = []
    valid: list[dict[str, Any]] = []
    if not isinstance(rows, list) or not rows:
        malformed.append("no audit rows")
        rows = []
    for index, row in enumerate(rows):
        problems = []
        if not isinstance(row, dict):
            malformed.append({"row": index, "problems": ["not an object"]})
            continue
        if not (_is_int(row.get("env_id")) and 0 <= row["env_id"] < num_envs):
            problems.append(f"env_id {row.get('env_id')!r} outside 0..{num_envs - 1}")
        if not (_is_number(row.get("distance")) and row["distance"] >= 0.0):
            problems.append(
                f"distance {row.get('distance')!r} is not a finite nonnegative number"
            )
        for key in ("row_before", "row_after", "episode_steps"):
            if not _is_int(row.get(key)):
                problems.append(f"{key} {row.get(key)!r} is not an integer")
        for key in ("move_up", "move_down", "replay_consistent"):
            if not isinstance(row.get(key), bool):
                problems.append(f"{key} {row.get(key)!r} is not a boolean")
        if problems:
            malformed.append({"row": index, "problems": problems})
        else:
            valid.append(row)
    _add(checks, "c_audit_rows_well_formed", not malformed, malformed[:20])

    firsts: dict[int, dict[str, Any]] = {}
    for row in valid:
        firsts.setdefault(int(row["env_id"]), row)
    missing = [env_id for env_id in range(num_envs) if env_id not in firsts]
    _add(
        checks,
        "c_every_env_has_a_first_episode",
        not missing,
        {"missing_env_ids": missing},
    )

    wrong_row = [
        {"env": env_id, "row_before": row["row_before"], "seeded": seed_levels[env_id]}
        for env_id, row in sorted(firsts.items())
        if row["row_before"] != seed_levels[env_id]
    ]
    _add(checks, "c_first_episode_evaluated_on_seeded_row", not wrong_row, wrong_row)

    over = [
        {
            "env": env_id,
            "distance": row["distance"],
            "episode_steps": row["episode_steps"],
        }
        for env_id, row in sorted(firsts.items())
        if row["distance"] > FIRST_EP_DISTANCE_SMOKE_THRESHOLD_M
    ]
    _add(
        checks,
        "smoke_first_episode_distance_under_threshold",
        not over,
        {
            "threshold_m": FIRST_EP_DISTANCE_SMOKE_THRESHOLD_M,
            "scope": "fixture smoke threshold, not gating; placement is the primary invariant",
            "over_threshold": over,
        },
        gating=False,
    )

    promoted = [
        env_id
        for env_id, row in sorted(firsts.items())
        if row["move_up"] or row["row_after"] > seed_levels[env_id]
    ]
    majority = max(2, num_envs // 2)
    _add(
        checks,
        "d_no_majority_promotion",
        len(promoted) < majority,
        {"promoted_env_ids": promoted, "majority_threshold": majority},
    )

    consistent = sum(1 for row in valid if row["replay_consistent"])
    _add(
        checks,
        "e_replay_consistency_covers_every_row",
        bool(valid) and not malformed and consistent == len(valid),
        {"rows": len(rows), "valid_rows": len(valid), "replay_consistent": consistent},
    )
    return checks


def summarize(checks: dict[str, Any]) -> dict[str, Any]:
    gating = [entry for entry in checks.values() if entry.get("gating", True)]
    return {
        "all_pass": bool(gating) and all(entry["pass"] for entry in gating),
        "gating_checks": len(gating),
        "non_gating_checks": len(checks) - len(gating),
        "checks": checks,
        "unverified": UNVERIFIED,
    }


def _load_jsonl(path: Path) -> list[Any]:
    rows: list[Any] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _checkpoint_counts(path: Path) -> tuple[int, int]:
    import torch  # noqa: PLC0415 - CPU only, never initialises CUDA

    payload = torch.load(path, map_location="cpu", weights_only=False)
    return int(payload["iteration"]), int(payload["global_transitions"])


def _verify(root: Path, num_envs: int) -> int:
    target = _root(root)
    checks: dict[str, Any] = {}
    config = load_config(target / "tiny.yaml")
    rollout = int(config["training"]["rollout_steps"])
    contract = config["contract"]
    contract_dims = (
        int(contract["actor_observation_dim"]),
        int(contract["critic_observation_dim"]),
    )
    per_iteration = num_envs * rollout

    for leg, iterations in (
        ("fresh", FRESH_ITERATIONS),
        ("resumed", RESUME_ITERATIONS),
    ):
        final = target / leg / "model_final.pt"
        _add(checks, f"{leg}_artifact_is_model_final", final.is_file(), str(final))
        if final.is_file():
            iteration, transitions = _checkpoint_counts(final)
            _add(
                checks,
                f"{leg}_counters",
                iteration == iterations and transitions == per_iteration * iterations,
                {"iteration": iteration, "transitions": transitions},
            )

    seed = load_curriculum_seed(target / "seed16.json")
    levels, types = occupancy_assignments(seed["occupancy"], num_envs)

    start_path = target / "resumed" / "training_start.json"
    _add(checks, "training_start_json_exists", start_path.is_file(), str(start_path))
    if start_path.is_file():
        start = json.loads(start_path.read_text(encoding="utf-8"))
        checks.update(
            check_startup_record(start, levels, types, num_envs, contract_dims)
        )

    audit_path = target / "resumed" / "curriculum_audit.jsonl"
    _add(checks, "curriculum_audit_jsonl_exists", audit_path.is_file(), str(audit_path))
    if audit_path.is_file():
        checks.update(check_first_episodes(_load_jsonl(audit_path), levels, num_envs))

    # (f) no clip, evaluation or monitor artifact on either leg.
    media_failures = []
    for leg in ("fresh", "resumed"):
        leg_dir = target / leg
        for pattern in (
            "videos/clip_*.mp4",
            "evaluation_*.json",
            "monitor_current*.json",
        ):
            hits = sorted(leg_dir.glob(pattern))
            if hits:
                media_failures.append(
                    {"leg": leg, "pattern": pattern, "hits": [str(h) for h in hits]}
                )
    _add(
        checks, "f_no_media_or_evaluation_artifacts", not media_failures, media_failures
    )

    summary = _finish(root, checks)
    return 0 if summary["all_pass"] else 1


def _finish(root: Path, checks: dict[str, Any]) -> dict[str, Any]:
    summary = summarize(checks)
    out = _root(root) / "verification.json"
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for name, entry in checks.items():
        label = (
            ("PASS" if entry["pass"] else "FAIL")
            if entry["gating"]
            else ("info" if entry["pass"] else "WARN")
        )
        print(f"[{label}] {name}: {entry['detail']}")
    print(f"verification written to {out}; all_pass={summary['all_pass']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "verify"):
        child = sub.add_parser(name)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--num-envs", type=int, default=16)
    args = parser.parse_args()
    if args.command == "prepare":
        _prepare(args.root, args.num_envs)
    else:
        raise SystemExit(_verify(args.root, args.num_envs))


if __name__ == "__main__":
    main()
