"""Scope: media.video; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.


"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from scaldp.envs.mjlab import _pin_terrain_tiles

# Sidecar schemas a reader must accept: v1 is every clip recorded before the
# logging policy landed, v2 adds the condition/sampler/disturbance/band/run-id
# declarations (docs/stale/logging-policy-draft-2026-09-06.md §5). Writers emit v2.
TRAINING_CURRENT_SIDECAR_SCHEMA_V2 = "trudi-training-current-clip/v2"
TRAINING_CURRENT_SIDECAR_SCHEMAS = (
    "trudi-training-current-clip/v1",
    TRAINING_CURRENT_SIDECAR_SCHEMA_V2,
)


_DEPLOYMENT_FONT: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "11001", "10101", "10011", "10011", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "00110", "00110", "00000", "00110", "00110", "00000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00110", "00100"),
}


def _burn_deployment_label(frame: Any, lines: tuple[str, ...]) -> Any:
    """Draw a readable training-current label without changing frame dimensions.

    The metadata stays in the upper-left corner, while the state gets its own badge in
    the opposite corner.  That keeps the robot visible and makes the state legible in
    the 960x540 clips used for review.
    """
    import numpy as np

    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise RuntimeError(f"recorded frame is not RGB: shape {array.shape}")
    height, width = array.shape[:2]
    scale = 2 if width >= 600 else 1
    padding = 10 if scale == 2 else 6
    line_height = 7 * scale + 4
    status = next(
        (
            line[7:].strip().upper()
            for line in lines
            if line.lower().startswith("status ")
        ),
        None,
    )
    metadata_lines = tuple(
        line for line in lines if not line.lower().startswith("status ")
    )
    if not metadata_lines:
        metadata_lines = lines
    panel_width = min(
        width - 12,
        max(180, max(len(line) for line in metadata_lines) * 6 * scale + padding * 2),
    )
    panel_height = line_height * len(metadata_lines) + padding * 2
    if width < 12 or height < panel_height + 12:
        raise RuntimeError(
            "frame is too small for the deployment terrain contract label"
        )

    def fill_box(
        x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], opacity: float
    ) -> None:
        clipped_x0, clipped_y0 = max(0, x0), max(0, y0)
        clipped_x1, clipped_y1 = min(width, x1), min(height, y1)
        if clipped_x0 >= clipped_x1 or clipped_y0 >= clipped_y1:
            return
        region = array[clipped_y0:clipped_y1, clipped_x0:clipped_x1].astype(np.float32)
        array[clipped_y0:clipped_y1, clipped_x0:clipped_x1] = (
            region * (1.0 - opacity) + np.asarray(color, dtype=np.float32) * opacity
        ).astype(np.uint8)

    def draw_text(
        text: str, x: int, y0: int, text_scale: int, color: np.ndarray
    ) -> None:
        x_cursor = x
        for character in text.upper():
            glyph = _DEPLOYMENT_FONT.get(character, ("00000",) * 7)
            for y, row in enumerate(glyph):
                for x_offset, pixel in enumerate(row):
                    if pixel == "1":
                        y_start = y0 + y * text_scale
                        x_start = x_cursor + x_offset * text_scale
                        y_end = min(height, y_start + text_scale)
                        x_end = min(width, x_start + text_scale)
                        if y_start < height and x_start < width:
                            array[y_start:y_end, x_start:x_end] = color
            x_cursor += 6 * text_scale

    panel_x, panel_y = 12, 12
    fill_box(
        panel_x,
        panel_y,
        panel_x + panel_width,
        panel_y + panel_height,
        (8, 16, 24),
        0.78,
    )
    # A warm edge separates the factual context from the simulation behind it.
    array[
        panel_y : panel_y + min(3, height), panel_x : min(width, panel_x + panel_width)
    ] = (225, 180, 92)
    white = np.array([245, 241, 225], dtype=np.uint8)
    for line_index, line in enumerate(metadata_lines):
        draw_text(
            line,
            panel_x + padding,
            panel_y + padding + line_index * line_height,
            scale,
            white,
        )

    if status is not None:
        status_colors = {
            "RUN": (54, 211, 153),
            "FALL": (255, 99, 91),
            "RESET": (255, 190, 74),
            "TIMEOUT": (184, 141, 255),
            "TERMINATED": (176, 190, 204),
        }
        accent = next(
            (color for name, color in status_colors.items() if status.startswith(name)),
            (245, 241, 225),
        )
        status_scale = 3 if width >= 600 else 1
        status_padding = 12 if status_scale == 3 else 6
        badge_width = len(f"status {status}") * 6 * status_scale + status_padding * 2
        badge_height = 7 * status_scale + status_padding * 2
        badge_x = max(6, width - badge_width - 18)
        badge_y = 12
        fill_box(badge_x, badge_y, width - 6, badge_y + badge_height, (8, 16, 24), 0.86)
        border = np.asarray(accent, dtype=np.uint8)
        border_width = min(3, width - badge_x)
        array[badge_y : min(height, badge_y + border_width), badge_x : width - 6] = (
            border
        )
        array[
            max(0, badge_y + badge_height - border_width) : badge_y + badge_height,
            badge_x : width - 6,
        ] = border
        draw_text(
            f"status {status}",
            badge_x + status_padding,
            badge_y + status_padding,
            status_scale,
            white,
        )
    return array


def training_current_clip_label(
    task_id: str,
    row: int,
    column: int,
    transition: int,
    *,
    episode: int | None = None,
    status: str | None = None,
) -> tuple[str, ...]:
    """Return the grounded overlay burned into a training-current clip.

    The four-argument form is retained for readers of older sidecars.  Recording uses
    the extended form so a frame after an automatic reset cannot be mistaken for the
    episode that ended on the preceding step.
    """
    if transition < 0:
        raise ValueError("training-current clip transition must be non-negative")
    if (episode is None) != (status is None):
        raise ValueError("episode and status must be supplied together")
    family = str(task_id).removeprefix("Unitree-G1-")
    family = family.replace("RandomRough", "Random Rough").replace("-", " ").title()
    label = (
        f"{family} | training-current clip",
        f"selected row {row} | terrain column {column}",
        "recording curriculum frozen",
        f"training transition {transition:,}",
    )
    if episode is None:
        return label
    if int(episode) < 1:
        raise ValueError("training-current clip episode must be positive")
    normalized_status = str(status).upper()
    if not normalized_status:
        raise ValueError("training-current clip status must not be empty")
    return label + (f"episode {int(episode)}", f"status {normalized_status}")


def resolved_disturbance_manifest(env: Any) -> dict[str, Any] | None:
    """Read the resolved event-term manifest off a built recording environment.

    Each term is name → enabled with its trigger mode, and interval terms carry
    ``interval_range_s`` -- push_robot must appear with its ~5 s range. mjlab has no
    per-term enable flag: a disabled term is popped from the resolved dict, so the
    manifest records exactly the terms the clip ran under. None when the environment
    exposes no config (test doubles), never a fabricated entry.
    """
    cfg = getattr(getattr(env, "env", env), "cfg", None)
    events = getattr(cfg, "events", None)
    if not events:
        return None
    manifest: dict[str, Any] = {}
    for name, term in events.items():
        entry: dict[str, Any] = {
            "enabled": True,
            "mode": str(getattr(term, "mode", "")),
        }
        interval = getattr(term, "interval_range_s", None)
        if interval is not None:
            entry["interval_range_s"] = [float(interval[0]), float(interval[1])]
        manifest[str(name)] = entry
    return manifest


def resolved_difficulty_band(
    env: Any, row: int, *, rows: int = 10
) -> list[float] | None:
    """Map the selected grid row to its band inside the resolved difficulty range.

    Row alone is not difficulty: the band is [row/rows, (row+1)/rows) scaled into the
    generator's resolved range, so a pinned or narrowed range reports honestly. None
    when the environment exposes no generator range.
    """
    cfg = getattr(getattr(env, "env", env), "cfg", None)
    terrain = getattr(getattr(cfg, "scene", None), "terrain", None)
    generator = getattr(terrain, "terrain_generator", None)
    raw_range = getattr(generator, "difficulty_range", None)
    if raw_range is None:
        return None
    low, high = (float(value) for value in raw_range)
    width = (high - low) / rows
    return [low + row * width, low + (row + 1) * width]


def build_training_current_sidecar(
    *,
    task_id: str,
    transition: int,
    selected: dict[str, Any],
    snapshot: dict[str, Any],
    output: Path,
    episode_count: int = 1,
    termination_events: list[dict[str, Any]] | None = None,
    visible_overlay_fields: dict[str, Any] | None = None,
    overlay_labels: list[list[str]] | None = None,
    sampler: str | None = None,
    disturbances: dict[str, Any] | None = None,
    difficulty_band: list[float] | None = None,
    wandb_run_id: str | None = None,
) -> dict[str, Any]:
    """Build the versioned sidecar for a recreated training-condition clip.

    ``snapshot`` still records the live population used for selection, but the clip is
    rendered by a separate environment.  Keeping that distinction explicit prevents
    the media from being read as a literal continuation of the training simulator.

    The v2 fields (logging policy 2026-09-06 §5) declare what v1 left implicit: the
    recording sampler, the resolved disturbance set, the selected row's difficulty
    band, and the wandb run the clip belongs to. ``record_deployment_clip`` fills them
    from the resolved recording environment; direct callers that cannot resolve them
    leave None rather than guess.
    """
    row, column = int(selected["row"]), int(selected["column"])
    occupancy = snapshot["occupancy"]
    if (
        not isinstance(occupancy, list)
        or len(occupancy) != 10
        or any(
            not isinstance(values, list) or len(values) != 20 for values in occupancy
        )
        or not 0 <= row < 10
        or not 0 <= column < 20
    ):
        raise ValueError(
            "training-current sidecar requires a 10x20 occupancy and valid selection"
        )
    live_count = int(occupancy[row][column])
    if live_count <= 0 or live_count != int(selected["live_count"]):
        raise ValueError(
            "training-current sidecar selection is not occupied in the live snapshot"
        )
    source = snapshot["source"]
    num_envs = int(source["num_envs"])
    if num_envs <= 0:
        raise ValueError("training-current sidecar source population must be positive")
    if int(episode_count) < 1:
        raise ValueError("training-current clip episode count must be positive")
    events = list(termination_events or [])
    fields = dict(visible_overlay_fields or {})
    fields.setdefault("transition", int(transition))
    fields.setdefault("training_transition", int(transition))
    fields.setdefault("row", row)
    fields.setdefault("selected_row", row)
    fields.setdefault("column", column)
    fields.setdefault("terrain_column", column)
    fields.setdefault("episode", "numbered per auto-reset")
    fields.setdefault("status", "RUN, FALL, RESET, TIMEOUT, or TERMINATED")
    labels = overlay_labels or [
        list(training_current_clip_label(task_id, row, column, transition))
    ]
    return {
        "schema_version": TRAINING_CURRENT_SIDECAR_SCHEMA_V2,
        "task_id": task_id,
        "transition": int(transition),
        "role": "training-current",
        "condition": "training-current",
        "sampler": sampler,
        "disturbances": disturbances,
        "difficulty_band": difficulty_band,
        "wandb_run_id": wandb_run_id,
        "selected_terrain": {"row": row, "column": column},
        "source_occupancy": occupancy,
        "source_row_fractions": [count / num_envs for count in selected["row_counts"]],
        "source_column_fractions_in_selected_row": [
            count / selected["row_count"] for count in selected["column_counts"]
        ],
        "selection_rule": selected["rule"],
        "tie_break": selected["tie_break"],
        "live_count_selected_pair": int(selected["live_count"]),
        "curriculum_updates_disabled": True,
        "curriculum_updates_disabled_only_in_recording_env": True,
        "selected_pair_occupied_in_live_snapshot": int(selected["live_count"]) > 0,
        "terrain_source": "recreated_training_condition",
        "terrain_is_training_current": True,
        "terrain_is_literal_live_simulator_state": False,
        "recording_environment_is_separate": True,
        "training_snapshot": snapshot["source"],
        "clip_path": str(output),
        "on_frame_label": list(
            training_current_clip_label(task_id, row, column, transition)
        ),
        "episode_count": int(episode_count),
        "termination_events": events,
        "visible_overlay_fields": fields,
        "overlay_labels": labels,
        "terrain_contract_statement": (
            "This clip recreates the selected training condition in a separate recording "
            "environment; it is not literal live simulator state. The selected terrain pair "
            "was occupied in the live training snapshot, and curriculum updates are disabled "
            "only in the recording environment."
        ),
    }


def _patch_large_renderer() -> None:
    """Raise the offscreen renderer geom budget; terrain scenes exceed the default."""
    import mujoco

    if getattr(mujoco.Renderer, "_trudi_large", False):
        return
    base_renderer = mujoco.Renderer

    class LargeRenderer(base_renderer):
        _trudi_large = True

        def __init__(self, model, height=240, width=320, max_geom=300_000, **kwargs):
            super().__init__(model, height, width, max_geom, **kwargs)

    mujoco.Renderer = LargeRenderer


def _first_bool(value: Any) -> bool | None:
    """Read a scalar or one-environment boolean without assuming torch is the source."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        return bool(value.detach().reshape(-1)[0].item())
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            return bool(value.reshape(-1)[0])
    except ImportError:
        pass
    if isinstance(value, (list, tuple)):
        return _first_bool(value[0]) if value else None
    if isinstance(value, (bool, int, float)):
        return bool(value)
    return None


def _available_fall_flag(info: Any, env: Any) -> bool:
    """Consume a fall flag when the environment exposes one before/with its reset."""
    candidates: list[Any] = []
    if isinstance(info, dict):

        def collect(values: dict[str, Any]) -> None:
            for key, value in values.items():
                normalized = str(key).lower()
                if normalized in {"fell_over", "fall", "fallen", "is_fall"} or (
                    "fall" in normalized and "rate" not in normalized
                ):
                    candidates.append(value)
                elif isinstance(value, dict):
                    collect(value)

        collect(info)
    for candidate in candidates:
        flag = _first_bool(candidate)
        if flag is not None:
            return flag

    # This is a compatibility fallback for adapters whose step info does not carry
    # extras.  The E3 snapshot path above is preferred because it is captured before
    # mjlab resets the terminated environment.
    underlying = getattr(env, "env", env)
    manager = getattr(underlying, "termination_manager", None)
    get_term = getattr(manager, "get_term", None)
    if get_term is not None:
        try:
            flag = _first_bool(get_term("fell_over"))
        except (KeyError, RuntimeError, AttributeError):
            flag = None
        if flag is not None:
            return flag
    return False


def _training_step_status(terminated: bool, truncated: bool, fell_over: bool) -> str:
    if fell_over:
        return "FALL"
    if truncated:
        return "TIMEOUT"
    if terminated:
        return "TERMINATED"
    return "RUN"


def _render_rgb(env: Any, np: Any) -> Any:
    frame = env.env.render()
    if frame is None:
        raise RuntimeError("environment returned no RGB frame")
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise RuntimeError(f"recorded frame is not RGB: shape {array.shape}")
    return array.astype(np.uint8)


@torch.no_grad()
def record_deployment_clip(
    trainer: Any,
    config: dict[str, Any],
    device: torch.device | str,
    output: Path,
    *,
    seconds: float = 10.0,
    fps: int = 30,
    width: int = 960,
    height: int = 540,
    curriculum: bool | None = None,
    difficulty: float | None = 0.8,
    expected_contract: tuple[int, int, int] | None = None,
    expected_step_dt: float | None = None,
    fix_terrain: bool = True,
    training_transition: int | None = None,
    source_snapshot: dict[str, Any] | None = None,
    selected_terrain: dict[str, Any] | None = None,
    wandb_run_id: str | None = None,
    perturbed: bool = False,
    configure_visual: Callable[[Any], dict[str, Any] | None] | None = None,
    burn_label: bool = True,
) -> Path:
    """Record one single-environment clip with the deployment sampler and seed.

    The standard runner supplies a live occupancy snapshot and an occupied terrain
    pair. This function recreates that exact pair in a separate recording environment
    whose curriculum updates are frozen. Calling without those fields retains the old
    fixed-difficulty behavior only as an explicit deployment diagnostic.

    ``expected_contract`` and ``expected_step_dt`` follow the P9 pattern: None
    resolves the task's registry row in ``build_mjlab_env``, so every caller that
    predates the parameter builds the identical environment it always did, and a
    task that declares a different contract is honoured instead of tripping the
    assertion.
    ``fix_terrain`` decides the terrain handling when the caller passes no explicit
    ``curriculum``: True pins the family at ``difficulty`` (only valid for a task
    with a procedural generator), False leaves the task's own configuration, which is
    what flat tasks such as Ant-Flat need.
    ``configure_visual`` installs caller-owned presentation on the recording
    environment and returns any media sidecar facts.
    ``burn_label=False`` leaves RGB frames unmarked while retaining episode events.
    """
    current = source_snapshot is not None or selected_terrain is not None
    if current and (
        source_snapshot is None
        or selected_terrain is None
        or training_transition is None
    ):
        raise RuntimeError(
            "training-current clip requires snapshot, selection, and transition"
        )
    # Depth tasks record training-current clips too (H-E68 smoke 7554284): the
    # adapter hands this loop the packed schema-2 actor row, as in training, and
    # the camera sensor renders beside the RGB viewer as in the H-E77 PPO clips.
    import imageio.v2 as imageio
    import numpy as np

    from scaldp.envs.mjlab import build_mjlab_env

    _patch_large_renderer()
    sampler = "ode"
    # shared.yaml sets deployment_seed for the G1 campaign configs; the repro runner
    # configs never trace it. Fall back to 0 like policy_adapters.py does.
    seed = int(config.get("diffusion", {}).get("deployment_seed", 0))
    if curriculum is None:
        curriculum = False if fix_terrain else None
    build_kwargs: dict[str, Any] = {}
    if expected_contract is not None:
        build_kwargs["expected_contract"] = expected_contract
    if expected_step_dt is not None:
        build_kwargs["expected_step_dt"] = expected_step_dt
    if current:
        assert source_snapshot is not None and selected_terrain is not None
        assert training_transition is not None
        build_kwargs.update(
            {
                "monitor_current": True,
                "capture_twist_snapshot": True,
                "terrain_rows": [selected_terrain["row"]],
                "terrain_columns": [selected_terrain["column"]],
            }
        )
        environment_kwargs = {"curriculum": True, "difficulty": None}
    else:
        # Keep the old fixed-difficulty diagnostic call unchanged when no live
        # occupancy was supplied. In particular, do not make it depend on a
        # training transition or emit current-curriculum metadata.
        environment_kwargs = {
            "curriculum": curriculum,
            "difficulty": difficulty if curriculum is False else None,
        }
    build_kwargs["configure_env_cfg"] = (
        None if perturbed else apply_clean_clip_disturbances
    )
    mixed_depth = (
        config.get("task_id") == "Unitree-Go2-Rough-G1Cmd-Depth"
        and "families" in config.get("terrain", {})
    )
    if mixed_depth:
        from scaldp.envs.builders import build_mixed_run_env

        env = build_mixed_run_env(
            config,
            1,
            str(device),
            seed,
            terrain_levels_curriculum=False,
            capture_twist_snapshot=current,
            render_mode="rgb_array",
            viewer_size=(width, height),
            configure_env_cfg=build_kwargs["configure_env_cfg"],
        )
    else:
        env = build_mjlab_env(
            config["task_id"],
            1,
            str(device),
            seed,
            render_mode="rgb_array",
            viewer_size=(width, height),
            **environment_kwargs,
            **build_kwargs,
            trudi_config=config,
        )
    current_selected = selected_terrain or {}
    current_snapshot = source_snapshot or {}
    generator = torch.Generator(device=device).manual_seed(seed)
    transition = int(training_transition) if training_transition is not None else 0
    depth_visual = None
    try:
        if configure_visual is not None:
            depth_visual = configure_visual(env)
        if current and mixed_depth:
            # Keep the run's seeded column geometry and freeze curriculum updates;
            # assign its occupied tile before the first recording reset.
            _pin_terrain_tiles(
                env.env, [current_selected["row"]], [current_selected["column"]]
            )
        actor_raw, _ = env.reset()
        window_predictor = None
        if getattr(trainer, "window_layout", None) is not None:
            from scaldp.inference.window import WindowEvalPredictor
            from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM

            window_predictor = WindowEvalPredictor(
                trainer.actor,
                trainer.actor_normalizer,
                trainer.window_layout,
                sampler=sampler,
            )

        def advance(observation):
            if window_predictor is None:
                action = trainer.actor.sample(
                    trainer.actor_normalizer(observation),
                    sampler=sampler,
                    generator=generator,
                )
            else:
                action = window_predictor(
                    {
                        "actor": observation[:, :PROPRIO_DIM],
                        "camera": observation[:, PROPRIO_DIM:].reshape(
                            -1, *CAMERA_SHAPE
                        ),
                    },
                    generator=generator,
                )
            result = env.step(action)
            if window_predictor is not None:
                ended = (result[3] | result[4]).nonzero(as_tuple=False).flatten()
                if ended.numel():
                    window_predictor.reset(ended)
            return result

        step_dt = float(env.env.step_dt)
        steps = max(1, round(seconds / step_dt))
        stride = max(1, round((1.0 / step_dt) / fps))
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = 0
        episode_count = 1
        termination_events: list[dict[str, Any]] = []
        overlay_labels: list[list[str]] = []
        with imageio.get_writer(output, fps=fps, macro_block_size=1) as writer:
            if current:
                row, column = (
                    int(current_selected["row"]),
                    int(current_selected["column"]),
                )

                def append_frame(frame, status):
                    if not burn_label:
                        writer.append_data(frame)
                        return []
                    label = list(training_current_clip_label(
                        config["task_id"], row, column, transition,
                        episode=episode_count, status=status,
                    ))
                    writer.append_data(_burn_deployment_label(frame, label))
                    overlay_labels.append(label)
                    return label

                for step in range(steps):
                    # Render before stepping.  mjlab returns an already-reset
                    # observation after a done step, so rendering only afterwards
                    # would label a new episode as the one that just fell.
                    pre_step_frame = _render_rgb(env, np)
                    actor_raw, _, _, terminated, truncated, info = advance(actor_raw)
                    terminated_flag = bool(_first_bool(terminated))
                    truncated_flag = bool(_first_bool(truncated))
                    fell_over = _available_fall_flag(info, env)
                    done = terminated_flag or truncated_flag or fell_over
                    if done:
                        status = _training_step_status(
                            terminated_flag, truncated_flag, fell_over
                        )
                        # This frame was rendered before the action.  It must not claim
                        # that the visible pose is already fallen; the event happened
                        # after this frame when the action was applied.
                        terminal_label = append_frame(pre_step_frame, f"{status} AFTER ACTION")
                        frames += 1
                        event = (
                            "fall"
                            if fell_over
                            else ("timeout" if truncated_flag else "terminated")
                        )
                        termination_events.append(
                            {
                                "event": event,
                                "kind": event,
                                "episode": episode_count,
                                "step": step + 1,
                                "transition": transition,
                                "terminated": terminated_flag,
                                "truncated": truncated_flag,
                                "fell_over": fell_over,
                                "status": status,
                                "overlay": list(terminal_label),
                            }
                        )

                        # The observation returned by env.step is the first state of
                        # the next automatically reset episode.  Number it before
                        # burning RESET, never with the episode that just ended.
                        episode_count += 1
                        reset_label = append_frame(_render_rgb(env, np), "RESET")
                        frames += 1
                        termination_events.append(
                            {
                                "event": "reset",
                                "kind": "reset",
                                "episode": episode_count,
                                "step": step + 1,
                                "transition": transition,
                                "terminated": False,
                                "truncated": False,
                                "fell_over": False,
                                "status": "RESET",
                                "overlay": list(reset_label),
                            }
                        )
                    elif step % stride == 0:
                        append_frame(pre_step_frame, "RUN")
                        frames += 1
            else:
                # Explicit legacy diagnostic clips retain their old frame timing and
                # unburned media contract.
                for step in range(steps):
                    actor_raw, _, _, _, _, _ = advance(actor_raw)
                    if step % stride:
                        continue
                    writer.append_data(_render_rgb(env, np))
                    frames += 1
        if frames == 0:
            raise RuntimeError("no frames were recorded")
    finally:
        env.close()
    if current:
        sidecar = output.with_suffix(".metadata.json")
        sidecar_payload = build_training_current_sidecar(
            task_id=config.get("task_id"),
            transition=transition,
            selected=current_selected,
            snapshot=current_snapshot,
            output=output,
            episode_count=episode_count,
            termination_events=termination_events,
            visible_overlay_fields={
                "transition": transition,
                "row": int(current_selected["row"]),
                "column": int(current_selected["column"]),
                "episodes": sorted(
                    {label[4] for label in overlay_labels if len(label) > 4}
                ),
                "statuses": sorted(
                    {label[5] for label in overlay_labels if len(label) > 5}
                ),
            },
            overlay_labels=overlay_labels,
            sampler=sampler,
            disturbances=resolved_disturbance_manifest(env),
            difficulty_band=resolved_difficulty_band(env, int(current_selected["row"])),
            wandb_run_id=wandb_run_id,
        )
        sidecar_payload["variant"] = "perturbed" if perturbed else "clean"
        sidecar_payload["media_key"] = (
            "media/clip_perturbed" if perturbed else "media/clip"
        )
        sidecar_payload["removed_disturbances"] = (
            [] if perturbed else list(ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES)
        )
        if not burn_label:
            sidecar_payload.update(
                label_mode="none", on_frame_label=[], overlay_labels=[], visible_overlay_fields={}
            )
        if depth_visual is not None:
            sidecar_payload.update(depth_visual)
        sidecar.write_text(
            json.dumps(sidecar_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return output


def qualitative_clip_filename(
    task_id: str,
    profile: str,
    row: int,
    column: int,
    policy_seed: int,
    checkpoint_identity: str = "unknown",
) -> str:
    """Collision-resistant local filename for one explicit qualitative tile."""
    task = task_id.removeprefix("Unitree-G1-").lower().replace("-", "_")
    profile_tag = profile.removesuffix("-qualitative").replace("-", "_")
    checkpoint_tag = "".join(
        character for character in str(checkpoint_identity) if character.isalnum()
    )[:16]
    return f"{profile_tag}-{task}-r{row}-c{column}-s{policy_seed}-ckpt{checkpoint_tag or 'unknown'}.mp4"


def qualitative_termination_record(terminated: bool, truncated: bool) -> dict[str, Any]:
    if terminated or truncated:
        return {
            "kind": "terminated" if terminated else "truncated",
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
    return {"kind": "clip_limit", "terminated": False, "truncated": False}


def build_qualitative_sidecar(
    profile_spec: dict[str, Any],
    terrain_identity: dict[str, Any],
    *,
    row: int,
    column: int,
    environment_seed: int,
    policy_seed: int,
    episode_length: int,
    termination: dict[str, Any],
    output: Path,
    media_key: str | None,
    checkpoint_identity: str = "unknown",
) -> dict[str, Any]:
    command = profile_spec["command"]
    return {
        "schema_version": "trudi-qualitative-media/v1",
        "evidence_role": "qualitative_only",
        "profile": profile_spec["profile"],
        "task_id": profile_spec["task_id"],
        "row": row,
        "column": column,
        "resolved_terrain": terrain_identity,
        "command": command,
        "seeds": {"environment": environment_seed, "policy": policy_seed},
        "checkpoint_identity": checkpoint_identity,
        "checkpoint_sha256": checkpoint_identity,
        "observation_mode": profile_spec["observation_mode"],
        "removed_disturbances": profile_spec["removed_disturbances"],
        "retained_disturbances": profile_spec["retained_disturbances"],
        "episode_length": episode_length,
        "termination": termination,
        "media_key": media_key,
        "clip_path": str(output),
    }


@torch.no_grad()
def record_qualitative_clip(
    trainer: Any,
    config: dict[str, Any],
    device: torch.device | str,
    output: Path,
    *,
    profile: str,
    row: int,
    column: int,
    command: tuple[float, float, float] = (0.5, 0.0, 0.0),
    environment_seed: int | None = None,
    seconds: float = 10.0,
    fps: int = 30,
    width: int = 960,
    height: int = 540,
    checkpoint_identity: str = "unknown",
) -> dict[str, Any]:
    """Record one explicit clean/stress tile and write its qualitative-only sidecar."""
    import imageio.v2 as imageio
    import numpy as np

    from scaldp.envs.mjlab import build_mjlab_env

    if config.get(
        "task_id"
    ) == "Unitree-Go2-Rough-G1Cmd-Depth" and "families" in config.get("terrain", {}):
        raise ValueError(
            "tile-specific qualitative clips are unsupported for explicit mixed depth recipes"
        )

    _patch_large_renderer()
    checkpoint_identity = str(
        checkpoint_identity
        if checkpoint_identity != "unknown"
        else config.get(
            "checkpoint_sha256", config.get("checkpoint_identity", "unknown")
        )
    )
    policy_seed = int(config["diffusion"]["deployment_seed"])
    env_seed = int(
        config["evaluation"]["terrain_seed"]
        if environment_seed is None
        else environment_seed
    )
    env = build_mjlab_env(
        config["task_id"],
        1,
        str(device),
        env_seed,
        render_mode="rgb_array",
        viewer_size=(width, height),
        qualitative_profile=profile,
        terrain_row=row,
        terrain_column=column,
        qualitative_command=command,
        trudi_config=config,
    )
    generator = torch.Generator(device=device).manual_seed(policy_seed)
    episode_length = 0
    termination: dict[str, Any] = qualitative_termination_record(False, False)
    try:
        actor_raw, _ = env.reset()
        command_term = env.env.command_manager.get_term("twist")
        command_term.command[:] = torch.tensor(command, device=env.device).view(1, 3)
        step_dt = float(env.env.step_dt)
        steps = max(1, round(seconds / step_dt))
        stride = max(1, round((1.0 / step_dt) / fps))
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = 0
        with imageio.get_writer(output, fps=fps, macro_block_size=1) as writer:
            frame = env.env.render()
            if frame is None:
                raise RuntimeError("environment returned no RGB frame")
            array = np.asarray(frame)
            if array.ndim != 3 or array.shape[2] != 3:
                raise RuntimeError(f"recorded frame is not RGB: shape {array.shape}")
            writer.append_data(array.astype(np.uint8))
            frames += 1
            for step in range(steps):
                action = trainer.actor.sample(
                    trainer.actor_normalizer(actor_raw),
                    sampler=config["diffusion"]["deployment_sampler"],
                    generator=generator,
                )
                actor_raw, _, _, terminated, truncated, _ = env.step(action)
                episode_length = step + 1
                done = bool((terminated | truncated).any())
                if (
                    should_render_qualitative_frame(done, False)
                    and (step + 1) % stride == 0
                ):
                    frame = env.env.render()
                    if frame is None:
                        raise RuntimeError("environment returned no RGB frame")
                    array = np.asarray(frame)
                    if array.ndim != 3 or array.shape[2] != 3:
                        raise RuntimeError(
                            f"recorded frame is not RGB: shape {array.shape}"
                        )
                    writer.append_data(array.astype(np.uint8))
                    frames += 1
                if done:
                    terminated_flag = bool(terminated.any())
                    truncated_flag = bool(truncated.any())
                    termination = qualitative_termination_record(
                        terminated_flag, truncated_flag
                    )
                    break
        if frames == 0:
            raise RuntimeError("no frames were recorded")
    finally:
        env.close()

    profile_spec = getattr(env, "qualitative_profile")
    terrain_identity = getattr(env, "qualitative_terrain")
    sidecar = output.with_suffix(".json")
    sidecar_payload = build_qualitative_sidecar(
        profile_spec,
        terrain_identity,
        row=row,
        column=column,
        environment_seed=env_seed,
        policy_seed=policy_seed,
        episode_length=episode_length,
        termination=termination,
        output=output,
        media_key=_qualitative_media_key(profile),
        checkpoint_identity=checkpoint_identity,
    )
    sidecar.write_text(
        json.dumps(sidecar_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"path": output, "sidecar": sidecar, "metadata": sidecar_payload}


# Deployment clips use the default pose and remove training disturbances.
ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES = (
    "push_robot",
    "foot_friction",
    "encoder_bias",
    "base_com",
    "reset_base_xy_yaw",
)
# `reset_robot_joints` IS the default pose: its ranges are zero on every velocity task,
# so it adds no randomness. Popping it left the Go2 at qpos0 (straight legs) under a
# root placed for the standing pose; the calves started inside the heightfield and
# `illegal_contact` reset slopes/rough/waves clips on every step (H-E153, 2026-10-22).
ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES = ("reset_robot_joints",)


def apply_clean_clip_disturbances(config: Any) -> None:
    """Remove the clean-qualitative disturbances from a resolved config before build.

    Four terms are popped. `reset_base` stays as a term with its x, y and yaw pose range
    zeroed, which is what `reset_base_xy_yaw` names in the profile. `reset_robot_joints`
    stays: it puts the joints in the default standing pose.
    """
    for event_name in (
        "push_robot",
        "foot_friction",
        "encoder_bias",
        "base_com",
    ):
        config.events.pop(event_name, None)
    reset_base = config.events.get("reset_base")
    if reset_base is not None:
        pose_range = reset_base.params["pose_range"]
        for axis in ("x", "y", "yaw"):
            pose_range[axis] = (0.0, 0.0)


def action_matching_clip_disturbances_path(output: Path) -> Path:
    """Where `record_action_matching_clip` leaves the disturbance record for `output`."""
    return output.with_suffix(".disturbances.json")


@torch.no_grad()
def record_action_matching_clip(
    trainer: Any,
    config: dict[str, Any],
    device: torch.device | str,
    output: Path,
    *,
    families: tuple[str, ...],
    terrain_row: int,
    terrain_column: int,
    seconds: float = 10.0,
    fps: int = 30,
    perturbed: bool = False,
) -> Path:
    """Record the action-matching student's mixed-family deployment clip.

    The clip runs without the clean-qualitative disturbances. The resolved event
    manifest is written beside ``output`` before recording starts, so the parent's
    status sidecar can carry it even when recording later fails.
    """
    import imageio.v2 as imageio
    import numpy as np

    from scaldp.actions.projection import (
        ACTION_SUPPORT_TOLERANCE,
        support_limits,
    )
    from scaldp.envs.builders import build_mixed_family_env

    _patch_large_renderer()
    sampler = "ode"
    seed = int(config["diffusion"]["deployment_seed"])
    terrain = config["terrain"]
    env = build_mixed_family_env(
        1,
        str(device),
        seed,
        # The student's own grid task (S-T-GO2-STUDENT-AM): Unitree-G1-Rough on G1,
        # exactly the default; recipe A's stairs grid on Go2.
        task_id=config.get("task_id"),
        families=families,
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        difficulty_range=tuple(terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(
            terrain["restrict_to_teacher_subterrains"]
        ),
        terrain_levels_curriculum=False,
        render_mode="rgb_array",
        configure_env_cfg=None if perturbed else apply_clean_clip_disturbances,
    )
    try:
        disturbances_path = action_matching_clip_disturbances_path(output)
        disturbances_path.parent.mkdir(parents=True, exist_ok=True)
        disturbances_path.write_text(
            json.dumps(
                {
                    "disturbances": resolved_disturbance_manifest(env),
                    "variant": "perturbed" if perturbed else "clean",
                    "removed_disturbances": []
                    if perturbed
                    else list(ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES),
                    "retained_disturbances": list(
                        ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES
                        + ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES
                        if perturbed
                        else ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES
                    ),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        _pin_terrain_tiles(env.env, [terrain_row], [terrain_column])
        generator = torch.Generator(device=device).manual_seed(seed)
        actor_raw, _ = env.reset()
        step_dt = float(env.env.step_dt)
        steps = max(1, round(seconds / step_dt))
        stride = max(1, round((1.0 / step_dt) / fps))
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = 0
        with imageio.get_writer(output, fps=fps, macro_block_size=1) as writer:
            for step in range(steps):
                action = trainer.base.actor.sample(
                    trainer.base.actor_normalizer(actor_raw),
                    sampler=sampler,
                    generator=generator,
                )
                # The student's own support, as in evaluation: a boxed student reaches
                # past +-1 on its widened joints by design (W3d smokes 6948195/6948196).
                lower, upper = support_limits(trainer.support, action)
                if not torch.isfinite(action).all() or bool(
                    (
                        (action < lower - ACTION_SUPPORT_TOLERANCE)
                        | (action > upper + ACTION_SUPPORT_TOLERANCE)
                    ).any()
                ):
                    raise FloatingPointError(
                        "non-finite or out-of-support action during clip recording"
                    )
                actor_raw = env.step(action)[0]
                if step % stride:
                    continue
                frame = env.env.render()
                if frame is None:
                    raise RuntimeError("environment returned no RGB frame")
                writer.append_data(np.asarray(frame).astype(np.uint8))
                frames += 1
        print("[action-matching] clip writer close complete", flush=True)
        if frames == 0:
            raise RuntimeError("no deployment clip frames were recorded")
    finally:
        try:
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(torch.device(device))
            print("[action-matching] clip device sync complete", flush=True)
        finally:
            print("[action-matching] clip env close begin", flush=True)
            try:
                env.close()
            finally:
                print("[action-matching] clip env close end", flush=True)
    return output


def _qualitative_media_key(profile: str) -> str:
    from scaldp.config import QUALITATIVE_MEDIA_KEYS

    try:
        return QUALITATIVE_MEDIA_KEYS[profile]
    except KeyError as error:
        raise ValueError(f"no qualitative media key for profile {profile!r}") from error


def write_qualitative_media_manifest(
    root: Path,
    profile: str,
    records: list[dict[str, Any]],
    checkpoint_identity: str,
) -> Path:
    """Persist qualitative capture status separately from the fixed-evaluation report."""
    checkpoint_tag = "".join(
        character for character in str(checkpoint_identity) if character.isalnum()
    )[:16]
    if not checkpoint_tag:
        raise ValueError("qualitative media manifest requires a checkpoint identity")
    manifest = (
        root
        / _qualitative_media_key(profile)
        / f"media_manifest-ckpt{checkpoint_tag}.json"
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "trudi-qualitative-media-manifest/v1",
                "profile": profile,
                "checkpoint_identity": checkpoint_identity,
                "checkpoint_sha256": checkpoint_identity,
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def should_render_qualitative_frame(terminated: bool, truncated: bool) -> bool:
    """Never render a post-reset frame after an episode has ended."""
    return not (terminated or truncated)


@torch.no_grad()
def record_student_clip(
    trainer: Any,
    config: dict[str, Any],
    device: torch.device | str,
    output: Path,
    *,
    seconds: float = 10.0,
    fps: int = 30,
    width: int = 960,
    height: int = 540,
) -> Path:
    """Record one oracle-routed clip of the unified student on the mixed grid.

    Unlike :func:`record_deployment_clip` this keeps the generator's column curriculum on
    -- that is what makes each column one terrain type, and without it the oracle has
    nothing to resolve against. Only the terrain_levels curriculum TERM is dropped, so
    the single environment does not sit at difficulty level 0 for the whole clip. One
    environment on a mixed grid is also the only clip that can show a hard switch, which
    is the behaviour worth watching.
    """
    import imageio.v2 as imageio
    import numpy as np

    from scaldp.envs.builders import build_mixed_family_env

    _patch_large_renderer()
    sampler = config["diffusion"]["deployment_sampler"]
    seed = int(config["diffusion"]["deployment_seed"])
    terrain = config["terrain"]
    env = build_mixed_family_env(
        1,
        str(device),
        seed,
        families=trainer.families,
        num_rows=int(terrain["num_rows"]),
        num_cols=int(terrain["num_cols"]),
        difficulty_range=tuple(terrain["difficulty_range"]),
        restrict_to_teacher_subterrains=bool(
            terrain["restrict_to_teacher_subterrains"]
        ),
        terrain_levels_curriculum=False,
        render_mode="rgb_array",
        viewer_size=(width, height),
    )
    try:
        actor_raw, _ = env.reset()
        step_dt = float(env.env.step_dt)
        steps = max(1, round(seconds / step_dt))
        stride = max(1, round((1.0 / step_dt) / fps))
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = 0
        with imageio.get_writer(output, fps=fps, macro_block_size=1) as writer:
            for step in range(steps):
                labels = env.terrain_labels()
                action = trainer.student.sample(
                    trainer.actor_normalizer(actor_raw), labels.labels, sampler=sampler
                )
                actor_raw = env.step(action)[0]
                if step % stride:
                    continue
                frame = env.env.render()
                if frame is None:
                    raise RuntimeError("environment returned no RGB frame")
                array = np.asarray(frame)
                if array.ndim != 3 or array.shape[2] != 3:
                    raise RuntimeError(
                        f"recorded frame is not RGB: shape {array.shape}"
                    )
                writer.append_data(array.astype(np.uint8))
                frames += 1
        if frames == 0:
            raise RuntimeError("no frames were recorded")
    finally:
        env.close()
    return output



def teacher_clip_label(
    family: str, row: int, column: int, *, episode: int, status: str
) -> tuple[str, ...]:
    """Overlay of a paired teacher clip: names the expert, never a training step."""
    return (
        f"Go2 {family} | frozen forward-scan PPO expert",
        f"selected row {row} | terrain column {column}",
        "paired with the student clip of this tile",
        "teacher reads the 388-D noisy scan actor",
        f"episode {int(episode)}",
        f"status {str(status).upper()}",
    )


@torch.no_grad()
def record_teacher_clip(
    teacher: Any,
    config: dict[str, Any],
    device: torch.device | str,
    output: Path,
    *,
    family: str,
    row: int,
    column: int,
    seconds: float = 10.0,
    fps: int = 30,
    width: int = 960,
    height: int = 540,
    student_transition: int,
    teacher_identity: dict[str, Any],
    perturbed: bool = False,
    media_label: str,
) -> Path:
    """Record the tile family's frozen PPO expert on one pinned tile.

    The environment is the student run's mixed recipe (same seed, terrain
    geometry, tile pinning and clean-clip disturbances as record_deployment_clip),
    with the scan teacher group enabled by the caller's config. Each step the
    expert reads `diagnostic_teacher_observation()` and its raw PPO mean is the
    env action, as KD and AM read it. `teacher(observation, family)` is supplied
    by the caller; this module loads no teacher.
    """
    import imageio.v2 as imageio
    import numpy as np

    from scaldp.envs.builders import build_mixed_run_env

    _patch_large_renderer()
    seed = int(config.get("diffusion", {}).get("deployment_seed", 0))
    env = build_mixed_run_env(
        config,
        1,
        str(device),
        seed,
        terrain_levels_curriculum=False,
        render_mode="rgb_array",
        viewer_size=(width, height),
        configure_env_cfg=None if perturbed else apply_clean_clip_disturbances,
    )
    episode = 1
    events: list[dict[str, Any]] = []
    try:
        _pin_terrain_tiles(env.env, [int(row)], [int(column)])
        env.reset()
        step_dt = float(env.env.step_dt)
        steps = max(1, round(seconds / step_dt))
        stride = max(1, round((1.0 / step_dt) / fps))
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = 0
        with imageio.get_writer(output, fps=fps, macro_block_size=1) as writer:
            for step in range(steps):
                frame = _render_rgb(env, np)
                _signature, observation = env.diagnostic_teacher_observation()
                action = teacher(observation, family)
                _, _, _, terminated, truncated, info = env.step(action)
                terminated_flag = bool(_first_bool(terminated))
                truncated_flag = bool(_first_bool(truncated))
                fell_over = _available_fall_flag(info, env)
                if terminated_flag or truncated_flag or fell_over:
                    status = _training_step_status(terminated_flag, truncated_flag, fell_over)
                    label = teacher_clip_label(
                        family, row, column, episode=episode, status=f"{status} AFTER ACTION"
                    )
                    writer.append_data(_burn_deployment_label(frame, label))
                    frames += 1
                    events.append({"episode": episode, "step": step + 1, "status": status})
                    episode += 1
                elif step % stride == 0:
                    label = teacher_clip_label(family, row, column, episode=episode, status="RUN")
                    writer.append_data(_burn_deployment_label(frame, label))
                    frames += 1
        if frames == 0:
            raise RuntimeError("no frames were recorded")
        disturbances = resolved_disturbance_manifest(env)
    finally:
        env.close()
    sidecar = {
        "schema_version": "posthoc-teacher-clip/v1",
        "media_key": media_label,
        "producer": "ppo",
        "teacher": teacher_identity,
        "family": family,
        "row": int(row),
        "column": int(column),
        "paired_student_transition": int(student_transition),
        "task_id": config.get("task_id"),
        "deployment_seed": seed,
        "seconds": seconds,
        "fps": fps,
        "frames": frames,
        "episodes": episode,
        "termination_events": events,
        "variant": "perturbed" if perturbed else "clean",
        "removed_disturbances": [] if perturbed else list(ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES),
        "disturbances": disturbances,
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output

__all__ = [
    "ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES",
    "ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES",
    "Any",
    "Path",
    "TRAINING_CURRENT_SIDECAR_SCHEMAS",
    "TRAINING_CURRENT_SIDECAR_SCHEMA_V2",
    "_DEPLOYMENT_FONT",
    "_available_fall_flag",
    "_burn_deployment_label",
    "_first_bool",
    "_patch_large_renderer",
    "_pin_terrain_tiles",
    "_qualitative_media_key",
    "_render_rgb",
    "_training_step_status",
    "action_matching_clip_disturbances_path",
    "apply_clean_clip_disturbances",
    "build_qualitative_sidecar",
    "build_training_current_sidecar",
    "json",
    "qualitative_clip_filename",
    "qualitative_termination_record",
    "record_action_matching_clip",
    "record_deployment_clip",
    "record_qualitative_clip",
    "record_student_clip",
    "record_teacher_clip",
    "resolved_difficulty_band",
    "resolved_disturbance_manifest",
    "should_render_qualitative_frame",
    "teacher_clip_label",
    "torch",
    "training_current_clip_label",
    "write_qualitative_media_manifest",
]
