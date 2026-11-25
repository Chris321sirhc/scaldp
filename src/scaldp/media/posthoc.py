"""Scope: render deployment clips from a finished Go2 depth student checkpoint, after training;
with producer "ppo", the same tiles driven by the tile family's frozen forward-scan expert.
Non-goals: No training, evaluation or scoring change; no new W&B key, no AM student route;
no teacher loading here (the caller hands in a teacher callable; media never imports supervision).
Shapes: One clip per (terrain family, tile); a 10x20 tile grid, one environment.
Dtype/device: Checkpoint loads on the requested device; clips render over EGL.
RNG: record_deployment_clip seeds its own generator from the checkpoint's deployment_seed.
Gradients: Evaluation no-grad inside record_deployment_clip.
State identity: Read-only on the checkpoint; no checkpoint keys written.
Configuration: The checkpoint's resolved config; keys and layout from logging-authority.md.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Sequence

TERRAIN_FAMILIES = ("stairs", "slopes", "rough", "waves")
GRID_ROWS = 10
GRID_COLUMNS = 20
CLIP_KEY = "media/clip"
CLIP_PERTURBED_KEY = "media/clip_perturbed"
PRODUCERS = ("student", "ppo")
# Teacher clips are thesis renderings, never W&B media; their sidecar names this
# label instead of an authority key, and upload refuses them.
TEACHER_CLIP_LABEL = "posthoc/teacher_clip"
TEACHER_KIND = "fwdscan_actor"


def clip_key(perturbed: bool) -> str:
    return CLIP_PERTURBED_KEY if perturbed else CLIP_KEY


def tile_rows(count: int, num_rows: int = GRID_ROWS) -> list[int]:
    """Spread ``count`` difficulty rows over the grid; one clip sits mid-grid."""
    if count <= 0:
        raise ValueError("clips per terrain must be positive")
    if count == 1:
        return [num_rows // 2]
    return [round(i * (num_rows - 1) / (count - 1)) for i in range(count)]


def plan_tiles(
    family_columns: dict[str, tuple[int, ...]],
    families: Sequence[str],
    clips_per_terrain: int,
    num_rows: int = GRID_ROWS,
) -> list[dict[str, Any]]:
    """Name every (family, row, column) tile to render, columns cycling per family."""
    rows = tile_rows(clips_per_terrain, num_rows)
    plan: list[dict[str, Any]] = []
    for family in families:
        columns = family_columns.get(family)
        if not columns:
            raise ValueError(f"terrain family {family!r} has no column in this grid")
        for index, row in enumerate(rows):
            plan.append(
                {
                    "family": family,
                    "row": row,
                    "column": columns[index % len(columns)],
                }
            )
    return plan


def clip_path(
    run_dir: Path,
    tile: dict[str, Any],
    transitions: int,
    perturbed: bool,
    producer: str = "student",
    out_dir: Path | None = None,
) -> Path:
    """`<out_dir or run_dir/videos>/clip[_perturbed][_teacher]_posthoc_<family>_<transitions>_r<row>c<col>.mp4`.

    A teacher clip keeps the student checkpoint's transitions in its name: it is
    the paired rendering of that student clip's tile, not a teacher milestone."""
    suffix = "_perturbed" if perturbed else ""
    suffix += "_teacher" if producer == "ppo" else ""
    name = (
        f"clip{suffix}_posthoc_{tile['family']}_{transitions}"
        f"_r{tile['row']}c{tile['column']}.mp4"
    )
    return (Path(out_dir) if out_dir is not None else Path(run_dir) / "videos") / name


def tile_snapshot(row: int, column: int) -> dict[str, Any]:
    """A one-environment occupancy that holds exactly the requested tile."""
    occupancy = [[0] * GRID_COLUMNS for _ in range(GRID_ROWS)]
    occupancy[row][column] = 1
    return {
        "occupancy": occupancy,
        "source": {
            "kind": "posthoc_tile_assignment",
            "grid_shape": [GRID_ROWS, GRID_COLUMNS],
            "num_envs": 1,
        },
    }


def resolve_family_columns(config: dict[str, Any], device: str) -> dict[str, tuple[int, ...]]:
    """Read the run's column -> family map from a throwaway one-environment build."""
    from scaldp.envs.builders import build_mixed_run_env
    seed = int(config.get("diffusion", {}).get("deployment_seed", 0))
    env = build_mixed_run_env(config, 1, device, seed, terrain_levels_curriculum=False)
    try:
        columns: dict[str, list[int]] = {}
        for entry in env.column_map:
            columns.setdefault(entry.family, []).append(int(entry.column))
        return {family: tuple(values) for family, values in columns.items()}
    finally:
        env.close()


def teacher_config(config: dict[str, Any]) -> dict[str, Any]:
    """The student's resolved config with the forward-scan teacher group enabled.

    Terrain geometry, seed and tile come from the student's config, so a teacher
    clip shows the same tile the student clip shows. Only the observation side
    changes: `teacher_kind: fwdscan_actor` makes the env builder add the native
    388-D scan actor group the experts read (configs/trudi/go2_depth_campaign.yaml).
    """
    import copy

    paired = copy.deepcopy(config)
    paired.setdefault("contract", {})["teacher_kind"] = TEACHER_KIND
    return paired


def render_posthoc_clips(
    checkpoint: Path,
    run_dir: Path,
    *,
    device: str,
    clips_per_terrain: int = 1,
    families: Sequence[str] = TERRAIN_FAMILIES,
    seconds: float = 10.0,
    fps: int = 30,
    perturbed: bool = False,
    wandb_run_id: str | None = None,
    producer: str = "student",
    teacher: Any = None,
    teacher_identity: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    configure_student_visual: Callable[[Any], dict[str, Any] | None] | None = None,
    burn_label: bool = True,
) -> tuple[list[dict[str, Any]], Path]:
    """Render the planned clips; return one record per tile (failures included) and the manifest path.

    producer "student" drives the checkpoint's policy. producer "ppo" drives the
    tile family's frozen expert: `teacher(observation, family) -> action` takes the
    388-D scan teacher observation and returns the raw PPO mean; `teacher_identity`
    is recorded verbatim. Clips land in `out_dir` (default `<run_dir>/videos`).
    """
    if producer not in PRODUCERS:
        raise ValueError(f"unknown producer {producer!r}; known: {PRODUCERS}")
    if (producer == "ppo") != (teacher is not None):
        raise ValueError("producer 'ppo' needs a teacher callable, and only it takes one")
    if configure_student_visual is not None and producer != "student":
        raise ValueError("student visuals apply only to student clips")
    if not burn_label and producer != "student":
        raise ValueError("deployment expert clips require burned labels")
    os.environ.setdefault("MUJOCO_GL", "egl")
    from scaldp.media.video import record_deployment_clip, record_teacher_clip
    from scaldp.training_eval.monitor import select_training_current_terrain
    from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint

    trainer, payload = load_ctrudi_checkpoint(checkpoint, device)
    config = payload["resolved_config"]
    transitions = int(payload["global_transitions"])
    wandb_run_id = wandb_run_id or (payload.get("metadata") or {}).get("wandb_run_id")
    out_dir = Path(out_dir) if out_dir is not None else Path(run_dir) / "videos"
    plan = plan_tiles(
        resolve_family_columns(config, device), families, clips_per_terrain
    )
    records: list[dict[str, Any]] = []
    for tile in plan:
        output = clip_path(run_dir, tile, transitions, perturbed, producer, out_dir)
        snapshot = tile_snapshot(tile["row"], tile["column"])
        key = TEACHER_CLIP_LABEL if producer == "ppo" else clip_key(perturbed)
        record = {**tile, "path": str(output), "key": key, "producer": producer}
        try:
            if producer == "ppo":
                record_teacher_clip(
                    teacher,
                    teacher_config(config),
                    device,
                    output,
                    family=tile["family"],
                    row=tile["row"],
                    column=tile["column"],
                    seconds=seconds,
                    fps=fps,
                    student_transition=transitions,
                    teacher_identity=teacher_identity or {},
                    perturbed=perturbed,
                    media_label=key,
                )
            else:
                record_deployment_clip(
                    trainer,
                    config,
                    device,
                    output,
                    seconds=seconds,
                    fps=fps,
                    curriculum=True,
                    difficulty=None,
                    training_transition=transitions,
                    source_snapshot=snapshot,
                    selected_terrain=select_training_current_terrain(snapshot),
                    wandb_run_id=wandb_run_id,
                    perturbed=perturbed,
                    configure_visual=configure_student_visual,
                    burn_label=burn_label,
                )
            record["status"] = "ok"
        except Exception as error:  # noqa: BLE001 - report every tile, do not stop at one
            record["status"] = "error"
            record["error"] = str(error)
        records.append(record)
    # Clean, perturbed and teacher renders of one checkpoint share an out dir;
    # each keeps its own manifest.
    tag = ("_perturbed" if perturbed else "") + ("_teacher" if producer == "ppo" else "")
    manifest = out_dir / f"posthoc_manifest{tag}_{transitions}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "posthoc-clip-manifest/v1",
                "checkpoint": str(checkpoint),
                "transitions": transitions,
                "wandb_run_id": wandb_run_id,
                "producer": producer,
                "teacher": teacher_identity if producer == "ppo" else None,
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return records, manifest


def upload_clips(
    records: list[dict[str, Any]],
    run_dir: Path,
    *,
    project: str,
    wandb_run_id: str,
    transitions: int,
    config: dict[str, Any],
) -> int:
    """Resume the training run by id and log each written clip under its key."""
    if any(record.get("producer", "student") != "student" for record in records):
        raise ValueError("teacher clips are thesis renderings, never W&B media")
    from scaldp.runs.telemetry import RunLogger

    logger = RunLogger(
        True,
        project=project,
        run_name=Path(run_dir).name,
        config=config,
        log_root=Path(run_dir) / "wandb",
        resume_id=wandb_run_id,
    )
    sent = 0
    try:
        for record in records:
            if record["status"] != "ok":
                continue
            logger.log_video(
                Path(record["path"]),
                step=transitions,
                key=record["key"],
                transitions=transitions,
            )
            sent += 1
    finally:
        logger.finish()
    return sent


def clip_episode_problems(sidecar: dict[str, Any], *, max_episodes: int = 1) -> list[str]:
    """Name what is wrong with a clip's episodes, from its sidecar alone.

    A clip that resets every step decodes, has frames and looks fine on its first and
    last frame, so the pixel checks pass it (H-E153: 501-episode slopes/rough/waves
    clips went through as clean). The sidecar knows better. Student sidecars carry
    ``episode_count`` and teacher sidecars ``episodes``; both carry
    ``termination_events`` stamped with the clip-global ``step``. An episode that ends
    on its first step started in an illegal state, whatever the policy did.
    """
    problems: list[str] = []
    count = sidecar.get("episode_count", sidecar.get("episodes"))
    if count is not None and int(count) > max_episodes:
        problems.append(f"{int(count)} episodes in one clip (at most {max_episodes})")
    ends = sorted(
        int(event["step"])
        for event in sidecar.get("termination_events") or ()
        if event.get("kind", event.get("event")) != "reset" and "step" in event
    )
    previous = 0
    first_step_ends = 0
    for end in ends:
        if end - previous == 1:
            first_step_ends += 1
        previous = end
    if first_step_ends:
        problems.append(f"{first_step_ends} episode(s) ended on their first step")
    return problems


def verify_clips(
    manifest_path: Path,
    *,
    min_frames: int = 2,
    min_std: float = 2.0,
    max_episodes: int = 1,
) -> list[str]:
    """Decode every ``ok`` clip of a manifest; return one problem string per failure.

    A clip passes when it decodes, holds at least ``min_frames`` frames, has a
    non-blank first and last frame (pixel std above ``min_std``), and its sidecar
    names the key the manifest records. A student clip's key must be one the
    authority defines; a teacher clip's must be TEACHER_CLIP_LABEL. Its sidecar must
    also show at most ``max_episodes`` episodes and none that ended on its first step
    (`clip_episode_problems`).
    """
    import imageio.v2 as imageio
    import numpy as np

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    problems: list[str] = []
    for record in manifest["records"]:
        label = f"{record['family']} r{record['row']}c{record['column']}"
        if record["status"] != "ok":
            problems.append(f"{label}: render failed: {record.get('error')}")
            continue
        path = Path(record["path"])
        allowed = (
            (TEACHER_CLIP_LABEL,)
            if record.get("producer", "student") == "ppo"
            else (CLIP_KEY, CLIP_PERTURBED_KEY)
        )
        if record["key"] not in allowed:
            problems.append(f"{label}: key {record['key']!r} is not in the authority")
        try:
            reader = imageio.get_reader(path)
            try:
                # Not list(reader): ffmpeg readers report an infinite length.
                frames = [frame for frame in reader]
            finally:
                reader.close()
        except Exception as error:  # noqa: BLE001
            problems.append(f"{label}: does not decode: {error!r}")
            continue
        if len(frames) < min_frames:
            problems.append(f"{label}: only {len(frames)} frame(s)")
            continue
        for name, frame in (("first", frames[0]), ("last", frames[-1])):
            if float(np.asarray(frame, dtype=np.float32).std()) <= min_std:
                problems.append(f"{label}: {name} frame is blank")
        sidecar = path.with_suffix(".metadata.json")
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            problems.append(f"{label}: sidecar unreadable: {error}")
            continue
        media_key = metadata.get("media_key")
        if media_key != record["key"]:
            problems.append(f"{label}: sidecar key {media_key!r} != {record['key']!r}")
        problems.extend(
            f"{label}: {problem}"
            for problem in clip_episode_problems(metadata, max_episodes=max_episodes)
        )
    return problems


__all__ = [
    "CLIP_KEY",
    "CLIP_PERTURBED_KEY",
    "PRODUCERS",
    "TEACHER_CLIP_LABEL",
    "TERRAIN_FAMILIES",
    "clip_episode_problems",
    "clip_key",
    "clip_path",
    "plan_tiles",
    "render_posthoc_clips",
    "resolve_family_columns",
    "teacher_config",
    "tile_rows",
    "tile_snapshot",
    "upload_clips",
    "verify_clips",
]
