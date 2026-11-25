"""Post-hoc clip stills: frames at fixed fractions of each clip a manifest lists.

Input is one `posthoc-clip-manifest/v1` file written by
`scripts/eval_posthoc_clips.py` (student or `--producer ppo` teacher clips).
Clips are found next to the manifest by file name: the manifest's own paths
are the render host's (`/workspace/...` on a cluster). Every listed `ok` clip
needs its `.metadata.json` sidecar; a missing clip or sidecar refuses the
source. Failed records stay failures and are reported, never skipped silently.

Frames are chosen deterministically: index floor(f * (n - 1)) for each
fraction f over the decoded frame count n, never a time seek (container
timestamps round differently across ffmpeg builds). The decoder identity is
recorded in the producer field. imageio is imported only when a source is read.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..errors import AnalysisError
from ..hashing import file_identity
from ..metrics import AdapterResult
from ..selector import RunRecord, SourceRef

MANIFEST_SCHEMA = "posthoc-clip-manifest/v1"
DEFAULT_FRACTIONS = (0.25, 0.5, 0.75)
MAX_EPISODES_PER_CLIP = 5


def frame_indices(
    count: int, fractions: tuple[float, ...] = DEFAULT_FRACTIONS
) -> list[int]:
    """floor(f * (count - 1)) per fraction; refuses an empty clip or f outside [0, 1]."""
    if count < 1:
        raise ValueError("a clip with no frames has no stills")
    if any(not 0.0 <= f <= 1.0 for f in fractions):
        raise ValueError(f"fractions must lie in [0, 1], got {fractions}")
    return [int(math.floor(f * (count - 1))) for f in fractions]


def _decode(path: Path) -> list[Any]:
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    try:
        # Not list(reader): ffmpeg readers report an infinite length.
        return [frame for frame in reader]
    finally:
        reader.close()


def _decoder() -> dict[str, Any]:
    import imageio

    identity: dict[str, Any] = {"imageio": imageio.__version__}
    try:
        import imageio_ffmpeg

        identity["imageio_ffmpeg"] = imageio_ffmpeg.__version__
        identity["ffmpeg"] = imageio_ffmpeg.get_ffmpeg_version()
    except ImportError:
        identity["imageio_ffmpeg"] = None
    return identity


def read_clip_stills_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    path = source.resolved_path
    if path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisError(f"clip manifest {source.declared_path}: {error}") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != MANIFEST_SCHEMA
    ):
        raise AnalysisError(
            f"clip manifest {source.declared_path}: schema is not {MANIFEST_SCHEMA}"
        )
    fractions = tuple(
        float(f) for f in (source.axis_mapping.get("fractions") or DEFAULT_FRACTIONS)
    )
    producer = manifest.get("producer") or "student"
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(path, declared_path=source.declared_path)]
    result.producer = {"name": "clip_stills", "decoder": _decoder()}
    stills: list[dict[str, Any]] = []
    for index, record in enumerate(manifest.get("records") or []):
        tile = f"{record.get('family')} r{record.get('row')}c{record.get('column')}"
        if record.get("status") != "ok":
            result.warnings.append(
                f"{tile}: render failed upstream: {record.get('error')}"
            )
            continue
        clip = path.parent / Path(str(record["path"])).name
        sidecar = clip.with_suffix(".metadata.json")
        for needed in (clip, sidecar):
            if not needed.is_file():
                raise AnalysisError(
                    f"clip manifest {source.declared_path}: {tile}: missing {needed.name}"
                )
        sidecar_payload = json.loads(sidecar.read_text(encoding="utf-8"))
        episodes = sidecar_payload.get("episode_count", sidecar_payload.get("episodes"))
        if isinstance(episodes, int) and episodes > MAX_EPISODES_PER_CLIP:
            # Informative, not a gate: a tile that resets every few steps
            # renders a robot that never walks (seen on non-stairs tiles, 2026-10-21).
            result.warnings.append(
                f"{tile}: {episodes} episodes in one clip; the robot resets almost every step"
            )
        frames = _decode(clip)
        picks = frame_indices(len(frames), fractions)
        clip_identity = file_identity(clip, declared_path=clip.name)
        result.inputs.extend(
            [clip_identity, file_identity(sidecar, declared_path=sidecar.name)]
        )
        result.raw_row_refs.append({"path": source.declared_path, "record": index})
        stills.append(
            {
                "family": record["family"],
                "row": int(record["row"]),
                "column": int(record["column"]),
                "producer": record.get("producer") or producer,
                "perturbed": Path(clip).name.startswith("clip_perturbed"),
                "key": record.get("key"),
                "clip": clip.name,
                "clip_sha256": clip_identity["sha256"],
                "frame_count": len(frames),
                "frame_indices": picks,
                "frames": [frames[i] for i in picks],
                "episodes": episodes,
                "sidecar": sidecar_payload,
            }
        )
    if not stills:
        result.warnings.append(
            f"clip manifest {source.declared_path} lists no rendered clip"
        )
    result.typed_assets["clip_stills"] = {
        "producer": producer,
        "transitions": int(manifest["transitions"]),
        "checkpoint": manifest.get("checkpoint"),
        "teacher": manifest.get("teacher"),
        "fractions": list(fractions),
        "stills": stills,
    }
    return result
