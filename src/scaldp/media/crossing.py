"""Scope: media.crossing; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

Geometry and continuous-path evidence for qualitative obstacle clips (BX).

Coordinates are relative to the tile centre. The stairs formula mirrors mjlab
1.2.0 BoxPyramidStairsTerrainCfg.function; the slope face end mirrors its
heightfield's bilinear pyramid clipping at the centre line.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def capture_clock(
    seconds: float, step_dt: float, requested_fps: float
) -> dict[str, Any]:
    if not all(math.isfinite(x) and x > 0 for x in (seconds, step_dt, requested_fps)):
        raise ValueError(
            "capture seconds, dt and requested fps must be positive and finite"
        )
    stride = max(1, round(1 / (step_dt * requested_fps)))
    frames = max(1, round(seconds / (step_dt * stride)))
    return dict(
        stride=stride,
        steps=frames * stride,
        frames=frames,
        fps=1 / (step_dt * stride),
        seconds=frames * step_dt * stride,
        step_dt=step_dt,
        requested_seconds=seconds,
        requested_fps=requested_fps,
    )


def crossing_route(family: str, terrain: Any, size: Sequence[float]) -> dict[str, Any]:
    half = float(size[0]) / 2
    border = float(getattr(terrain, "border_width", 0))
    inner = half - border
    start = -inner + 0.5
    edges: list[float] = []
    level_platform_start = False
    if family == "stairs":
        if getattr(terrain, "holes", False):
            raise ValueError("cross-pattern stairs need a separate route")
        width = float(terrain.step_width)
        count = max(
            0,
            int(
                min(
                    (float(s) - 2 * border - terrain.platform_width) / (2 * width)
                    for s in size
                )
            ),
        )
        if count < 3:
            raise ValueError("stairs need at least three treads")
        # The foot's flat border made the expert stand in the development smoke.
        # Halfway onto the first tread presents the staircase in its height scan.
        start = -inner + width / 2
        edges = [-inner + k * width for k in range(count + 1)]
        target = edges[3] + 0.1
        corridor = min(
            float(terrain.platform_width) / 2, float(size[1]) / 2 - border - 0.3
        )
        criterion = "cross at least three distinct ascending/descending stair edges and advance 0.1 m past the third, within the centre corridor"
    elif family == "slopes":
        scale = float(terrain.horizontal_scale)
        pixels = int(size[0] / scale) - 2 * int(border / scale)
        centre = pixels // 2
        platform = int(terrain.platform_width / scale / 2)
        # z_pf = maxheight * ((centre-platform)/centre)^2; along y=centre,
        # the clipped face reaches that height at x=(centre-platform)^2/centre.
        face_entry = inner - scale * (centre - platform) ** 2 / centre
        if bool(getattr(terrain, "inverted", False)):
            # Start 0.5 m inside the bottom platform; neutral feet fit wholly
            # on flat ground, then the robot establishes a gait before the face.
            start = face_entry - 0.5
            target = inner - 0.5
            level_platform_start = True
            criterion = "walk from the flat bottom platform up the inverted slope face to within 0.5 m of the outer border, within 0.5 m of the centre line"
        else:
            target = -face_entry + 0.15
            criterion = "traverse the rising face from its outer approach to 0.15 m inside the clipped platform, within 0.5 m of the centre line"
        corridor = 0.5
    elif family == "waves":
        scale = float(terrain.horizontal_scale)
        pixels = int(size[1] / scale) - 2 * int(border / scale)
        wavelength = pixels * scale / int(terrain.num_waves)
        # One complete period crosses a crest and trough regardless of whether
        # the hfield rows map sine or cosine to the world x axis.
        start = -inner + 0.5
        target = start + wavelength
        corridor = min(1.0, float(size[1]) / 2 - border - 0.3)
        criterion = "traverse one complete wavelength, including a crest and trough, within the centre corridor"
    elif family == "rough":
        target = min(start + 3.0, inner - 0.5)
        corridor = min(1.0, float(size[1]) / 2 - border - 0.3)
        criterion = "advance 3 m across the interior random-rough surface within the centre corridor"
    else:
        raise ValueError(f"unsupported clip family {family!r}")
    if not -half + 0.3 <= start < target <= half - 0.3:
        raise ValueError(f"route does not fit the tile: {start}, {target}")
    return dict(
        family=family,
        start_xy=[start, 0.0],
        yaw=0.0,
        heading=[1.0, 0.0],
        target_x=target,
        corridor_half_width=corridor,
        step_edges_x=edges,
        criterion=criterion,
        size=list(size),
        terrain_class=type(terrain).__name__,
        level_platform_start=level_platform_start,
    )


def crossing_evidence(
    route: dict[str, Any], trace: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """No progress may bridge an episode reset or leave the route corridor."""
    if (
        not trace
        or abs(trace[0]["tile_x"] - route["start_xy"][0]) > 1e-4
        or abs(trace[0]["tile_y"]) > 1e-4
    ):
        raise ValueError("crossing trace must begin at the stated route start")
    usable = []
    for point in trace:
        if abs(point["tile_y"]) > route["corridor_half_width"]:
            break
        if abs(point["tile_x"]) >= route["size"][0] / 2:
            break
        usable.append(point)
    peak = max((p["tile_x"] for p in usable), default=route["start_xy"][0])
    edges = sum(route["start_xy"][0] < edge <= peak for edge in route["step_edges_x"])
    passed = peak >= route["target_x"] and (route["family"] != "stairs" or edges >= 3)
    return dict(
        crosses=passed,
        criterion=route["criterion"],
        step_edges_crossed=edges,
        distance_along_heading=max(0.0, peak - route["start_xy"][0]),
        valid_path_samples=len(usable),
        root_z_range=(
            max(p["root_z"] for p in usable) - min(p["root_z"] for p in usable)
            if usable
            else 0.0
        ),
    )


def slope_spawn(
    ground_z: float, origin_z: float, default_height: float, gradient: float
) -> dict[str, float]:
    """Align the neutral pose to the local plane, preserving its normal clearance.

    A pitch of -atan(rise/run) points the robot's +x uphill. The default height
    is measured along the robot's vertical axis; its world-z clearance above
    z=gradient*x must be height/cos(pitch), otherwise front feet intersect it.
    """
    if (
        not all(
            math.isfinite(v) for v in (ground_z, origin_z, default_height, gradient)
        )
        or default_height <= 0
    ):
        raise ValueError(
            "slope spawn requires finite geometry and positive default height"
        )
    pitch = -math.atan(gradient)
    return dict(
        pitch=pitch,
        z=ground_z - origin_z + default_height * (1 / math.cos(pitch) - 1),
        gradient=gradient,
        normal_clearance=default_height,
    )


__all__ = [
    "Any",
    "Sequence",
    "capture_clock",
    "crossing_evidence",
    "crossing_route",
    "math",
    "slope_spawn",
]
