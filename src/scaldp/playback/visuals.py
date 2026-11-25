"""Viewer-only scan and depth-camera drawing, and family-aware reuse of the owner spawn rule."""

import numpy as np

from scaldp.eval.protocols.spawn import EveryResetWavesSpawnLift


def configure_scan_vis(config, enabled=True):
    from mjlab.sensor import RayCastSensorCfg

    for sensor in config.scene.sensors or ():
        if sensor.name in ("forward_terrain_scan", "terrain_scan"):
            sensor.debug_vis = enabled
            sensor.viz = RayCastSensorCfg.VizCfg(
                hit_sphere_color=(0.0, 1.0, 1.0, 1.0),
                hit_sphere_radius=0.15,
                show_rays=False,
                show_normals=False,
            )


def hide_sensor_vis(config):
    """Switch off every sensor debug drawing (scan pins included); physics is unchanged."""
    configure_scan_vis(config, enabled=False)
    for sensor in config.scene.sensors or ():
        if getattr(sensor, "debug_vis", False):
            sensor.debug_vis = False


# Student depth visual, approved by Chris on 2026-11-20 (native Viser look): the
# mounted camera's frustum in grey, no scan pins. The depth inset is a separate
# option that needs Chris's decision every time; nothing here turns it on.
DEPTH_SENSOR = "front_depth"
VISER_GREY = (200, 200, 200)
VISER_GEOM_RGBA = (200, 200, 200, 0.99)
VISER_FRUSTUM_SCALE = 0.15
VISER_LINE_WIDTH = 2.0


def actor_reads_depth(observation):
    """True when the actor's declared observation signature depends on the mounted depth camera."""
    return any(sensor["fields"]["name"] == DEPTH_SENSOR for sensor in observation["sensors"])


def draw_viser_frustum(env, visualizer):
    """Draw the depth camera as native Viser does (viser CameraFrustumVariants.tsx:29–79)."""
    import mujoco

    sensor = env.scene[DEPTH_SENSOR]
    camera = sensor.camera_idx
    origin = env.sim.data.cam_xpos[0, camera].cpu().numpy()
    rotation = env.sim.data.cam_xmat[0, camera].cpu().numpy().reshape(3, 3)
    rotation = rotation @ np.diag([1, -1, -1])
    y = np.tan(np.deg2rad(env.sim.mj_model.cam_fovy[camera]) / 2)
    x = y * sensor.cfg.width / sensor.cfg.height
    dimensions = np.array([x, y, 1.0]) * (VISER_FRUSTUM_SCALE / np.cbrt(x * y / 3))
    points = np.array([
        [-1, -1, 1], [1, -1, 1],
        [1, -1, 1], [1, 1, 1],
        [1, 1, 1], [-1, 1, 1],
        [-1, 1, 1], [-1, -1, 1],
        [-1, -1, 1], [0, 0, 0],
        [0, 0, 0], [1, -1, 1],
        [-1, 1, 1], [0, 0, 0],
        [0, 0, 0], [1, 1, 1],
        [0, -1.2, 1], [0, -0.9, 1],
    ])
    segments = (origin + (points * dimensions) @ rotation.T).reshape(-1, 2, 3)
    scene = visualizer.scn
    line = mujoco.mjtGeom.mjGEOM_LINE.value
    # Alpha 0.99 puts the unlit line in the transparent pass, outside additive shadows.
    r, g, b, alpha = VISER_GEOM_RGBA
    rgba = np.asarray((r / 255, g / 255, b / 255, alpha), dtype=np.float32)
    for start, end in segments:
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mujoco.mjv_initGeom(geom, line, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        mujoco.mjv_connector(geom, line, VISER_LINE_WIDTH, start, end)


def viser_frustum_facts():
    return {
        "scale": VISER_FRUSTUM_SCALE, "line_width_px": VISER_LINE_WIDTH,
        "geom_rgba": VISER_GEOM_RGBA, "displayed_rgb_target": VISER_GREY,
        "colour_reason": "Alpha 0.99 skips the additive shadow pass and blends RGB 200 twice",
    }


def install_waves_spawn_lift(env, columns, enabled=True):
    """Select waves IDs before reset; let the protocol own all lift calculations.

    TileChooser writes terrain_types before manual resets. Auto-resets read the
    same current tile. The owner captures origins before native reset events.
    """
    if not enabled or not any(c.family == "waves" for c in columns):
        return None
    import torch

    base = env.unwrapped
    native_reset = base._reset_idx
    lift = EveryResetWavesSpawnLift(base)
    lift.install()
    waves_reset = base._reset_idx
    waves_columns = {int(c.column) for c in columns if c.family == "waves"}

    def reset_idx(env_ids=None):
        ids = (
            torch.arange(base.num_envs, device=base.device)
            if env_ids is None
            else torch.as_tensor(env_ids, device=base.device, dtype=torch.long)
        )
        types = base.scene.terrain.terrain_types[ids].tolist()
        mask = torch.tensor(
            [column in waves_columns for column in types],
            device=base.device,
            dtype=torch.bool,
        )
        if mask.any():
            waves_reset(ids[mask])
        if (~mask).any():
            native_reset(ids[~mask])

    base._reset_idx = reset_idx
    return lift
