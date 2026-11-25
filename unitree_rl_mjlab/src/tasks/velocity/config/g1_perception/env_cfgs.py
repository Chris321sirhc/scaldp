"""Unitree G1 depth-perception velocity environment (PHP-Parkour style).

A forward-facing depth camera is mounted on the G1 torso. The actor (student)
perceives the terrain only through this depth image (encoded by a CNN in
``rl_cfg.py``), while the privileged ray-cast height scan is kept on the critic
only. This mirrors PHP's depth-vision student vs. privileged teacher split.

Phase 1 of the PHP replication plan: env + sensor + depth obs term. Motion
matching, expert training, and teacher-student distillation are later phases.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg
from src.tasks.velocity import mdp
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_isaaclab_rough_env_cfg

# PHP-mirrored depth: 58x87 render, clip [0.3, 3.0] m, normalize to [-0.5, 0.5].
_DEPTH_NEAR = 0.3
_DEPTH_FAR = 3.0
_DEPTH_WIDTH = 87
_DEPTH_HEIGHT = 58


def unitree_g1_perception_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1 velocity task on rough terrain with a forward-facing depth camera.

  NOTE: the current checkpoint (juwels_14078456/model_9900.pt) was trained on the
  harder PARKOUR terrain. For demos we run it on the simpler IsaacLab rough terrain
  (gentle slopes / random-rough / boxes) — flatter and more forgiving to show off.
  Swap back to ``unitree_g1_parkour_env_cfg`` to match the training distribution.
  """
  cfg = unitree_g1_isaaclab_rough_env_cfg(play=play)

  # Forward/down-facing depth camera on the torso. The pose is adapted from the
  # InstinctMJ-derived mjlab_g1_perceptive_tasks fork (Apache-2.0), a calibrated
  # G1 head-mount; fovy chosen ~58 deg as in that reference.
  front_depth = CameraSensorCfg(
    name="front_depth",
    parent_body="robot/torso_link",
    pos=(0.0576235, 0.01753, 0.42987),
    quat=(0.6472, 0.2848, -0.2848, -0.6472),
    width=_DEPTH_WIDTH,
    height=_DEPTH_HEIGHT,
    fovy=58.0,
    data_types=("depth",),
    use_textures=True,
    use_shadows=False,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (front_depth,)

  # Depth observation group (CNN input). 2D obs groups must be (B, C, H, W).
  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      "front_depth": ObservationTermCfg(
        func=mdp.camera_depth,
        params={
          "sensor_name": "front_depth",
          "near": _DEPTH_NEAR,
          "far": _DEPTH_FAR,
        },
      ),
    },
    enable_corruption=False,
    concatenate_terms=True,
  )

  # Student (actor) sees terrain only through depth; the privileged ray-cast
  # height scan stays on the critic. (No-op if already absent.)
  cfg.observations["actor"].terms.pop("height_scan", None)

  if play:
    # The shared g1 play override widens lin_vel_y to (-0.5, 0.5) for interactive
    # steering, but this depth policy was trained forward-only (lin_vel_y = 0), so a
    # sampled lateral command it never learned makes it stagger. Tighten vy as far as
    # possible: viser's joystick builder requires a slider max >= 0.1 (a hard 0.0
    # crashes create_gui), so (-0.1, 0.1) is the minimum, mean-zero range. For truly
    # zero lateral, use the joystick (its y-slider defaults to 0) or the native viewer.
    twist_cmd = cfg.commands["twist"]
    twist_cmd.ranges.lin_vel_y = (-0.1, 0.1)

    # The IsaacLab rough terrain defaults to difficulty_range (0.0, 1.0) with the
    # curriculum OFF in play, so every tile is randomly hard (stairs up to 0.23 m,
    # boxes 0.20 m) -- too much for this parkour-trained checkpoint, which staggers
    # and falls. Cap the difficulty to the doable range for the demo (this only
    # affects play_env_cfg, not training). Raise back toward 1.0 for a stress test.
    tg = cfg.scene.terrain.terrain_generator
    if tg is not None:
      tg.difficulty_range = (0.0, 0.3)
    cfg.scene.terrain.max_init_terrain_level = 0

  return cfg
