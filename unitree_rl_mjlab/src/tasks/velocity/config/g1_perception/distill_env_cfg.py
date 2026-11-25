"""Distillation env: privileged height-scan teacher -> depth-CNN student (PHP-style).

Built on the G1 *rough* env (the teacher's training domain). Three obs groups:

* ``teacher`` — proprio + ray-cast ``height_scan`` (285-d). An exact copy of the
  Rough actor group, so the frozen ``g1_velocity`` teacher checkpoint loads and
  acts in-distribution.
* ``actor`` (student) — proprio only (height_scan removed).
* ``camera`` (student) — forward depth image, encoded by the student's CNN.

The student acts in the env; the teacher labels each visited state (online
DAgger). See ``scripts/train_distill.py``.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg
from src.tasks.velocity import mdp
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg

# PHP-mirrored depth (same as the perception env).
_DEPTH_NEAR = 0.3
_DEPTH_FAR = 3.0
_DEPTH_WIDTH = 87
_DEPTH_HEIGHT = 58
_DEPTH_LATENCY_STEPS = 7  # PHP depthLatencySteps (30 Hz cam + 60-80 ms delay)


def unitree_g1_distill_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1 rough-terrain env with a height-scan teacher group + depth student groups."""
  cfg = unitree_g1_rough_env_cfg(play=play)

  # Teacher group = exact copy of the Rough actor obs (proprio + height_scan,
  # 285-d) BEFORE we strip height_scan from the student. Matches the frozen
  # g1_velocity teacher checkpoint (incl. its height_scan noise).
  cfg.observations["teacher"] = copy.deepcopy(cfg.observations["actor"])

  # Student actor group: proprio only (the student perceives terrain via depth).
  cfg.observations["actor"].terms.pop("height_scan", None)

  # Forward depth camera on the torso (identical to the perception env).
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

  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      "front_depth": ObservationTermCfg(
        func=mdp.camera_depth,
        params={
          "sensor_name": "front_depth",
          "near": _DEPTH_NEAR,
          "far": _DEPTH_FAR,
        },
        # PHP's depth-latency queue: the depth image reaches the CNN 7 control
        # steps late (models the 30 Hz camera + 60-80 ms pipeline delay).
        # min == max => constant lag; mjlab's DelayBuffer clamps to the oldest
        # available frame during warm-up and clears history on episode reset.
        delay_min_lag=_DEPTH_LATENCY_STEPS,
        delay_max_lag=_DEPTH_LATENCY_STEPS,
        delay_per_env=False,
      ),
    },
    enable_corruption=False,
    concatenate_terms=True,
  )

  return cfg
