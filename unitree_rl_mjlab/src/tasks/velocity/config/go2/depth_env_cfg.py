"""Go2 recipe-A depth environment for the unified four-family task."""

import copy
from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.utils.noise import GaussianNoiseCfg
from src.tasks.velocity import mdp
from src.tasks.velocity.config.go2.env_cfgs import (
  unitree_go2_rough_g1cmd_mixed_env_cfg,
  unitree_go2_stairs_g1cmd_env_cfg,
)

_DEPTH_POSITION = (0.350, 0.0, 0.100)  # reviewed face_clear mount, CW-09
_DEPTH_QUATERNION = (0.6472, 0.2848, -0.2848, -0.6472)
# CW-46-01: per-pixel additive Gaussian in NORMALIZED camera units, mean 0, std
# 0.0115470054 — the RMS of the depth scan's Unoise(-0.1, 0.1) after its 1/5
# scale (0.02/sqrt(3)); in metres that is RMS 0.0311769 over the 2.7 m band.
# Applied to the normalized camera term, then clipped to (-0.5, 0.5); the
# manager order is noise -> clip -> scale -> delay (compute_group), so the
# 7-step delay queue stores the realized noisy frames.
_CAMERA_NOISE_STD = 0.0115470054
_FAMILY_PROPORTIONS = {
  "pyramid_stairs": 0.125,
  "pyramid_stairs_inv": 0.125,
  "hf_pyramid_slope": 0.125,
  "hf_pyramid_slope_inv": 0.125,
  "random_rough": 0.25,
  "wave_terrain": 0.25,
}


@dataclass
class _ForwardGridPatternCfg(GridPatternCfg):
  x_offset: float = 0.7

  def generate_rays(self, mj_model, device):
    offsets, directions = super().generate_rays(mj_model, device)
    offsets[:, 0] += self.x_offset
    return offsets, directions


def _attach_depth(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  cfg.observations["actor"].terms.pop("height_scan")

  camera = CameraSensorCfg(
    name="front_depth",
    parent_body="robot/base_link",
    pos=_DEPTH_POSITION,
    quat=_DEPTH_QUATERNION,
    width=87,
    height=58,
    fovy=58.0,
    data_types=("depth",),
    use_textures=True,
    use_shadows=False,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (camera,)
  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      "front_depth": ObservationTermCfg(
        func=mdp.camera_depth,
        params={"sensor_name": "front_depth", "near": 0.3, "far": 3.0},
        noise=GaussianNoiseCfg(mean=0.0, std=_CAMERA_NOISE_STD, operation="add"),
        clip=(-0.5, 0.5),
        delay_min_lag=7,
        delay_max_lag=7,
        delay_per_env=False,
      ),
    },
    # CW-46-01: corruption stays on in train AND scored play/evaluation, so the
    # teacher and both students always consume the realized noisy image.
    enable_corruption=True,
    concatenate_terms=True,
  )

  scan = RayCastSensorCfg(
    name="forward_terrain_scan",
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw",
    pattern=_ForwardGridPatternCfg(size=(3.0, 3.0), resolution=0.1),
    max_distance=5.0,
    exclude_parent_body=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (scan,)
  cfg.observations["critic"].terms["forward_height_scan"] = ObservationTermCfg(
    func=envs_mdp.height_scan,
    params={"sensor_name": "forward_terrain_scan"},
    scale=1 / scan.max_distance,
    delay_min_lag=0,
    delay_max_lag=0,
  )

  return cfg


def unitree_go2_rough_g1cmd_depth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Build the mixed recipe A grid with proprio, privileged critic and depth."""
  cfg = _attach_depth(unitree_go2_rough_g1cmd_mixed_env_cfg(play=play))
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  assert set(generator.sub_terrains) == set(_FAMILY_PROPORTIONS)
  # Terrain cfgs originate in shared module-level templates; balance only this
  # env's copies so registered expert configs retain their historical values.
  generator.sub_terrains = copy.deepcopy(generator.sub_terrains)
  for name, proportion in _FAMILY_PROPORTIONS.items():
    generator.sub_terrains[name].proportion = proportion
  return cfg


def unitree_go2_stairs_g1cmd_depth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Build recipe A on its native stairs-only terrain grid with depth."""
  return _attach_depth(unitree_go2_stairs_g1cmd_env_cfg(play=play))
