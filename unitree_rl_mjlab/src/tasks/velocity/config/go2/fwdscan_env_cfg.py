"""Go2 recipe-A environments with a forward terrain scan."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ObjRef, RayCastSensorCfg

from .depth_env_cfg import _ForwardGridPatternCfg
from .env_cfgs import (
  unitree_go2_random_rough_g1cmd_env_cfg,
  unitree_go2_slopes_g1cmd_env_cfg,
  unitree_go2_stairs_g1cmd_env_cfg,
  unitree_go2_waves_g1cmd_env_cfg,
)


def _attach_forward_scan(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Replace both height scans with the same forward grid, clean for critic."""
  scan_name = "forward_terrain_scan"
  scan = RayCastSensorCfg(
    name=scan_name,
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw",
    pattern=_ForwardGridPatternCfg(size=(3.0, 1.0), resolution=0.1),
    max_distance=5.0,
    exclude_parent_body=True,
  )

  # The original sensor is no longer observed. Keep any other sensors intact.
  cfg.scene.sensors = tuple(
    sensor
    for sensor in (cfg.scene.sensors or ())
    if sensor.name != "terrain_scan"
  ) + (scan,)

  actor_scan = cfg.observations["actor"].terms["height_scan"]
  actor_scan.params["sensor_name"] = scan_name
  actor_scan.scale = 1.0 / scan.max_distance

  critic_scan = cfg.observations["critic"].terms["height_scan"]
  critic_scan.params["sensor_name"] = scan_name
  critic_scan.scale = 1.0 / scan.max_distance
  critic_scan.noise = None
  return cfg


def unitree_go2_stairs_g1cmd_fwdscan_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Recipe A on stairs with a forward height scan."""
  return _attach_forward_scan(unitree_go2_stairs_g1cmd_env_cfg(play=play))


def unitree_go2_slopes_g1cmd_fwdscan_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Recipe A on slopes with a forward height scan."""
  return _attach_forward_scan(unitree_go2_slopes_g1cmd_env_cfg(play=play))


def unitree_go2_random_rough_g1cmd_fwdscan_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Recipe A on random rough terrain with a forward height scan."""
  return _attach_forward_scan(unitree_go2_random_rough_g1cmd_env_cfg(play=play))


def unitree_go2_waves_g1cmd_fwdscan_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Recipe A on waves with a forward height scan."""
  return _attach_forward_scan(unitree_go2_waves_g1cmd_env_cfg(play=play))
