"""Ant constants.

The classic MuJoCo/IsaacLab "Ant": a free-floating spherical torso with four
two-link legs (8 hinge joints), driven by 8 torque motors. Ported into mjlab as
an ``EntityCfg`` so it runs GPU-batched under MuJoCo-Warp and can be dropped onto
the same terrains as the Unitree robots.
"""

from pathlib import Path

import mujoco

from mjlab.actuator.xml_actuator import XmlMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF.
##

ANT_XML: Path = Path(__file__).parent / "xmls" / "ant.xml"
assert ANT_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(ANT_XML))


##
# Initial state.
##

# Matches Gym's ``init_qpos``: torso at 0.75 m, hips centered, ankles splayed so
# each foot rests within its (sign-flipped) joint range.
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.75),
  joint_pos={
    "hip_1": 0.0,
    "ankle_1": 1.0,
    "hip_2": 0.0,
    "ankle_2": -1.0,
    "hip_3": 0.0,
    "ankle_3": -1.0,
    "hip_4": 0.0,
    "ankle_4": 1.0,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

# All capsule/sphere geoms collide with the terrain (contype=1 & terrain
# conaffinity=1) but not with each other (conaffinity=0), matching mjlab's
# convention for the Unitree robots.
ANT_COLLISION = CollisionCfg(
  geom_names_expr=(".*_geom",),
  contype=1,
  conaffinity=0,
  condim=3,
  friction=(1.0,),
)

##
# Actuators.
##

# Wrap the 8 XML <motor> actuators (gear=150, ctrlrange=[-1,1]) for torque
# control. XmlMotorActuator forwards the effort target straight to ctrl, so the
# joint armature/damping defined in the MJCF are preserved unchanged.
ANT_MOTORS = XmlMotorActuatorCfg(
  target_names_expr=("hip_.*", "ankle_.*"),
)

ANT_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(ANT_MOTORS,),
  soft_joint_pos_limit_factor=0.9,
)


def get_ant_robot_cfg() -> EntityCfg:
  """Get a fresh Ant robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(ANT_COLLISION,),
    spec_fn=get_spec,
    articulation=ANT_ARTICULATION,
  )


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_ant_robot_cfg())
  viewer.launch(robot.spec.compile())
