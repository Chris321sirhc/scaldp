"""Humanoid constants.

The classic MuJoCo/IsaacLab "Humanoid": a free-floating torso with a 3-DoF
spine, two 6-DoF legs and two 3-DoF arms (21 hinge joints), driven by 21 torque
motors. Ported into mjlab as an ``EntityCfg`` so it runs GPU-batched under
MuJoCo-Warp and can be dropped onto the same terrains as the Unitree robots.
"""

from pathlib import Path

import mujoco

from mjlab.actuator.xml_actuator import XmlMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF.
##

HUMANOID_XML: Path = Path(__file__).parent / "xmls" / "humanoid.xml"
assert HUMANOID_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(HUMANOID_XML))


##
# Initial state.
##

# Torso height from the MJCF body pos; every joint range contains 0, so the zero
# pose is the standing default the passive joint springs pull back to.
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.282),
  joint_pos={".*": 0.0},
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

# All capsule/sphere geoms collide with the terrain (contype=1 & terrain
# conaffinity=1) but not with each other (conaffinity=0), matching mjlab's
# convention for the Unitree robots. condim=3 overrides the MJCF's frictionless
# condim=1 default.
HUMANOID_COLLISION = CollisionCfg(
  geom_names_expr=(".*",),
  contype=1,
  conaffinity=0,
  condim=3,
  friction=(1.0,),
)

##
# Actuators.
##

# Wrap the 21 XML <motor> actuators (gear 20-120, ctrlrange=[-1,1]) for torque
# control. XmlMotorActuator forwards the effort target straight to ctrl, so the
# joint armature/damping/stiffness defined in the MJCF are preserved unchanged.
HUMANOID_MOTORS = XmlMotorActuatorCfg(target_names_expr=(".*",))

HUMANOID_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(HUMANOID_MOTORS,),
  soft_joint_pos_limit_factor=0.9,
)


def get_humanoid_robot_cfg() -> EntityCfg:
  """Get a fresh Humanoid robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(HUMANOID_COLLISION,),
    spec_fn=get_spec,
    articulation=HUMANOID_ARTICULATION,
  )


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_humanoid_robot_cfg())
  viewer.launch(robot.spec.compile())
