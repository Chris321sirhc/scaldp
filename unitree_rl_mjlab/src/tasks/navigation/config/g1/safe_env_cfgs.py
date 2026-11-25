"""Safe (constrained) navigation env configs for Unitree G1.

Attaches a single "do not fall" constraint to the navigation env cfg: cost ``1.0``
on the step the robot falls over (same condition as the ``fell_over`` termination)
with ``cost_limit=0.0``. ``scale_costs_by_dt=False`` keeps it a discrete ``1.0``
per fall rather than a dt-scaled fraction.
"""

from __future__ import annotations

import math

from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.envs import ManagerBasedSafeRlEnvCfg, as_safe_rl_cfg
from src.managers.cost_manager import CostTermCfg
from src.tasks.navigation.mdp import costs as cost_mdp

from .env_cfgs import (
  unitree_g1_nav_flat_env_cfg,
  unitree_g1_nav_obstacles_collision_env_cfg,
  unitree_g1_nav_obstacles_env_cfg,
)

# Must match the ``fell_over`` termination's limit_angle in navigation_env_cfg.
_FALL_LIMIT_ANGLE = math.radians(70.0)


def g1_navigation_costs() -> dict[str, CostTermCfg]:
  """Single constraint: falling is not allowed (cost 1.0 per fall, budget 0)."""
  return {
    "fall": CostTermCfg(
      func=cost_mdp.fall_cost,
      weight=1.0,
      cost_limit=0.0,
      params={
        "limit_angle": _FALL_LIMIT_ANGLE,
        "asset_cfg": SceneEntityCfg("robot"),
      },
    ),
  }


def unitree_g1_nav_flat_safe_env_cfg(play: bool = False) -> ManagerBasedSafeRlEnvCfg:
  """G1 flat navigation cfg + fall-cost constraint."""
  return as_safe_rl_cfg(
    unitree_g1_nav_flat_env_cfg(play=play),
    g1_navigation_costs(),
    scale_costs_by_dt=False,
  )


def unitree_g1_nav_obstacles_safe_env_cfg(
  play: bool = False,
) -> ManagerBasedSafeRlEnvCfg:
  """G1 obstacle navigation cfg + fall-cost constraint."""
  return as_safe_rl_cfg(
    unitree_g1_nav_obstacles_env_cfg(play=play),
    g1_navigation_costs(),
    scale_costs_by_dt=False,
  )


def g1_navigation_collision_costs() -> dict[str, CostTermCfg]:
  """Two constraints: do not fall (budget 0) and a small collision budget.

  The ``collision`` term reads the ``obstacle_collision`` contact sensor and
  counts substeps where a leg link pushes into an obstacle above the force
  threshold.

  ``cost_limit`` rationale: a strict 0.0 collision budget pins the P3O penalty
  factor kappa at its max permanently (every episode has some contact, so it is
  always a "violation"), which -- combined with the harsh -200 fall penalty --
  destabilised training: across runs #2-#4 the policy reliably reached a good,
  safe region (reward ~+7, distance ~1.5m, falls ~0, collision-cost ~2-3) then
  DIVERGED into a falling/colliding attractor and never recovered. A small,
  achievable budget (2.0 ~ the collision-cost the good policy already operates
  at) lets kappa decay when collisions are low, settling at a stable equilibrium
  instead of pinning at max, so training holds the good region. Falls keep a
  strict 0 budget (the good policy already achieves ~0 falls).

  NOTE (run #13 diagnosis): the collision cost sits at ~3-8/episode all run, never
  reaching 2.0, so the PPOL_PID multiplier saturates at lambda_max and pins -> the
  policy goes timid and at_goal collapses. The fix is NOT to relax the budget
  (that just permits more collisions); it is to remove the SOURCE of the
  unavoidable collisions so cost ~2.0 becomes genuinely achievable. See the
  goal/obstacle-overlap investigation in [[safe-nav-p3o-tuning]].
  """
  costs = g1_navigation_costs()
  costs["collision"] = CostTermCfg(
    func=cost_mdp.obstacle_collision_cost,
    weight=1.0,
    # Budget lowered 2.0 -> 0.5. A headless measurement of the iter18 policy
    # (scripts/measure_collision.py) showed the collision cost sat at ~1.54/episode
    # -- just UNDER the old 2.0 budget -- so the multiplier stayed at 0 and the
    # constraint applied no avoidance pressure: budget 2.0 literally permitted ~1.5
    # hard (>10 N) leg-obstacle contacts per episode (what looks like "always
    # colliding" in the viewer, even though the robot never falls). Goals sit on
    # clear flat patches (>=0.6 m from obstacles), so collision-free routing is
    # feasible; tightening the budget activates the multiplier and forces the
    # policy to route AROUND obstacles rather than clip through them.
    cost_limit=0.5,
    params={"sensor_name": "obstacle_collision", "force_threshold": 10.0},
  )
  # Speed-limit constraint: keep the velocity command the high-level policy sends
  # to the FROZEN low-level walker inside the range the walker was trained on
  # (vx in [0,1.0] m/s, |yaw| in [0,1.0] rad/s). The policy samples an
  # unconstrained Gaussian, so without this it commands speeds far larger than
  # the walker's action space and the walker collapses (the failure mode the user
  # observed).
  #
  # This is a SOFT, LOW-PRIORITY limit -- NOT a hard one:
  #  - weight 0.5 (< the fall/collision weights of 1.0): falling and hitting
  #    obstacles matter more than briefly over-speeding, so the speed limit must
  #    not dominate the other constraints.
  #  - cost_limit 2.0 (not 0.0): a strict 0-budget pinned the multiplier at
  #    lambda_max=5 (run #16: integral wound up to ~12, at_goal collapsed
  #    0.83->0.31, falls up) -- the robot cannot reach a ~2m goal within the 12s
  #    episode if it can NEVER touch the limit, so reaching it occasionally is
  #    fine. A 2.0 budget (the level the policy naturally operates at) lets the
  #    multiplier de-saturate and still penalises GROSS out-of-range commands
  #    (the ~3 m/s sprint-and-collapse blows far past it).
  # Order matters: cost_limits/lambdas are indexed in this dict's order
  # (fall, collision, velocity) -- the trainer config's lambda_init must have one
  # entry per constraint.
  costs["velocity"] = CostTermCfg(
    func=cost_mdp.velocity_command_limit_cost,
    weight=0.5,
    cost_limit=2.0,
    params={"max_lin_speed": 1.0, "max_ang_speed": 1.0},
  )
  return costs


def unitree_g1_nav_obstacles_safe_collision_env_cfg(
  play: bool = False,
) -> ManagerBasedSafeRlEnvCfg:
  """G1 obstacle navigation cfg + fall-cost and obstacle-collision constraints."""
  return as_safe_rl_cfg(
    unitree_g1_nav_obstacles_collision_env_cfg(play=play),
    g1_navigation_collision_costs(),
    scale_costs_by_dt=False,
  )
