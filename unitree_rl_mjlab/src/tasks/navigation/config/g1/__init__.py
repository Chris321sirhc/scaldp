"""Gym registration for the Unitree G1 navigation tasks.

Goal-reaching over a frozen low-level velocity controller (the high-level policy
outputs velocity commands). Registers flat and cluttered-obstacle scenes, plus
constrained ("Safe") variants that add fall/collision cost constraints for the
external safe-RL trainer.
"""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.navigation.rl import NavigationOnPolicyRunner

from .env_cfgs import (
  unitree_g1_nav_flat_env_cfg,
  unitree_g1_nav_obstacles_env_cfg,
  unitree_g1_nav_obstacles_scan_env_cfg,
)
from .rl_cfg import unitree_g1_nav_obstacles_ppo_runner_cfg, unitree_g1_nav_ppo_runner_cfg
from .safe_env_cfgs import (
  unitree_g1_nav_flat_safe_env_cfg,
  unitree_g1_nav_obstacles_safe_collision_env_cfg,
  unitree_g1_nav_obstacles_safe_env_cfg,
)

# --- Goal-reaching navigation ---
register_mjlab_task(
  task_id="Unitree-G1-Nav-Flat",
  env_cfg=unitree_g1_nav_flat_env_cfg(),
  play_env_cfg=unitree_g1_nav_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_nav_ppo_runner_cfg(),
  runner_cls=NavigationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Nav-Obstacles",
  env_cfg=unitree_g1_nav_obstacles_env_cfg(),
  play_env_cfg=unitree_g1_nav_obstacles_env_cfg(play=True),
  rl_cfg=unitree_g1_nav_obstacles_ppo_runner_cfg(),
  runner_cls=NavigationOnPolicyRunner,
)

# Obstacle navigation whose frozen low-level walker also consumes a height-scan, so
# an exteroceptive (rough) velocity policy can serve as the low-level controller.
register_mjlab_task(
  task_id="Unitree-G1-Nav-Obstacles-Scan",
  env_cfg=unitree_g1_nav_obstacles_scan_env_cfg(),
  play_env_cfg=unitree_g1_nav_obstacles_scan_env_cfg(play=True),
  rl_cfg=unitree_g1_nav_obstacles_ppo_runner_cfg(),
  runner_cls=NavigationOnPolicyRunner,
)

# Safe (constrained) variants: same env config plus a "do not fall" cost
# constraint. Trained with the external safe-RL trainer (e.g. P3O); under the
# in-repo PPO trainer the cost config is ignored.
register_mjlab_task(
  task_id="Unitree-G1-Nav-Flat-Safe",
  env_cfg=unitree_g1_nav_flat_safe_env_cfg(),
  play_env_cfg=unitree_g1_nav_flat_safe_env_cfg(play=True),
  rl_cfg=unitree_g1_nav_ppo_runner_cfg(),
  runner_cls=NavigationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Nav-Obstacles-Safe",
  env_cfg=unitree_g1_nav_obstacles_safe_env_cfg(),
  play_env_cfg=unitree_g1_nav_obstacles_safe_env_cfg(play=True),
  rl_cfg=unitree_g1_nav_obstacles_ppo_runner_cfg(),
  runner_cls=NavigationOnPolicyRunner,
)

# Obstacle navigation with an additional obstacle-collision cost constraint
# (fall + collision). Collision is a cost only; terminations are unchanged.
register_mjlab_task(
  task_id="Unitree-G1-Nav-Obstacles-Safe-Collision",
  env_cfg=unitree_g1_nav_obstacles_safe_collision_env_cfg(),
  play_env_cfg=unitree_g1_nav_obstacles_safe_collision_env_cfg(play=True),
  rl_cfg=unitree_g1_nav_obstacles_ppo_runner_cfg(),
  runner_cls=NavigationOnPolicyRunner,
)

# Dedicated PLAY/eval env for the obstacle-collision nav task. Same env, costs,
# and obs/action space as the trained -Safe-Collision task above, but built on
# the compact play terrain (a 1xN obstacle-tile strip) with a FIXED small env
# count -- so a handful of robots stand on their own tiles in a viewable row,
# instead of being scattered across the 10x20 training grid. Load it directly by
# its own task id (no --play flag needed); it carries the trained policy's
# observation/action layout so checkpoints load unchanged.
register_mjlab_task(
  task_id="Unitree-G1-Nav-Obstacles-Play",
  env_cfg=unitree_g1_nav_obstacles_safe_collision_env_cfg(play=True),
  play_env_cfg=unitree_g1_nav_obstacles_safe_collision_env_cfg(play=True),
  rl_cfg=unitree_g1_nav_obstacles_ppo_runner_cfg(),
  runner_cls=NavigationOnPolicyRunner,
)
