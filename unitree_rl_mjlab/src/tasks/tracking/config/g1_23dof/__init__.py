"""Gym registration for the Unitree G1 (23-DoF) motion tracking tasks.

Reduced-DoF G1 variant. Registers the standard task plus a "No-State-Estimation"
variant that drops privileged root-state observations.
"""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import unitree_g1_23dof_flat_tracking_env_cfg
from .rl_cfg import unitree_g1_23dof_tracking_ppo_runner_cfg

# --- Motion tracking ---
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Tracking",
  env_cfg=unitree_g1_23dof_flat_tracking_env_cfg(),
  play_env_cfg=unitree_g1_23dof_flat_tracking_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-23Dof-Tracking-No-State-Estimation",
  env_cfg=unitree_g1_23dof_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=unitree_g1_23dof_flat_tracking_env_cfg(has_state_estimation=False, play=True),
  rl_cfg=unitree_g1_23dof_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
