"""Gym registration for the classic forward-run tasks.

Registers ``Ant-Flat`` and ``Humanoid-Flat`` (training), plus per-robot test
variants ``*-Ramp`` (flat + ramps), ``*-Gravity`` (randomized gravity), and
``*-Rough`` (procedural rough terrain). The test variants share the flat env's
obs/rewards/actions, so a flat-trained policy loads on any of them directly.
"""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner

from .env_cfgs import (
  ant_flat_env_cfg,
  ant_gravity_env_cfg,
  ant_ramp_env_cfg,
  ant_rough_env_cfg,
  humanoid_flat_env_cfg,
  humanoid_gravity_env_cfg,
  humanoid_ramp_env_cfg,
  humanoid_rough_env_cfg,
)
from .rl_cfg import ant_ppo_runner_cfg, humanoid_ppo_runner_cfg

register_mjlab_task(
  task_id="Ant-Flat",
  env_cfg=ant_flat_env_cfg(),
  play_env_cfg=ant_flat_env_cfg(play=True),
  rl_cfg=ant_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Ant-Ramp",
  env_cfg=ant_ramp_env_cfg(),
  play_env_cfg=ant_ramp_env_cfg(play=True),
  rl_cfg=ant_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ant-Gravity",
  env_cfg=ant_gravity_env_cfg(),
  play_env_cfg=ant_gravity_env_cfg(play=True),
  rl_cfg=ant_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Ant-Rough",
  env_cfg=ant_rough_env_cfg(),
  play_env_cfg=ant_rough_env_cfg(play=True),
  rl_cfg=ant_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Humanoid-Flat",
  env_cfg=humanoid_flat_env_cfg(),
  play_env_cfg=humanoid_flat_env_cfg(play=True),
  rl_cfg=humanoid_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Humanoid-Ramp",
  env_cfg=humanoid_ramp_env_cfg(),
  play_env_cfg=humanoid_ramp_env_cfg(play=True),
  rl_cfg=humanoid_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Humanoid-Gravity",
  env_cfg=humanoid_gravity_env_cfg(),
  play_env_cfg=humanoid_gravity_env_cfg(play=True),
  rl_cfg=humanoid_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Humanoid-Rough",
  env_cfg=humanoid_rough_env_cfg(),
  play_env_cfg=humanoid_rough_env_cfg(play=True),
  rl_cfg=humanoid_ppo_runner_cfg(),
)
