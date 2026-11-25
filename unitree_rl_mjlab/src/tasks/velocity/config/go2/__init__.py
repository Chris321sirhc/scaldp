from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go2_flat_env_cfg,
  unitree_go2_rough_env_cfg,
  unitree_go2_rough_g1cmd_env_cfg,
  unitree_go2_random_rough_g1cmd_clean_env_cfg,
  unitree_go2_random_rough_g1cmd_env_cfg,
  unitree_go2_rough_g1cmd_mixed_env_cfg,
  unitree_go2_rough_g1cmd_mixed_uniform_env_cfg,
  unitree_go2_rough_smooth_env_cfg,
  unitree_go2_slopes_g1cmd_clean_env_cfg,
  unitree_go2_slopes_g1cmd_env_cfg,
  unitree_go2_stairs_clean_env_cfg,
  unitree_go2_stairs_env_cfg,
  unitree_go2_stairs_g1cmd_clean_env_cfg,
  unitree_go2_stairs_g1cmd_env_cfg,
  unitree_go2_waves_g1cmd_clean_env_cfg,
  unitree_go2_waves_g1cmd_env_cfg,
)
from .depth_env_cfg import (
  unitree_go2_rough_g1cmd_depth_env_cfg,
  unitree_go2_stairs_g1cmd_depth_env_cfg,
)
from .depth_rl_cfg import unitree_go2_depth_ppo_runner_cfg
from .depth_rl_cfg import unitree_go2_depth_privileged_ppo_runner_cfg
from .rl_cfg import unitree_go2_ppo_runner_cfg
from .fwdscan_env_cfg import (
  unitree_go2_random_rough_g1cmd_fwdscan_env_cfg,
  unitree_go2_slopes_g1cmd_fwdscan_env_cfg,
  unitree_go2_stairs_g1cmd_fwdscan_env_cfg,
  unitree_go2_waves_g1cmd_fwdscan_env_cfg,
)

register_mjlab_task(
  task_id="Unitree-Go2-Rough",
  env_cfg=unitree_go2_rough_env_cfg(),
  play_env_cfg=unitree_go2_rough_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Same as Unitree-Go2-Rough but with a smoothed speed-command curriculum (ramps
# gradually to a 1.5 m/s ceiling instead of a single jump to 2 m/s that collapsed
# the terrain curriculum). EXPERIMENTAL.
register_mjlab_task(
  task_id="Unitree-Go2-Rough-Smooth",
  env_cfg=unitree_go2_rough_smooth_env_cfg(),
  play_env_cfg=unitree_go2_rough_smooth_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Flat",
  env_cfg=unitree_go2_flat_env_cfg(),
  play_env_cfg=unitree_go2_flat_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Go2 Stairs (H-E27 Phase D): two recipes x two observation modes. Recipe C
# (the unmarked ids) is the upstream Go2 rough recipe restricted to the stairs
# sub-terrains; recipe A (`-G1Cmd`) swaps in our G1 command and curriculum
# settings on top of Go2's own rewards. Modes follow the G1 convention: the
# bare id carries the headline `Unoise` scan noise and `-Clean` is noise-free.
# There is no `-Noisy`/`-Noisy2` (H-E27 decision 3): those corruption models
# are shaped by the G1 reconstructor's measured per-ray error, which has no
# meaning on a Go2 mount.

register_mjlab_task(
  task_id="Unitree-Go2-Stairs",
  env_cfg=unitree_go2_stairs_env_cfg(),
  play_env_cfg=unitree_go2_stairs_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Stairs-Clean",
  env_cfg=unitree_go2_stairs_clean_env_cfg(),
  play_env_cfg=unitree_go2_stairs_clean_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Stairs-G1Cmd",
  env_cfg=unitree_go2_stairs_g1cmd_env_cfg(),
  play_env_cfg=unitree_go2_stairs_g1cmd_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Stairs-G1Cmd-Clean",
  env_cfg=unitree_go2_stairs_g1cmd_clean_env_cfg(),
  play_env_cfg=unitree_go2_stairs_g1cmd_clean_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Recipe A on the other three G1 families (H-E42): the Go2 experts for slopes,
# random rough and waves, named after the G1 family ids. Recipe A only: the
# ratified stairs expert is recipe A, and recipe C has no evaluation contract.
_GO2_G1CMD_FAMILIES = (
  ("Slopes", unitree_go2_slopes_g1cmd_env_cfg, unitree_go2_slopes_g1cmd_clean_env_cfg),
  (
    "RandomRough",
    unitree_go2_random_rough_g1cmd_env_cfg,
    unitree_go2_random_rough_g1cmd_clean_env_cfg,
  ),
  ("Waves", unitree_go2_waves_g1cmd_env_cfg, unitree_go2_waves_g1cmd_clean_env_cfg),
)

for _family, _bare_cfg, _clean_cfg in _GO2_G1CMD_FAMILIES:
  for _suffix, _cfg in (("", _bare_cfg), ("-Clean", _clean_cfg)):
    register_mjlab_task(
      task_id=f"Unitree-Go2-{_family}-G1Cmd{_suffix}",
      env_cfg=_cfg(),
      play_env_cfg=_cfg(play=True),
      rl_cfg=unitree_go2_ppo_runner_cfg(),
      runner_cls=VelocityOnPolicyRunner,
    )

# Forward-height-scan PPO experts (scaldp fwdscan-experts, 2026-10-18).
# Rough is the random_rough specialist, not the mixed-family grid.
_GO2_FWDSCAN_FAMILIES = (
  ("Stairs", unitree_go2_stairs_g1cmd_fwdscan_env_cfg),
  ("Slopes", unitree_go2_slopes_g1cmd_fwdscan_env_cfg),
  ("Rough", unitree_go2_random_rough_g1cmd_fwdscan_env_cfg),
  ("Waves", unitree_go2_waves_g1cmd_fwdscan_env_cfg),
)

for _family, _cfg in _GO2_FWDSCAN_FAMILIES:
  register_mjlab_task(
    task_id=f"Unitree-Go2-{_family}-G1Cmd-FwdScan",
    env_cfg=_cfg(),
    play_env_cfg=_cfg(play=True),
    rl_cfg=unitree_go2_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )

# scaldp H-E47: recipe A on the whole rough grid, the mixed grid a routed
# Candidate A run trains on across the four recipe A experts. Bare id only:
# the run's actor scan carries the headline Unoise, as every expert's did.
register_mjlab_task(
  task_id="Unitree-Go2-Rough-G1Cmd",
  env_cfg=unitree_go2_rough_g1cmd_env_cfg(),
  play_env_cfg=unitree_go2_rough_g1cmd_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# scaldp CR (2026-10-03): the Candidate A student grid as one registered PPO
# task, so the mixed-env PPO expert campaign can name a task id. Four recipe A
# teacher domains, flat out, difficulty 0-1, nconmax 140 (the lifts scaldp's
# mixed builder applies for the student). Bare id: the actor scan carries the
# headline Unoise, as every expert's and both student arms' scans do.
register_mjlab_task(
  task_id="Unitree-Go2-Rough-G1Cmd-Mixed",
  env_cfg=unitree_go2_rough_g1cmd_mixed_env_cfg(),
  play_env_cfg=unitree_go2_rough_g1cmd_mixed_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# CY: matched family allocation for the mixed PPO comparison; same agent.
register_mjlab_task(
  task_id="Unitree-Go2-Rough-G1Cmd-Mixed-Uniform",
  env_cfg=unitree_go2_rough_g1cmd_mixed_uniform_env_cfg(),
  play_env_cfg=unitree_go2_rough_g1cmd_mixed_uniform_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Go2 depth PPO: grouped proprio/camera actor with privileged critic.
register_mjlab_task(
  task_id="Unitree-Go2-Rough-G1Cmd-Depth",
  env_cfg=unitree_go2_rough_g1cmd_depth_env_cfg(),
  play_env_cfg=unitree_go2_rough_g1cmd_depth_env_cfg(play=True),
  rl_cfg=unitree_go2_depth_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Stairs-G1Cmd-Depth",
  env_cfg=unitree_go2_stairs_g1cmd_depth_env_cfg(),
  play_env_cfg=unitree_go2_stairs_g1cmd_depth_env_cfg(play=True),
  rl_cfg=unitree_go2_depth_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# PF2b (privfb): KD-only privileged teacher route. Same depth envs; the actor is
# a plain MLP over the clean critic group (1222), so the produced checkpoint is
# the privileged teacher trudi/supervision loads (loader key privileged_ppo).
# New ids keep the schema-2 depth tasks and their obs_groups/stamp guard
# (scripts/train.py) untouched.
register_mjlab_task(
  task_id="Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
  env_cfg=unitree_go2_stairs_g1cmd_depth_env_cfg(),
  play_env_cfg=unitree_go2_stairs_g1cmd_depth_env_cfg(play=True),
  rl_cfg=unitree_go2_depth_privileged_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Rough-G1Cmd-Depth-Privileged",
  env_cfg=unitree_go2_rough_g1cmd_depth_env_cfg(),
  play_env_cfg=unitree_go2_rough_g1cmd_depth_env_cfg(play=True),
  rl_cfg=unitree_go2_depth_privileged_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# scaldp H-E32 (env-side teacherbox, G1 arm C's pattern on recipe A). Registered
# only where the parent repo's generated box file is present and matches the live
# action scale and keyframe, so a standalone checkout keeps importing every other
# task unchanged.
from . import envside_box as _envside_box

if _envside_box.box_path().is_file():
  try:
    _envside_record = _envside_box.load_box()
  except ValueError as _envside_error:
    print(f"[unitree_rl_mjlab] {_envside_box.TASK_ID} not registered: {_envside_error}")
  else:
    register_mjlab_task(
      task_id=_envside_box.TASK_ID,
      env_cfg=_envside_box.unitree_go2_stairs_g1cmd_teacherbox_env_cfg(record=_envside_record),
      play_env_cfg=_envside_box.unitree_go2_stairs_g1cmd_teacherbox_env_cfg(
        play=True, record=_envside_record
      ),
      rl_cfg=unitree_go2_ppo_runner_cfg(),
      runner_cls=VelocityOnPolicyRunner,
    )
