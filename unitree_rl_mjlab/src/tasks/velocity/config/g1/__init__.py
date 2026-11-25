"""Gym registration for the Unitree G1 (29-DoF) velocity tracking tasks.

Registers flat, rough, pyramid, and inverted-pyramid terrain variants plus a
proprioception-only ("blind") rough walker, and constrained ("Safe") variants that
add a cost manager for the external safe-RL trainer. (Adapted from the upstream
karam docstring convention; upstream's ``Unitree-G1-Parkour`` task is not adopted
here — see .agent/references/karam-sync-ledger.md.)
"""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_inverted_pyramid_env_cfg,
  unitree_g1_pyramid_env_cfg,
  unitree_g1_random_rough_clean_env_cfg,
  unitree_g1_random_rough_env_cfg,
  unitree_g1_random_rough_noisy_env_cfg,
  unitree_g1_random_rough_noisy2_env_cfg,
  unitree_g1_rough_blind_env_cfg,
  unitree_g1_rough_env_cfg,
  unitree_g1_rough_noisy_student_env_cfg,
  unitree_g1_slopes_clean_env_cfg,
  unitree_g1_slopes_env_cfg,
  unitree_g1_slopes_noisy_env_cfg,
  unitree_g1_slopes_noisy2_env_cfg,
  unitree_g1_stairs_clean_env_cfg,
  unitree_g1_stairs_env_cfg,
  unitree_g1_stairs_noisy_env_cfg,
  unitree_g1_stairs_noisy2_env_cfg,
  unitree_g1_waves_clean_env_cfg,
  unitree_g1_waves_env_cfg,
  unitree_g1_waves_noisy_env_cfg,
  unitree_g1_waves_noisy2_env_cfg,
)
from .rl_cfg import unitree_g1_ppo_runner_cfg
from .safe_env_cfgs import (
  unitree_g1_flat_safe_env_cfg,
  unitree_g1_inverted_pyramid_safe_env_cfg,
  unitree_g1_pyramid_safe_env_cfg,
  unitree_g1_rough_safe_env_cfg,
)

register_mjlab_task(
  task_id="Unitree-G1-Rough",
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Flat",
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Stairs",
  env_cfg=unitree_g1_stairs_env_cfg(),
  play_env_cfg=unitree_g1_stairs_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Stairs-Noisy",
  env_cfg=unitree_g1_stairs_noisy_env_cfg(),
  play_env_cfg=unitree_g1_stairs_noisy_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Rough-NoisyStudent",
  env_cfg=unitree_g1_rough_noisy_student_env_cfg(),
  play_env_cfg=unitree_g1_rough_noisy_student_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Stairs-Noisy2",
  env_cfg=unitree_g1_stairs_noisy2_env_cfg(),
  play_env_cfg=unitree_g1_stairs_noisy2_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Slopes",
  env_cfg=unitree_g1_slopes_env_cfg(),
  play_env_cfg=unitree_g1_slopes_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-RandomRough",
  env_cfg=unitree_g1_random_rough_env_cfg(),
  play_env_cfg=unitree_g1_random_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Waves",
  env_cfg=unitree_g1_waves_env_cfg(),
  play_env_cfg=unitree_g1_waves_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Slopes-Noisy",
  env_cfg=unitree_g1_slopes_noisy_env_cfg(),
  play_env_cfg=unitree_g1_slopes_noisy_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-RandomRough-Noisy",
  env_cfg=unitree_g1_random_rough_noisy_env_cfg(),
  play_env_cfg=unitree_g1_random_rough_noisy_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Waves-Noisy",
  env_cfg=unitree_g1_waves_noisy_env_cfg(),
  play_env_cfg=unitree_g1_waves_noisy_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# The mode axis, completed 2026-08-18 (item I1). Four terrain families x four
# observation modes = 16 specialist registrations:
#
#   <family>          iid Unoise(+-0.1) on the actor scan -- THE HEADLINE CONTRACT
#   <family>-Clean    no actor scan noise at all          -- diagnostic reference
#   <family>-Noisy    v1, the memoryless FFS error model  -- comparison mode
#   <family>-Noisy2   v2, temporally persistent           -- comparison mode
#
# The bare id carries noise. That is deliberate and it is why the `-Clean` suffix
# exists: "clean" used to name the Unoise mode, which says the opposite of what it
# does. See .agent/decisions.md 2026-08-18 (D19).

register_mjlab_task(
  task_id="Unitree-G1-Slopes-Noisy2",
  env_cfg=unitree_g1_slopes_noisy2_env_cfg(),
  play_env_cfg=unitree_g1_slopes_noisy2_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-RandomRough-Noisy2",
  env_cfg=unitree_g1_random_rough_noisy2_env_cfg(),
  play_env_cfg=unitree_g1_random_rough_noisy2_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Waves-Noisy2",
  env_cfg=unitree_g1_waves_noisy2_env_cfg(),
  play_env_cfg=unitree_g1_waves_noisy2_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Stairs-Clean",
  env_cfg=unitree_g1_stairs_clean_env_cfg(),
  play_env_cfg=unitree_g1_stairs_clean_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Slopes-Clean",
  env_cfg=unitree_g1_slopes_clean_env_cfg(),
  play_env_cfg=unitree_g1_slopes_clean_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-RandomRough-Clean",
  env_cfg=unitree_g1_random_rough_clean_env_cfg(),
  play_env_cfg=unitree_g1_random_rough_clean_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Waves-Clean",
  env_cfg=unitree_g1_waves_clean_env_cfg(),
  play_env_cfg=unitree_g1_waves_clean_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Pyramid",
  env_cfg=unitree_g1_pyramid_env_cfg(),
  play_env_cfg=unitree_g1_pyramid_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Inverted-Pyramid",
  env_cfg=unitree_g1_inverted_pyramid_env_cfg(),
  play_env_cfg=unitree_g1_inverted_pyramid_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Proprioception-only ("blind") rough walker: rough terrain robustness with a 98-D
# actor obs identical to the flat walker, for use as a drop-in low-level controller
# in hierarchical navigation (proprio-only PreTrainedPolicyAction).
register_mjlab_task(
  task_id="Unitree-G1-Rough-Blind",
  env_cfg=unitree_g1_rough_blind_env_cfg(),
  play_env_cfg=unitree_g1_rough_blind_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Safe (constrained) variants: same env config plus a cost config. Trained with
# the external safe-RL trainer (e.g. P3O); under the in-repo PPO trainer the cost
# config is ignored, so they behave like the plain variants.
register_mjlab_task(
  task_id="Unitree-G1-Rough-Safe",
  env_cfg=unitree_g1_rough_safe_env_cfg(),
  play_env_cfg=unitree_g1_rough_safe_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Flat-Safe",
  env_cfg=unitree_g1_flat_safe_env_cfg(),
  play_env_cfg=unitree_g1_flat_safe_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Pyramid-Safe",
  env_cfg=unitree_g1_pyramid_safe_env_cfg(),
  play_env_cfg=unitree_g1_pyramid_safe_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-Inverted-Pyramid-Safe",
  env_cfg=unitree_g1_inverted_pyramid_safe_env_cfg(),
  play_env_cfg=unitree_g1_inverted_pyramid_safe_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# scaldp arm C (env-side teacherbox). Registered only where the parent repo's generated
# box file is present and matches the live torque fraction, so a standalone checkout or
# an action-authority sweep keeps importing every other task unchanged.
from . import envside_box as _envside_box

if _envside_box.box_path().is_file():
  try:
    _envside_record = _envside_box.load_box()
  except ValueError as _envside_error:
    print(f"[unitree_rl_mjlab] {_envside_box.TASK_ID} not registered: {_envside_error}")
  else:
    register_mjlab_task(
      task_id=_envside_box.TASK_ID,
      env_cfg=_envside_box.unitree_g1_stairs_teacherbox_env_cfg(record=_envside_record),
      play_env_cfg=_envside_box.unitree_g1_stairs_teacherbox_env_cfg(
        play=True, record=_envside_record
      ),
      rl_cfg=unitree_g1_ppo_runner_cfg(),
      runner_cls=VelocityOnPolicyRunner,
    )
