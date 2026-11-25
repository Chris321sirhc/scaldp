"""Navigation depth-collection env (G11 Phase 2, P2.2).

The nav counterpart of ``collect_env_cfg`` (locomotion). Builds a trained-nav env
(flat or cluttered-obstacle) and attaches the same forward torso depth camera so a
frozen HIGH-LEVEL nav policy can act while depth renders each step. The recorder
(``scripts/collect_expert.py --task-family navigation``) loads the nav policy, feeds
it the full ``actor`` obs it was trained on (goal + proprio [+ privileged
``height_scan`` on obstacles]), and logs ``(depth, state, action)`` where:

* ``state`` — the nav obs the depth policy will consume: goal + proprio, i.e. the
  ``actor`` group with the privileged ``height_scan`` stripped (9-D). On flat there
  is no scan, so ``state == actor``. This mirrors the Phase-1 teacher/actor split:
  depth REPLACES the privileged scan.
* ``camera`` — forward depth image ``(1, 58, 87)``, identical to the locomotion
  collector and the perception/distill env.
* action (recorded by the recorder, not an obs group) — the high-level velocity
  command ``policy(obs)`` (3-D). The end-to-end joint-target variant is a recorder
  switch, not an env change.

Nav runs at ``decimation=40`` (~5 Hz control), so the depth latency is set in nav
control steps, NOT the locomotion 50-Hz value (see ``_NAV_DEPTH_LATENCY_STEPS``).

Nothing new is registered; the recorder instantiates this factory directly.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg
from src.tasks.velocity import mdp

# Reuse the exact PHP-mirrored depth constants from the distill env (same camera the
# locomotion collector renders), so nav depth is byte-compatible with Phase 1.
from src.tasks.velocity.config.g1_perception.distill_env_cfg import (
  _DEPTH_FAR,
  _DEPTH_HEIGHT,
  _DEPTH_NEAR,
  _DEPTH_WIDTH,
)
from src.tasks.navigation.config.g1.env_cfgs import (
  unitree_g1_nav_flat_env_cfg,
  unitree_g1_nav_obstacles_collision_env_cfg,
  unitree_g1_nav_obstacles_env_cfg,
)

# terrain -> nav env factory. Both take (play, policy_path); the low-level walker is
# resolved from G1_VELOCITY_POLICY_PATH (env var) by the nav factory's default.
_NAV_ENV_CFG = {
  "flat": unitree_g1_nav_flat_env_cfg,
  "obstacles": unitree_g1_nav_obstacles_env_cfg,
}

TERRAINS = tuple(_NAV_ENV_CFG)

# The high-level nav policy consumes the full ``actor`` group; the recorded student
# ``state`` is that group minus the privileged scan.
EXPERT_GROUP = "actor"
STATE_GROUP = "state"

# Depth latency in NAV control steps. The locomotion env uses 7 steps @ 50 Hz
# (~0.14 s). At nav's ~5 Hz a 7-step lag would be ~1.4 s (absurd); 1 step (~0.2 s)
# is the closest in-real-time match without dropping latency entirely.
_NAV_DEPTH_LATENCY_STEPS = 1


def nav_collect_env_cfg(
  terrain: str,
  low_level_policy_path: str | None = None,
  play: bool = False,
  episode_length_s: float | None = 12.0,
  nconmax: int | None = 512,
  passive_leg_collision_sensor: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Build the nav depth-collection env for one ``terrain``.

  Args:
    terrain: ``flat`` or ``obstacles``.
    low_level_policy_path: The frozen low-level walker (run dir) passed to the nav
      factory's ``PreTrainedPolicyActionCfg``. Passed EXPLICITLY (not via the
      ``G1_VELOCITY_POLICY_PATH`` env var) because the nav factory freezes its
      env-var default at import time. ``None`` falls back to that import-time default.
    play: Keep ``False`` for collection — the ``play`` terrain is a denser
      (num_obstacles 40 vs 20), OOD eval course; collection wants the
      training-distribution terrain the nav policy was trained on. ``num_envs`` are
      independent batched replicas, so no robot-robot collisions from sharing tiles.
    episode_length_s: Finite episode so the recorder gets clean per-episode
      boundaries. The nav base sets 12 s with one goal per episode (resample ==
      episode length). ``None`` keeps the base value.
    nconmax: Per-env contact-buffer cap (raised for contact-heavy obstacle rollouts,
      as in the locomotion collector). ``None`` keeps the base value.
    passive_leg_collision_sensor: On obstacle terrain, attach the existing
      ``obstacle_collision`` contact sensor without adding costs, rewards, or
      terminations. Intended for paired Stage-1 evaluation only.
  """
  if terrain not in _NAV_ENV_CFG:
    raise ValueError(f"unknown nav terrain {terrain!r}; expected one of {TERRAINS}")

  factory = (
    unitree_g1_nav_obstacles_collision_env_cfg
    if terrain == "obstacles" and passive_leg_collision_sensor
    else _NAV_ENV_CFG[terrain]
  )
  cfg = (
    factory(play=play, policy_path=low_level_policy_path)
    if low_level_policy_path is not None
    else factory(play=play)
  )

  if nconmax is not None and cfg.sim.nconmax is not None:
    cfg.sim.nconmax = max(cfg.sim.nconmax, nconmax)

  # Student ``state`` = the nav actor obs (goal + proprio) with the privileged scan
  # removed. On flat there is no ``height_scan`` (pop is a safe no-op).
  cfg.observations[STATE_GROUP] = copy.deepcopy(cfg.observations[EXPERT_GROUP])
  cfg.observations[STATE_GROUP].terms.pop("height_scan", None)

  # Forward depth camera on the torso — identical to the locomotion collector.
  front_depth = CameraSensorCfg(
    name="front_depth",
    parent_body="robot/torso_link",
    pos=(0.0576235, 0.01753, 0.42987),
    quat=(0.6472, 0.2848, -0.2848, -0.6472),
    width=_DEPTH_WIDTH,
    height=_DEPTH_HEIGHT,
    fovy=58.0,
    data_types=("depth",),
    use_textures=True,
    use_shadows=False,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (front_depth,)

  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      "front_depth": ObservationTermCfg(
        func=mdp.camera_depth,
        params={
          "sensor_name": "front_depth",
          "near": _DEPTH_NEAR,
          "far": _DEPTH_FAR,
        },
        delay_min_lag=_NAV_DEPTH_LATENCY_STEPS,
        delay_max_lag=_NAV_DEPTH_LATENCY_STEPS,
        delay_per_env=False,
      ),
    },
    enable_corruption=False,
    concatenate_terms=True,
  )

  if episode_length_s is not None:
    cfg.episode_length_s = episode_length_s

  return cfg
