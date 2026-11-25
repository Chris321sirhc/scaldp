"""Expert-only depth-collection env (G11 Phase 1, P1.2).

Generalises ``distill_env_cfg``'s three obs groups across the Phase-1 locomotion
terrains so a *frozen* blind or privileged expert can act while a forward torso
depth camera renders each step. There is no student and no DAgger here — the
recorder (``scripts/collect_expert.py``) loads the expert, feeds it the matching
obs group, and logs ``(depth, proprio state, expert action)``.

The env is built from the **matching terrain** base cfg so the expert-facing obs
matches the expert's *training* observation exactly (term order + dim):

* ``teacher`` — proprio + ray-cast ``height_scan`` (privileged; 285-D on the
  terrain variants). An exact copy of the base terrain's actor group *before*
  ``height_scan`` is stripped, so a privileged ``g1_velocity`` checkpoint loads
  and acts in-distribution.
* ``actor`` (blind) — proprio only (``height_scan`` removed; 98-D).
* ``camera`` — forward depth image ``(1, 58, 87)``, always recorded.

``mode`` selects which group the expert consumes (see ``EXPERT_GROUP``):
``blind -> actor`` (98-D), ``privileged -> teacher`` (285-D). ``flat`` has no
``height_scan``, so there ``teacher == actor`` (flat is blind-only anyway).

Nothing new is registered; the recorder instantiates this factory directly.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg
from src.tasks.velocity import mdp
from src.tasks.velocity.config.g1.env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_inverted_pyramid_env_cfg,
  unitree_g1_pyramid_env_cfg,
  unitree_g1_rough_env_cfg,
)

# Reuse the exact PHP-mirrored depth constants from the distill env so the
# collector renders a byte-identical camera group.
from src.tasks.velocity.config.g1_perception.distill_env_cfg import (
  _DEPTH_FAR,
  _DEPTH_HEIGHT,
  _DEPTH_LATENCY_STEPS,
  _DEPTH_NEAR,
  _DEPTH_WIDTH,
)

# terrain -> base velocity env factory (each keeps its own terrain-scan sensor,
# height_scan obs, curriculum, and reward tuning).
_BASE_ENV_CFG = {
  "flat": unitree_g1_flat_env_cfg,
  "rough": unitree_g1_rough_env_cfg,
  "pyramid": unitree_g1_pyramid_env_cfg,
  "inverted": unitree_g1_inverted_pyramid_env_cfg,
}

TERRAINS = tuple(_BASE_ENV_CFG)

# mode -> the obs group the frozen expert consumes.
EXPERT_GROUP = {"blind": "actor", "privileged": "teacher"}
MODES = tuple(EXPERT_GROUP)


def collect_env_cfg(
  terrain: str,
  mode: str = "privileged",
  play: bool = True,
  episode_length_s: float | None = 20.0,
  nconmax: int | None = 512,
) -> ManagerBasedRlEnvCfg:
  """Build the expert-only collection env for one ``(terrain, mode)``.

  Args:
    terrain: One of ``TERRAINS`` (``flat``/``rough``/``pyramid``/``inverted``).
    mode: ``blind`` or ``privileged`` — selects the expert-facing obs group.
    play: Use eval-style overrides (no push/corruption, curriculum off, terrain
      randomised on reset). Recommended for clean expert demonstrations.
    episode_length_s: Override the episode length so episodes terminate and reset
      (``play`` otherwise sets an effectively-infinite horizon). ``None`` keeps
      whatever the base cfg specifies. Default 20 s (1000 control steps @ 50 Hz).
    nconmax: Per-env contact-buffer cap. The rough/pyramid/inverted base cfgs set
      ``nconmax=48``, which overflows on some randomised terrain placements (stairs
      especially) once the robot has many foot/shin contacts. Collection uses few
      envs, so a generous cap is cheap; ``None`` keeps the base cfg's value.
  """
  if terrain not in _BASE_ENV_CFG:
    raise ValueError(f"unknown terrain {terrain!r}; expected one of {TERRAINS}")
  if mode not in EXPERT_GROUP:
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

  cfg = _BASE_ENV_CFG[terrain](play=play)

  # Raise the contact budget so long collection rollouts don't overflow nconmax on
  # contact-heavy terrain (the base cfgs tune this for training, not eval/collect).
  if nconmax is not None and cfg.sim.nconmax is not None:
    cfg.sim.nconmax = max(cfg.sim.nconmax, nconmax)

  # Teacher group = exact copy of the base actor obs (proprio + height_scan on the
  # terrain variants) BEFORE we strip height_scan from the student. Matches the
  # frozen privileged checkpoint (incl. its height_scan noise + term ordering).
  cfg.observations["teacher"] = copy.deepcopy(cfg.observations["actor"])

  # Student actor group: proprio only (safe no-op on flat, which has no scan).
  cfg.observations["actor"].terms.pop("height_scan", None)

  # Forward depth camera on the torso (identical to the distill/perception env).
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
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (front_depth,)

  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      "front_depth": ObservationTermCfg(
        func=mdp.camera_depth,
        params={
          "sensor_name": "front_depth",
          "near": _DEPTH_NEAR,
          "far": _DEPTH_FAR,
        },
        # PHP depth-latency queue: image reaches the consumer 7 control steps late.
        delay_min_lag=_DEPTH_LATENCY_STEPS,
        delay_max_lag=_DEPTH_LATENCY_STEPS,
        delay_per_env=False,
      ),
    },
    enable_corruption=False,
    concatenate_terms=True,
  )

  # Finite episodes so the recorder gets clean per-episode boundaries + resets.
  if episode_length_s is not None:
    cfg.episode_length_s = episode_length_s

  return cfg
