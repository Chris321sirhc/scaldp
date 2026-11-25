# Extending: adapters, environments, and tasks

This is the practical "where do I plug in X" guide. It assumes you've read
[workflow.md](workflow.md) (the manager-based env model and the task registry). All paths
below are inside the `unitree_rl_mjlab/` submodule unless noted; `<family>` is `velocity`,
`tracking`, `classic` (the Ant tasks), or `navigation`.

There are three things you'll typically change, in increasing scope:

1. **Add/modify an adapter** — a single MDP term function (a new observation, reward, etc.).
2. **Create/modify an environment** — assemble those terms into a task config.
3. **Register a task / add a robot** — make a new configuration runnable by ID.

---

## 1. Adapters = MDP term functions

An "adapter" in this codebase is a **plain function** consumed by a manager term. Every
observation, reward, termination, event, command, and curriculum term ultimately calls one.

### The contract

A term function takes the env plus keyword `params` and returns a per-env tensor:

```python
def foot_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # (num_envs, num_sites)
```

— from `src/tasks/velocity/mdp/observations.py`. The first arg is always `env`; remaining
args are filled from the term's `params` dict. Observations/rewards return shape
`(num_envs, ...)`; terminations return a boolean `(num_envs,)`.

### Where each adapter lives, and where to wire it

MDP functions live in `src/tasks/<family>/mdp/` and are re-exported by
`src/tasks/<family>/mdp/__init__.py`. That `__init__` does
`from mjlab.envs.mdp import *` first (so mjlab's built-in terms are available under the
same `mdp.` namespace), then `from .observations import *`, `from .rewards import *`, etc.
The env cfg imports the package as `import src.tasks.<family>.mdp as mdp` and references
functions as `func=mdp.<name>`.

| Manager | Term type | Add the function to | Referenced from cfg as |
|---|---|---|---|
| Observations | `ObservationTermCfg` | `mdp/observations.py` | `ObservationTermCfg(func=mdp.foo, params=...)` |
| Rewards | `RewardTermCfg` | `mdp/rewards.py` | `RewardTermCfg(func=mdp.foo, weight=..., params=...)` |
| Terminations | `TerminationTermCfg` | `mdp/terminations.py` | `TerminationTermCfg(func=mdp.foo, ...)` |
| Commands | `CommandTermCfg` | `mdp/velocity_command.py` (or mjlab builtins) | `commands["twist"] = ...CommandCfg(...)` |
| Curriculum | `CurriculumTermCfg` | `mdp/curriculums.py` | `CurriculumTermCfg(func=mdp.foo, params=...)` |
| Events | `EventTermCfg` | mjlab builtins / `mjlab.envs.mdp.dr` | `EventTermCfg(func=..., mode=..., params=...)` |
| Metrics | `MetricsTermCfg` | `mdp/` (e.g. `mean_action_acc`) | `MetricsTermCfg(func=mdp.foo)` |

The velocity `mdp/` package has grown beyond this table for the specialist and
perception lanes: `camera.py`, `costs.py`, `routing.py`, and
`specialist_action.py` now export alongside the modules above (the `__init__.py`
re-export chain picks them up the same way).

### Add a new observation (worked example)

1. Write the function in `src/tasks/velocity/mdp/observations.py` following the contract
   above. Add a docstring and type hints; keep it batched (operate on `num_envs` at once).
2. It's auto-exported by the package's `__init__.py` (`from .observations import *`) — no
   manual export needed if it's a top-level `def`.
3. Reference it from the env cfg. To make it deployable, add it to the **actor** group; if
   it relies on privileged/sim-only state, add it to the **critic** group only:

   ```python
   actor_terms["my_signal"] = ObservationTermCfg(
     func=mdp.my_signal,
     params={"sensor_name": "terrain_scan"},
     noise=Unoise(n_min=-0.1, n_max=0.1),   # corruption on the actor path
     scale=1.0,
   )
   ```

Adding a **reward** is the same shape: write `def my_penalty(env, ...) -> torch.Tensor`
in `mdp/rewards.py`, then add a `RewardTermCfg(func=mdp.my_penalty, weight=-0.5,
params=...)` to the `rewards` dict. The `feet_clearance` / `self_collision_cost` terms in
`velocity_env_cfg.py` and `config/g1/env_cfgs.py` are good patterns to copy.

---

## 2. Create or modify an environment

Environments are built with a **factory + per-robot override** pattern, not by editing one
giant config.

- `src/tasks/velocity/velocity_env_cfg.py::make_velocity_env_cfg()` builds a **base**
  `ManagerBasedRlEnvCfg` with sensible defaults for all managers.
- Each `src/tasks/velocity/config/<robot>/env_cfgs.py` defines functions that call the
  factory and **mutate** the result for that robot/variant. For G1:
  - `unitree_g1_rough_env_cfg(play=False)` swaps in the G1 robot
    (`cfg.scene.entities = {"robot": get_g1_robot_cfg()}`), points the terrain scanner at
    the pelvis, adds foot-ground/self-collision contact sensors, sets the action scale,
    tunes reward params (`pose`, `foot_clearance`, ...), and adds a `self_collisions`
    reward.
  - `unitree_g1_flat_env_cfg(play=False)` **reuses** the rough config, then switches to a
    plane, drops the terrain scan + `height_scan` observation, and disables the terrain
    curriculum.

### The fresh-object rule (important)

Every config constructor must **return a new object graph**. Call the factory inside the
function (don't share a module-level cfg), and build a variant by *calling another
constructor* rather than aliasing its result. Sharing mutable terrain/sensor/term configs
across tasks causes one task's tweaks to leak into another. The flat-from-rough pattern
above is the model: it calls `unitree_g1_rough_env_cfg(play=play)` to get a fresh graph,
then mutates that copy.

### Modifying an existing task

Edit the relevant `config/<robot>/env_cfgs.py` function. You're mutating a normal Python
object, so you can:

```python
cfg.rewards["foot_clearance"].weight = -2.0           # retune a term
cfg.rewards["my_new_term"] = RewardTermCfg(func=mdp.my_penalty, weight=-0.5, params={...})
del cfg.observations["actor"].terms["height_scan"]    # remove a term
cfg.commands["twist"].ranges.lin_vel_x = (-1.0, 2.0)  # widen a command range
```

For quick experiments you don't even need to edit code — override via tyro on the CLI
(`--env.rewards.foot_clearance.weight=-2.0`). Edit the config when the change is permanent.

### Add a new task *variant* for an existing robot

Add a new constructor in `env_cfgs.py` (e.g. `unitree_g1_stairs_env_cfg(play=False)`) that
calls the factory or an existing constructor and applies your changes, then register it
under a **new task ID** (next section). Leave existing baselines (`Unitree-G1-Rough`,
`Unitree-G1-Flat`) untouched so comparisons stay valid.

### Terrain envs (swapping the terrain generator)

A task's terrain lives at `cfg.scene.terrain` (a `TerrainEntityCfg`). For procedural
terrain it carries a `terrain_generator: TerrainGeneratorCfg`; for a flat plane the
generator is `None` and `terrain_type = "plane"` (what `unitree_g1_flat_env_cfg` does).

A `TerrainGeneratorCfg` lays out a **grid of sub-terrain tiles**:

- `sub_terrains` — a `dict[str, SubTerrainCfg]`. One entry = a *single-type* terrain
  (e.g. the two pyramid tasks); several entries with `proportion` weights = a **mix**
  (what `ROUGH_TERRAINS_CFG` does for `Unitree-G1-Rough`).
- `num_rows` = **difficulty** levels; `num_cols` = **variants** at each level.
- `curriculum=True` assigns harder rows as the policy improves (the `terrain_levels`
  curriculum term). Each sub-terrain's `function(difficulty, ...)` interpolates its
  hard params by difficulty — e.g. `BoxPyramidStairsTerrainCfg` interpolates
  `step_height_range` from min (row 0) to max (last row).

The primitives ship with mjlab (only inside the installed package / container image, not
on the host) under `mjlab/terrains/`, re-exported from `mjlab.terrains`:

- `primitive_terrains.py` — `BoxPyramidStairsTerrainCfg`
  (`step_height_range`, `step_width`, `platform_width`, `border_width`, `holes`),
  `BoxInvertedPyramidStairsTerrainCfg` (subclass — pit instead of peak),
  `BoxFlatTerrainCfg`, `BoxOpenStairsTerrainCfg`, `BoxRandomStairsTerrainCfg`,
  stepping-stones / beams / grids, plus heightfield variants (`HfPyramidSlopedTerrainCfg`,
  `HfRandomUniformTerrainCfg`, …).
- `terrain_generator.py` — `TerrainGeneratorCfg` (`size`, `border_width`, `num_rows`,
  `num_cols`, `curriculum`, `add_lights`, `color_scheme`, `sub_terrains`).
- `config.py` — `ROUGH_TERRAINS_CFG` (the rough mix) and `ALL_TERRAINS_CFG` (one tile per
  primitive — a good reference for per-primitive params).

**Recipe: reuse rough, then swap the generator.** Build on
`unitree_g1_rough_env_cfg` (not flat) so the pelvis height-scan sensor and the
`height_scan` actor/critic observations stay valid, then replace just the generator with a
single sub-terrain. Honor the **fresh-object rule**: construct a new `TerrainGeneratorCfg`
(and sub-terrain) on every call so mutations never leak between tasks.

```python
from mjlab.terrains import TerrainGeneratorCfg, BoxPyramidStairsTerrainCfg

def unitree_g1_pyramid_env_cfg(play: bool = False):
  cfg = unitree_g1_rough_env_cfg(play=play)        # inherit robot/sensors/rewards
  gen = TerrainGeneratorCfg(
    size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20, add_lights=True,
    sub_terrains={"pyramid_stairs": BoxPyramidStairsTerrainCfg(
      proportion=1.0, step_height_range=(0.0, 0.2),  # interpolated by difficulty
      step_width=0.3, platform_width=3.0, border_width=1.0)},
  )
  if play:                                           # mirror rough's play overrides
    gen.curriculum = False
    gen.num_cols, gen.num_rows, gen.border_width = 5, 5, 10.0
  else:
    gen.curriculum = True
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = gen          # replace the rough mix
  return cfg
```

`config/g1/env_cfgs.py` does exactly this for `Unitree-G1-Pyramid` and
`Unitree-G1-Inverted-Pyramid` (sharing a `_g1_single_terrain_env_cfg(inverted)` helper).
To **eyeball** a generator before training, use `scripts/visualize_terrain.py` (a Viser
viewer that renders a difficulty grid of any `TerrainGeneratorCfg`).

---

## 3. Register a task / add a robot

### Register a task

Tasks become runnable only when `register_mjlab_task(...)` is called in a
`config/<robot>/__init__.py` that the importer picks up. Pattern (from
`config/g1/__init__.py`):

```python
from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from .env_cfgs import unitree_g1_flat_env_cfg, unitree_g1_rough_env_cfg
from .rl_cfg import unitree_g1_ppo_runner_cfg

register_mjlab_task(
  task_id="Unitree-G1-Flat",
  env_cfg=unitree_g1_flat_env_cfg(),            # training cfg
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),  # play/eval overrides
  rl_cfg=unitree_g1_ppo_runner_cfg(),           # RSL-RL PPO runner cfg
  runner_cls=VelocityOnPolicyRunner,            # runner (also exports ONNX on save)
)
```

- `task_id` is the string you pass on the CLI.
- `play_env_cfg` is the same constructor with `play=True` (infinite episode, corruption
  off, randomized terrain — see the `if play:` block in `env_cfgs.py`).
- `rl_cfg` lives in `config/<robot>/rl_cfg.py` (PPO hyperparameters, network sizes,
  `experiment_name`, `max_iterations`). Copy an existing one and adjust.
- `runner_cls` is `VelocityOnPolicyRunner` (velocity) or `MotionTrackingOnPolicyRunner`
  (tracking); both subclass mjlab's runner and export `policy.onnx` on `save`.

After adding the call, `python scripts/list_envs.py` should show the new ID.

### Add a new robot

1. **Assets** — create `src/assets/robots/unitree_<x>/` with a `<x>_constants.py`
   (joint/site/geom names, default pose, action scale) and `xmls/` (the MuJoCo model +
   `scene_<x>.xml`). Mirror an existing robot like `unitree_g1/`.
2. **Config package** — create `src/tasks/velocity/config/<x>/` with:
   - `env_cfgs.py` — `unitree_<x>_rough_env_cfg(play)` / `..._flat_env_cfg(play)` calling
     `make_velocity_env_cfg()` and filling the per-robot blanks the factory leaves (sensor
     frame body, foot site/geom names, action scale, reward `asset_cfg` names, viewer body).
   - `rl_cfg.py` — the PPO runner cfg (set a unique `experiment_name`).
   - `__init__.py` — the `register_mjlab_task(...)` calls.
3. The importer (`src/tasks/__init__.py`) picks up the new package automatically; verify
   with `list_envs.py`, then `make -C containers train ARGS="Unitree-<X>-Flat ..."`.

The blanks the base factory deliberately leaves per-robot (look for `# Set per-robot.`
comments in `velocity_env_cfg.py`): the `terrain_scan` frame body, `foot_height` /
`foot_clearance` / `foot_slip` site names, `body_orientation_l2` / `body_ang_vel`
body names, `foot_friction` geom names, `base_com` body, action `scale`, the `pose`
reward `std_*` dicts, and the viewer `body_name`.

---

## Validating a change

- **Discovery:** `python scripts/list_envs.py` shows your task ID (registration worked).
- **Smoke train:** `make -C containers train ARGS="<Task-ID> --env.scene.num-envs=1024"`
  for a few iterations — confirms the cfg assembles, tensors have compatible shapes, and
  rewards aren't NaN.
- **Play:** `make -C containers play ARGS="<Task-ID> --checkpoint_file=logs/.../model_<it>.pt"`
  to eyeball behavior and confirm ONNX export.
- Keep new public functions type-hinted, docstringed, and (where practical) covered by a
  focused test, per the repo's design constraints.
