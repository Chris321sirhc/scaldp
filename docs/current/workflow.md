# Workflow & mental model

This page explains how `unitree_rl_mjlab` is structured and how a training run flows from
config to checkpoint. For the commands, see the [root README](../../README.md); for changing
the env, see [extending.md](extending.md). For all trainers, datasets, artifacts, and G1
composition contracts, see [`.agent/capabilities.md`](../../.agent/capabilities.md).

## The lifecycle: Train → Play → Sim2Real

```text
   scripts/train.py            scripts/play.py              deploy/ + simulate/
 ┌────────────────┐  model_  ┌──────────────────┐         ┌───────────────────┐
 │ task ID + cfg  │ ──*.pt──▶│ load checkpoint  │         │ C++ FSM controller │
 │  → PPO rollout │          │ and visualize    │         │  on robot / sim    │
 │  (RSL-RL)      │─policy.onnx + metadata───────────────▶│ (host-only)        │
 └────────────────┘          └──────────────────┘         └───────────────────┘
```

The five Python scripts live in `unitree_rl_mjlab/scripts/` and drive the first two
stages; the container resolves them because its workdir is the submodule
(`WORKDIR /workspace/unitree_rl_mjlab`):

| Script | Purpose |
|---|---|
| `train.py` | Train a policy for a task ID with RSL-RL PPO. Writes `model_<it>.pt` checkpoints. |
| `play.py` | Load a checkpoint and run it in the native or Viser viewer. |
| `csv_to_npz.py` | Convert a reference motion CSV → NPZ for motion-imitation (tracking) tasks. |
| `list_envs.py` | Print every registered task ID. |
| `visualize_terrain.py` | Preview the procedural terrain generator. |

The third stage (C++ `deploy/`, `simulate/`) is **not containerized** — it needs a
gamepad/display/robot network and runs on the host. See [capabilities.md](capabilities.md).

## The manager-based environment

mjlab uses an Isaac-Lab-style **manager-based** env. A task is a single
`ManagerBasedRlEnvCfg` object whose fields are *managers*, each a dictionary of typed
**term configs** (`*TermCfg`). The base velocity config,
`src/tasks/velocity/velocity_env_cfg.py::make_velocity_env_cfg()`, is the worked reference.

| Manager (cfg field) | Term type | What it does |
|---|---|---|
| `observations` | `ObservationGroupCfg` → `ObservationTermCfg` | Policy/critic inputs, grouped into `actor` / `critic`. Supports noise, history, scaling. |
| `actions` | `ActionTermCfg` (e.g. `JointPositionActionCfg`) | Maps the policy output to actuator targets. |
| `commands` | `CommandTermCfg` (e.g. `UniformVelocityCommandCfg`) | Task commands sampled per episode (e.g. the `twist` velocity goal). |
| `events` | `EventTermCfg` | Domain randomization / resets / pushes, on `startup` / `reset` / `interval` modes. |
| `rewards` | `RewardTermCfg` | Weighted reward terms summed each step. |
| `terminations` | `TerminationTermCfg` | Episode-end conditions (timeout, fell over). |
| `curriculum` | `CurriculumTermCfg` | Schedules that ramp difficulty (terrain levels, command ranges). |
| `metrics` | `MetricsTermCfg` | Extra logged quantities (not part of the reward). |

Each term references a **function** (`func=...`) plus `params`. Those functions are the
"adapters" you plug in — see [extending.md](extending.md). The cfg also carries `scene`
(robot entity, terrain, sensors, `num_envs`), `sim` (timestep, solver), `viewer`,
`decimation`, and `episode_length_s`.

Two observation groups are standard: an **`actor`** group (deployable, noisy, corruption
enabled) and a privileged **`critic`** group (extra ground-truth terms like true base
linear velocity and contact forces, corruption disabled). Keeping simulation-only state
out of the actor is what makes the policy deployable.

## How a task becomes runnable (the registry)

You launch training by **task ID** (e.g. `Unitree-G1-Flat`), not by importing a config.
The wiring:

1. `src/tasks/__init__.py` calls `import_packages(...)`, which auto-imports every
   `config/<robot>/__init__.py` under each task family (blacklisting `utils` and `.mdp`).
2. Each `config/<robot>/__init__.py` calls `register_mjlab_task(...)` with:
   `task_id`, `env_cfg`, `play_env_cfg`, `rl_cfg`, and `runner_cls`.
3. `train.py` / `play.py` resolve the ID via the registry (`load_env_cfg`, `load_rl_cfg`,
   `load_runner_cls`).

List the registered IDs with `python scripts/list_envs.py`.

## Task families: velocity, tracking, classic, navigation

- **`src/tasks/velocity/`** — velocity-tracking locomotion. The policy follows a sampled
  `twist` command (linear x/y + yaw) over flat or rough terrain. Base task IDs end in
  `-Flat` or `-Rough`; the G1 terrain specialists register as `Unitree-G1-Stairs`,
  `Unitree-G1-Slopes`, `Unitree-G1-RandomRough`, and `Unitree-G1-Waves`, each with a
  2026-08-18 observation-mode axis (`-Clean` / `-Noisy` / `-Noisy2` variants).
- **`src/tasks/tracking/`** — motion imitation ("mimic"): the policy reproduces a
  reference motion (from an NPZ produced by `csv_to_npz.py`). Task IDs end in `-Tracking`
  or `-Tracking-No-State-Estimation`.
- **`src/tasks/classic/`** — the Ant tasks (`Ant-Flat`, `Ant-Ramp`, `Ant-Gravity`,
  `Ant-Rough`) used by the Ant-Flat detour.
- **`src/tasks/navigation/`** — the hierarchical navigation stretch goal; not part of
  the thesis claim (`.agent/decisions.md` 2026-08-17).

All four register through the same `import_packages` flow and share the same
manager-based machinery and per-robot `config/<robot>/` layout.

The dominant training surface for the thesis lanes is no longer bare PPO but the
TruDi pipeline (`make trudi-train*`, `scripts/train_trudi_mjlab.py`, the
`trudi/` package, and the `kit-trudi-*` launchers); see
[`trudi-runbook.md`](trudi-runbook.md) for commands.

## Runtime configuration (tyro)

Configs are exposed on the CLI by **tyro**, so any cfg field is overridable without
editing code. Examples:

```bash
python scripts/train.py Unitree-G1-Flat \
  --env.scene.num-envs=1024 \
  --env.rewards.action_rate_l2.weight=-0.1 \
  --agent.seed=42

python scripts/play.py Unitree-G1-Flat \
  --checkpoint_file=logs/rsl_rl/g1_velocity/<run>/model_<it>.pt
```

- `--env.*` overrides the environment cfg (`scene`, `observations`, `rewards`,
  `commands`, `terminations`, ...).
- `--agent.*` overrides the RSL-RL runner cfg (`seed`, `resume`, `policy`, `algorithm`,
  `logger`, ...).
- `train.py` falls back to CPU when `CUDA_VISIBLE_DEVICES` is empty; multi-GPU uses
  `--gpu-ids` (not wired up in the single-GPU container).

## Outputs & logging

- Checkpoints: `logs/rsl_rl/<experiment_name>/<date_time>/model_<it>.pt`, where
  `experiment_name` comes from the runner cfg (e.g. `g1_velocity` for the G1 velocity
  tasks). The task-specific runner writes `policy.onnx` next to checkpoint saves.
- **TensorBoard** event files are always written under the run directory.
- **wandb** is RSL-RL's default logger but is **disabled in the image** (`WANDB_MODE=disabled`)
  so runs work without an API key. `make train-logged` captures wandb **offline** plus
  rollout videos locally; `make wandb-sync` uploads them later (needs network +
  `WANDB_API_KEY`). See [`containers/README.md`](../../containers/README.md).
