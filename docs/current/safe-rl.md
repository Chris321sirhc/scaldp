# Safe (constrained) RL on G1

Train the G1 velocity tasks under **safety constraints** using the `safe_rl` library's
algorithms (P3O, PPOL-PID, CUP, …). This reuses the existing container — **no new image
or rebuild** — and keeps `safe_rl` unmodified (used only for its algorithms).

> **Mirror:** the agent twin — exact commands, configs, and failure signatures —
> lives in [`../../.agent/references/safe-rl.md`](../../.agent/references/safe-rl.md).

## How it fits together

- **`unitree_rl_mjlab/`** (our mjlab) gained a *safe layer* — a cost manager and
  constrained task variants — ported from the supervisor's fork and carried as
  `patches/safe-cost-layer.patch`. Safe velocity tasks: **`Unitree-G1-Flat-Safe`**,
  **`Unitree-G1-Rough-Safe`**, **`Unitree-G1-Pyramid-Safe`**, and
  **`Unitree-G1-Inverted-Pyramid-Safe`** (same physics/observations as the plain
  tasks, plus a per-step cost for staying upright and avoiding self-collisions).
- **`safe_rl/`** provides the constrained-RL algorithms.
- **`scripts/train_safe_mjlab.py`** is our trainer glue: it builds the cost-emitting
  env and hands it to safe_rl's runner. (safe_rl's own entrypoint builds a plain env
  that emits no costs, so we use our driver — see `patches/README.md` for the
  alternative one-line safe_rl patch, which is intentionally left unapplied.)
- **`configs/safe_rl/p3o.yaml`** selects the algorithm + hyperparameters (safe_rl ships
  none). Copy it and change `algorithm.class_name` for PPOL-PID/CUP.

For plain (unconstrained) PPO, keep using the normal path (`containers/retired/juwels/juwels-run.sh` /
`scripts/train.py`); the safe tasks also run fine there (the cost config is ignored).

## Run it on JUWELS

Same bounded-session model as `docs/current/deploy.md`. Ensure the repo (incl. `safe_rl/`,
`scripts/`, `configs/`) is rsynced to `$REPO` on the cluster, then:

```bash
# default -Safe task set, detached on one GPU; submit one task per job for parallelism:
sbatch containers/retired/juwels/juwels-safe-train.sbatch

# one task / override config or envs:
TASKS="Unitree-G1-Rough-Safe" NUM_ENVS=4096 CONFIG=/workspace/configs/safe_rl/p3o.yaml \
  sbatch containers/retired/juwels/juwels-safe-train.sbatch

# interactive (inside salloc):
srun containers/retired/juwels/juwels-safe-run.sh Unitree-G1-Flat-Safe
```

Outputs land under `logs/safe_rl/g1_velocity_safe/<date_time>_<run>/` (checkpoints,
`policy.onnx`, tensorboard, offline wandb). Upload later from a login node with
`containers/retired/juwels/juwels-wandb-sync.sh`. Evaluate/monitor with `containers/retired/juwels/juwels-status.sh`.

## Run it locally (podman + GPU)

```bash
mkdir -p /tmp/l /tmp/h
podman run --rm --device nvidia.com/gpu=all \
  -e PYTHONPATH=/workspace/safe_rl:/workspace/unitree_rl_mjlab \
  -e UNITREE_RL_MJLAB_PATH=/workspace/unitree_rl_mjlab -e HOME=/tmp/home -e WANDB_MODE=disabled \
  -v "$PWD/unitree_rl_mjlab:/workspace/unitree_rl_mjlab:ro" -v "$PWD/safe_rl:/workspace/safe_rl:ro" \
  -v "$PWD/scripts:/workspace/scripts:ro" -v "$PWD/configs:/workspace/configs:ro" \
  -v /tmp/l:/workspace/unitree_rl_mjlab/logs -v /tmp/h:/tmp/home \
  -w /workspace/unitree_rl_mjlab localhost/unitree-rl-mjlab:latest \
  python /workspace/scripts/train_safe_mjlab.py Unitree-G1-Flat-Safe \
    --config /workspace/configs/safe_rl/p3o.yaml --num_envs 64 --max_iterations 3
```

A healthy run prints the `CostManager` (2 terms) and per-iteration `Constraint N`
status with an adaptive penalty `κ` — costs are being constrained, not just logged.

## Tuning constraints

Cost budgets live in `unitree_rl_mjlab/.../config/g1/safe_env_cfgs.py`
(`g1_velocity_costs()`): `base_orientation` (`cost_limit=0.25`) and `self_collision`
(`cost_limit=0.0`). `cost_limits` in `configs/safe_rl/p3o.yaml` must match that order
(`[0.25, 0.0]`). Both will likely need tuning for your objective. To add or change cost
terms, edit `safe_env_cfgs.py` (and, for new cost functions,
`.../velocity/mdp/costs.py`), then regenerate `patches/safe-cost-layer.patch`.

## Notes

- **No image rebuild** — safe_rl's deps are already in the `.sif`; everything is
  bind-mounted. Only `safe_rl`'s standalone Safety-Gymnasium benchmarks (out of scope)
  would need an extended image.
- Re-port and patch details live in `patches/README.md`.
