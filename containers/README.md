# Containerized `unitree_rl_mjlab` (podman + uv)

GPU-enabled container for the **Python training/play workflow** of the
`unitree_rl_mjlab` submodule (`scripts/train.py`, `play.py`, `csv_to_npz.py`),
built with **podman** and dependencies managed by **uv**.

The external Go2 depth campaign has its own operator package in
[`external/README.md`](external/README.md). Maintainers use the continuous
`share/supervisor` route and its [release checklist](../docs/current/supervisor-package.md).

The C++ sim2real layer (`simulate/`, `deploy/robots/*`) is intentionally **not**
containerized — it needs a gamepad/display/robot network and is better run on the
host. See `docs/current/capabilities.md` for the current boundary.

## Design

- The image mounts the submodule at runtime. Local thesis changes are carried as
  patches in the parent repo, not baked into the image.
- Dependencies (`mjlab==1.2.0`, `mujoco-warp==3.5.0`) are declared in this
  directory's `pyproject.toml` and pinned in `uv.lock` for reproducible builds.
- The image (`Containerfile`) **bakes** the heavy stack (CUDA torch, mjlab,
  mujoco-warp) into `/opt/venv`.
- At runtime the submodule source is **mounted** at
  `/workspace/unitree_rl_mjlab` and made importable via `PYTHONPATH` (no editable
  install, no `src.egg-info` written into the submodule).
- Checkpoints / `policy.onnx` land in the host's `../logs/` (parent repo), outside
  the submodule tree.

## Requirements (host)

- podman + NVIDIA Container Toolkit with CDI configured (`/etc/cdi/nvidia.yaml`).
  GPU passthrough uses `--device nvidia.com/gpu=all`.
- `uv` on the host (only for regenerating `uv.lock`).
- An NVIDIA GPU. Validated on an RTX 4070 SUPER (12 GB).

## Quick start

```bash
# from the parent repo root
make -C containers build                 # build the image (network: base pull + uv sync)
make -C containers gpu-check             # torch.cuda.is_available() -> True, imports OK
make -C containers smoke                 # short train, Unitree-G1-Flat, 1024 envs
make -C containers shell                 # interactive GPU shell
```

Or with compose:

```bash
podman compose -f containers/compose.yaml build
podman compose -f containers/compose.yaml run --rm dev \
    python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=1024
```

## Common commands

```bash
make -C containers train  ARGS="Unitree-G1-Flat --env.scene.num-envs=1024"
make -C containers play   ARGS="Unitree-G1-Flat --checkpoint_file=logs/rsl_rl/g1_velocity/<ts>/model_xx.pt"
make -C containers csv2npz ARGS="--input-file src/assets/motions/g1/dance1_subject2.csv \
    --output-name dance1_subject2.npz --input-fps 30 --output-fps 50 --robot g1"
```

List available tasks with `python scripts/list_envs.py`; see `docs/current/capabilities.md`
for a human-readable snapshot.

## Weights & Biases

rsl_rl logs to **wandb** by default, which requires an API key. The image sets
`WANDB_MODE=disabled` so training runs out-of-the-box (TensorBoard event files are
still written under `logs/.../`). To use wandb:

```bash
podman run ... -e WANDB_MODE=online -e WANDB_API_KEY="$WANDB_API_KEY" ... \
  python scripts/train.py Unitree-G1-Flat ...
```

(or uncomment the `WANDB_*` lines in `compose.yaml`).

## GPU / VRAM notes

- The upstream README uses `--env.scene.num-envs=4096`. That will likely OOM on a
  12 GB card — start around `1024` and scale up while watching `nvidia-smi`.
- Single-GPU host: the multi-GPU `--gpu-ids`/torchrunx path is not wired up here.

## Playing with a GUI viewer

Training and offscreen video use headless EGL (`MUJOCO_GL=egl`, the default here).
For an interactive `play.py` window, forward X11 (XWayland works under Hyprland):

```bash
xhost +local:
podman run --rm -it --device nvidia.com/gpu=all --ipc=host \
  -v "$PWD/unitree_rl_mjlab:/workspace/unitree_rl_mjlab" \
  -v "$PWD/logs:/workspace/unitree_rl_mjlab/logs" \
  -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY="$DISPLAY" -e MUJOCO_GL=glfw \
  -w /workspace/unitree_rl_mjlab unitree-rl-mjlab:latest \
  python scripts/play.py Unitree-G1-Flat --checkpoint_file=logs/.../model_xx.pt
```

(See the commented block in `compose.yaml` for the compose equivalent.)

## Regenerating the lock

After bumping a version in `pyproject.toml`:

```bash
make -C containers lock     # uv lock on the host, then rebuild
make -C containers build
```
