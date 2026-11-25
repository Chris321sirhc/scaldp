#!/bin/bash
# The KISSKI site-validation smoke -- ONE job, at most 20 minutes, 1 GPU.
#
# Submit ONLY through the SITE=kisski path (plain sbatch, no export list --
# the same rules as every KIT campaign). The environment does NOT cross sbatch
# on this site, so nothing needs to be handed to the job:
#
#   ssh kisski 'cd "$PROJECT/scaldp-kisski-env" && mkdir -p slurm-logs && \
#     SITE=kisski containers/kit/submit.sh <date-slug> smoke'
#
# What it does, in order:
#   1. sources the KISSKI env twin through kit_launch_init (the exact chain a
#      real campaign launcher runs: kit-env.sh re-source keeps the KISSKI
#      values, host layout guard, in-image preflight, offline wandb mode);
#   2. prints nvidia-smi and the image's python/torch/CUDA versions;
#   3. runs a bounded Base TruDi smoke on Unitree-G1-Stairs: 2 iterations,
#      64 envs, clips off, WANDB_MODE=offline (no key, no network).
#
# NOTE: no --partition/--time line. submit.sh carries them as plain CLI
# options, exactly as for the KIT campaign launchers.

#SBATCH --nodes=1
#SBATCH --gres=gpu:1                  # the repo has no multi-GPU path -> 1 GPU/job
#SBATCH --cpus-per-task=16            # DefCpuPerGPU on the kisski A100 nodes
#SBATCH --signal=B:TERM@60
#SBATCH --output=slurm-logs/%x-%A.out
#SBATCH --error=slurm-logs/%x-%A.out
# NOTE: --output is relative to the SUBMIT directory and Slurm opens it before
# this body runs, so slurm-logs/ must exist before the submit.

set -euo pipefail

# SITE FACT (2026-09-24, jobs 16234093/16234341): this site does NOT propagate
# the submitting shell's environment into the job — `REPO=x sbatch …` reaches
# the body empty (probe envprobe-16234751). Everything re-derives in-job: the
# batch step's cwd is the submit directory (the tree root), $PROJECT and the
# SLURM_* variables are provided by the site.
REPO="${REPO:-$(pwd)}"

# Optional deployment-local overrides, sourced BEFORE the site env so they can
# re-root BASE/SIF (the grete:interactive nodes do not mount kisski $PROJECT —
# job 16234337 died opening its WorkDir there) or shrink NUM_ENVS for a MIG
# slice. Never committed; its absence is the normal case.
if [ -r "$REPO/containers/kisski/smoke.env" ]; then
  # shellcheck source=/dev/null
  . "$REPO/containers/kisski/smoke.env"
fi

# The site twin: BASE under $PROJECT, apptainer from the module system,
# WANDB_MODE=offline. In-job sourcing is what makes this launcher work without
# environment propagation.
# shellcheck source=/dev/null
. "$REPO/containers/kisski-env.sh"

CAMPAIGN="${CAMPAIGN:-2026-09-24-kisski-smoke}"
TASK="Unitree-G1-Stairs"
CONFIG="configs/trudi/stairs.yaml"
SEED="${SEED:-0}"
NUM_ENVS="${NUM_ENVS:-64}"
MAX_ITER="${MAX_ITER:-2}"

# --- shared launch invariants -------------------------------------------------
# Sources kit-env.sh (which keeps every KISSKI value set above/around it),
# runs the host layout guard, creates LOGS/CACHE, runs the in-image import
# preflight, resolves the effective wandb mode (offline stays offline), and
# builds KIT_WANDB_ENV / KIT_TMP_BIND. Same module list as the Base branch of
# kit/train.sbatch.
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry
kit_log_args train_trudi_mjlab.py

# AFTER kit_launch_init, like kit/train.sbatch: kit-env.sh reads
# $REPO/.scaldp-commit into SCALDP_COMMIT.
export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"

command -v apptainer >/dev/null 2>&1 || {
  echo "kisski/smoke: apptainer is not on PATH; kisski-env.sh should have module-loaded it" >&2
  exit 1
}

# --- CUDA forward compatibility (Chris, 2026-09-24): opt-in -------------------
# KISSKI_CUDA_COMPAT names a directory holding NVIDIA's forward-compat
# libcuda.so (cuda-compat-13-0, unpacked under $PROJECT/scaldp/cuda-compat-13-0).
# When set, it is bound at NVIDIA's native install path inside the container and
# prepended to the container's LD_LIBRARY_PATH, so the image's cu130 torch
# initialises against the 580-series user-space driver on the site's 570 kernel
# driver. Empty (the default): no bind, no env change.
KISSKI_CUDA_COMPAT_ARGS=()
if [ -n "${KISSKI_CUDA_COMPAT:-}" ]; then
  if [ ! -e "$KISSKI_CUDA_COMPAT/libcuda.so.1" ]; then
    echo "kisski/smoke: KISSKI_CUDA_COMPAT='$KISSKI_CUDA_COMPAT' has no libcuda.so.1" >&2
    exit 1
  fi
  KISSKI_CUDA_COMPAT_ARGS=(--bind "$KISSKI_CUDA_COMPAT:/usr/local/cuda-13.0/compat")
  export APPTAINERENV_LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat${APPTAINERENV_LD_LIBRARY_PATH:+:$APPTAINERENV_LD_LIBRARY_PATH}"
  echo "kisski/smoke: CUDA forward-compat active: $KISSKI_CUDA_COMPAT -> /usr/local/cuda-13.0/compat"
fi

job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
cell_id="${SLURM_ARRAY_TASK_ID:-0}"
cell_val() {
  local name="$1" per_cell
  per_cell="CELL_${cell_id}_${name}"
  if [ -n "${!per_cell:-}" ]; then
    printf '%s\n' "${!per_cell}"
  else
    printf '%s\n' "${!name:-}"
  fi
}
RUN_ALGO="trudi-base"
RUN_PURPOSE="smoke"
RUN_SITE="kisski"
RUN_CAMPAIGN="$CAMPAIGN"
RUN_TERRAIN="$(cell_val RUN_TERRAIN)"
[ -n "$RUN_TERRAIN" ] && export RUN_TERRAIN
export SEED RUN_ALGO RUN_PURPOSE RUN_SITE RUN_CAMPAIGN
# kit-naming.sh and its companion field exporter are loaded by kit_launch_init.
RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
run_rel="$CAMPAIGN/$RUN_NAME"
run_dir_container="/workspace/logs/$run_rel"

echo "===== kisski/smoke | job=$job node=$(hostname) partition=${SLURM_JOB_PARTITION:-?} campaign=$CAMPAIGN task=$TASK seed=$SEED num_envs=$NUM_ENVS max_iter=$MAX_ITER sif=$SIF repo=$REPO base=$BASE wandb=$WANDB_MODE inet=${KISSKI_INET:-0} parent_working=$SCALDP_WORKING_COMMIT ====="
nvidia-smi

apptainer exec --nv \
  ${KISSKI_CUDA_COMPAT_ARGS[@]+"${KISSKI_CUDA_COMPAT_ARGS[@]}"} \
  --bind "$REPO:/workspace" \
  --pwd /workspace \
  "$SIF" \
  python -c "import sys, torch; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda-build', torch.version.cuda); print('cuda-available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  "${KIT_WANDB_ENV[@]}" \
  --env SCALDP_COMMIT="${SCALDP_COMMIT:-}" \
  --env SCALDP_WORKING_COMMIT="$SCALDP_WORKING_COMMIT" \
  --env CAMPAIGN="$CAMPAIGN" \
  --env RUN_PURPOSE="smoke" \
  --env RUN_ALGO="trudi-base" \
  --env RUN_NAME="$RUN_NAME" \
  --env RUN_SITE="$RUN_SITE" \
  --env RUN_CAMPAIGN="$RUN_CAMPAIGN" \
  --env WANDB_RUN_GROUP="$WANDB_RUN_GROUP" \
  --env WANDB_JOB_TYPE="$WANDB_JOB_TYPE" \
  --env WANDB_TAGS="$WANDB_TAGS" \
  ${KISSKI_CUDA_COMPAT_ARGS[@]+"${KISSKI_CUDA_COMPAT_ARGS[@]}"} \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
  --pwd /workspace \
  "$SIF" \
  python -u "scripts/train_trudi_mjlab.py" "$TASK" \
    --config "$CONFIG" \
    --device cuda:0 \
    --seed "$SEED" \
    --num-envs "$NUM_ENVS" \
    --max-iterations "$MAX_ITER" \
    --video-every-n-evaluations 0 \
    --run-dir "$run_dir_container" \
    ${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"} \
    --run-name "$RUN_NAME"

echo "===== kisski/smoke | job=$job COMPLETE ====="
