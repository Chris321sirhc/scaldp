#!/bin/bash
# Run ONE benchmark evaluation cell in the Apptainer image on bwUniCluster 3.0.
#
#   batch:        invoked by containers/kit-eval.sbatch, one cell per array index
#   interactive:  srun containers/kit-eval-run.sh 4      (inside salloc)
#
# The cell -- policy, terrain, training seed, mjlab task and checkpoint -- comes
# from configs/eval_benchmark.yaml via scripts/benchmark_cells.py. Nothing about
# the environment is decided here, and in particular the task is always passed to
# the evaluator explicitly: eval_ppo_reference.py would otherwise fall back to the
# CLEAN terrain and the comparison would be clean-vs-noisy while reporting itself
# as matched. See docs/current/eval-suite-gaps.md G1.
#
# Site constants come from kit-env.sh. Knobs:
#   OUT_ROOT   where the per-cell JSONs land (default logs/trudi/benchmark)
#   CONTRACT   contract path inside the container
set -euo pipefail

# Shared host-layout guard, site setup, and in-image import preflight.
source "$(dirname "${BASH_SOURCE[0]}")/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs

INDEX="${1:-${SLURM_ARRAY_TASK_ID:-0}}"
OUT_ROOT="${OUT_ROOT:-logs/trudi/benchmark}"
CONTRACT="${CONTRACT:-configs/eval_benchmark.yaml}"

# See kit-env.sh: a missing or rejected key degrades to offline capture rather than
# burning the queue wait. An evaluation without its clip in wandb counts as
# unfinished, so kit-wandb-sync.sh has to run afterwards if this lands offline.
WANDB_MODE="$(kit_wandb_effective_mode)"
wandb_env=()
[ "$WANDB_MODE" = online ] && wandb_env=(--env WANDB_API_KEY="$WANDB_API_KEY")

tmp_bind=()
[ -n "${KIT_TMPDIR:-}" ] && [ -d "$KIT_TMPDIR" ] && tmp_bind=(--bind "$KIT_TMPDIR")

echo "===== eval cell $INDEX | wandb=$WANDB_MODE commit=${SCALDP_COMMIT:-unavailable} ====="
apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  --env WANDB_MODE="$WANDB_MODE" --env WANDB_PROJECT="$WANDB_PROJECT" \
  --env WANDB_CONSOLE="$WANDB_CONSOLE" \
  --env SCALDP_COMMIT="${SCALDP_COMMIT:-}" \
  ${wandb_env[@]+"${wandb_env[@]}"} \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${tmp_bind[@]+"${tmp_bind[@]}"} \
  --pwd /workspace \
  "$SIF" bash -c "
    set -euo pipefail
    cmd=\$(python scripts/benchmark_cells.py --contract '$CONTRACT' \
            --out-root '$OUT_ROOT' --index $INDEX)
    echo \"\$cmd\"
    eval \"\$cmd\"
  "
