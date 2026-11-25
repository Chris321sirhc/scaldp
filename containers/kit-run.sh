#!/bin/bash
# Run ONE unitree_rl_mjlab PPO training task in the Apptainer image on
# bwUniCluster 3.0. Reusable core of the cluster workflow: it applies the binds
# and env the image needs (GPU via --nv, repo + logs + warp-cache binds, --pwd)
# and runs scripts/train.py. The CALLER decides where it executes:
#
#   interactive (inside `salloc ...`):  srun containers/kit-run.sh Unitree-G1-Stairs-Noisy
#   batch:                              invoked per-task by containers/kit-train.sbatch
#
# `salloc` leaves your shell on the LOGIN node, so prefix with `srun` or you run
# GPU-less — and the site kills compute on login nodes without notice. A batch
# script body already runs on the compute node -> no srun.
#
# Site constants come from kit-env.sh. Override any via env:
#   BASE REPO SIF LOGS CACHE NUM_ENVS WANDB_MODE(disabled|offline|online) VIDEO WANDB_PROJECT
#   WANDB_ENTITY   where the run lands. Defaults to `chrismitschmiss` (200 GB
#                  academic org). Pin `christopher-gabrian` for anything that has
#                  to overlay with the T5 baselines -- kit-env.sh says why.
#   WANDB_CONSOLE  `off` by default, which drops the 41.4 MiB output.log a 20k run
#                  would otherwise upload. `auto` restores it.
# Optional "change params / policy" envs (expand to train.py flags):
#   SEED           -> --agent.seed=<SEED>                     (fresh-seed / sweep)
#   RUN_NAME       exact run identity; set to the first-leg name to continue it
#   VIDEO_INTERVAL -> --video-interval=<VIDEO_INTERVAL>       (rollout clip density)
# VIDEO_INTERVAL defaults to ~4 useful clips per 20k-iteration run instead of the
# 240 the upstream default produces; kit-env.sh carries the arithmetic and the
# wandb-quota reason. Raise the density back for a run that needs it, e.g.
#   VIDEO_INTERVAL=20000 srun containers/kit-run.sh Unitree-G1-Stairs-Noisy
# Extra train.py flags pass through, e.g. a quick test:
#   srun containers/kit-run.sh Unitree-G1-Stairs-Noisy --agent.max_iterations=10
set -euo pipefail

TASK="${1:?usage: kit-run.sh <Task-ID> [extra train.py args...]}"; shift || true

reject_legacy_resume_selectors() {
  if [[ -n "${RESUME_RUN:-}" || -n "${RESUME_CKPT:-}" ]]; then
    printf '%s\n' 'RESUME_RUN/RESUME_CKPT regex selectors are no longer supported; continue with RUN_NAME set to the exact name printed by the first leg.' >&2
    return 2
  fi
  local arg
  for arg in "$@"; do
    case "$arg" in
      --agent.resume*|--agent.load_run*|--agent.load_checkpoint*|--agent.load-run*|--agent.load-checkpoint*)
        printf '%s\n' 'Explicit PPO resume selectors are no longer supported; continue with RUN_NAME set to the exact name printed by the first leg.' >&2
        return 2
        ;;
    esac
  done
}
reject_legacy_resume_selectors "$@"

# Shared host-layout guard, site setup, and in-image import preflight.
source "$(dirname "${BASH_SOURCE[0]}")/kit-launch-common.sh"
if [[ "${DEPTH_STAIRS_PROVENANCE:-0}" == 1 ]]; then
  source "$REPO/containers/kit-go2-depth-stairs-common.sh"
  kit_go2_depth_stairs_init "$TASK" train.py mjlab.tasks src.tasks
else
  kit_launch_init mjlab.tasks src.tasks
fi

NUM_ENVS="${NUM_ENVS:-4096}"
VIDEO="${VIDEO:-True}"
SEED="${SEED:-}"
RUN_NAME="${RUN_NAME:-}"

# wandb logger + rollout video only when wandb is active (mirrors Makefile
# train-logged). Videos are required evidence for a run, not an extra.
kit_log_args train.py
log_args=("${KIT_LOG_ARGS[@]}")

extra_args=()
[ -n "$SEED" ] && extra_args+=(--agent.seed="$SEED")
[ -n "$RUN_NAME" ] && extra_args+=(--agent.run_name="$RUN_NAME")

# Same-name continuation is selected by the producer from numeric checkpoints.
# Grant the historical fallback only for an existing cell; the producer checks
# checkpoint provenance and ignores this fallback when a suite is declared.
if [ "${LEGACY_EVAL_RESUME:-auto}" = auto ] && [ -n "$RUN_NAME" ]; then
  for checkpoint in "$LOGS"/rsl_rl/*/"$RUN_NAME"/model_*.pt; do
    if [ -f "$checkpoint" ] && [[ "${checkpoint##*/}" =~ ^model_[0-9]+\.pt$ ]]; then
      extra_args+=(--legacy-eval-resume)
      break
    fi
  done
fi

# Hierarchical nav tasks read the frozen low-level velocity policy from this env
# var (container path, relative to the /workspace/unitree_rl_mjlab pwd). Only
# forwarded when set, so non-nav training is unaffected.
policy_env=()
[ -n "${G1_VELOCITY_POLICY_PATH:-}" ] && \
  policy_env=(--env G1_VELOCITY_POLICY_PATH="$G1_VELOCITY_POLICY_PATH")

# Online mode needs the key inside the container; offline capture does not.
# kit_wandb_effective_mode drops to offline if the key is missing or rejected,
# so a wandb problem can never take down a run that already waited hours to start.
WANDB_MODE="$(kit_wandb_effective_mode)"
export RUN_SITE="${RUN_SITE:-kit}"
wandb_env=()
[ "$WANDB_MODE" = online ] && wandb_env=(--env WANDB_API_KEY="$WANDB_API_KEY")
[ -n "${WANDB_RUN_ID:-}" ] && wandb_env+=(--env WANDB_RUN_ID="$WANDB_RUN_ID")
[ -n "${WANDB_RESUME:-}" ] && wandb_env+=(--env WANDB_RESUME="$WANDB_RESUME")

# Group, job type and tags. The run NAME is truncated in the wandb run list; these
# three are not, and they are what makes the project filterable by algorithm,
# terrain, mode and contract regardless of how narrow the name column is.
#
# They reach wandb through the environment rather than through a flag because
# rsl_rl's WandbSummaryWriter passes only project/entity/name/config to wandb.init
# (rsl_rl/utils/wandb_utils.py:41-47), leaving group, job_type and tags to
# wandb's own env resolution (wandb/sdk/wandb_settings.py::update_from_env_vars).
# That is the whole reason this works without touching the submodule.
export RUN_ALGO="${RUN_ALGO:-ppo}"
kit_export_wandb_fields "$TASK"

# Slurm's node-local TMPDIR is not mounted by Apptainer — see kit-env.sh.
tmp_bind=()
[ -n "${KIT_TMPDIR:-}" ] && [ -d "$KIT_TMPDIR" ] && tmp_bind=(--bind "$KIT_TMPDIR")

echo "===== train $TASK | envs=$NUM_ENVS wandb=$WANDB_MODE dest=$WANDB_ENTITY/$WANDB_PROJECT group=$WANDB_RUN_GROUP console=$WANDB_CONSOLE vid_interval=$VIDEO_INTERVAL${SEED:+ seed=$SEED}${RUN_NAME:+ run=$RUN_NAME} sif=$(basename "$SIF") ====="

# Forward producer provenance and witness pins through the explicit container boundary.
scaldp_env=()
while IFS= read -r line; do
  scaldp_env+=(--env "$line")
done < <(env | grep '^SCALDP_')

CHILD=""
TERM_PENDING=0
forward_term() {
  if [ -n "$CHILD" ]; then
    kill -TERM "$CHILD" 2>/dev/null || true
  else
    TERM_PENDING=1
  fi
}
trap forward_term TERM

ppo_entry=(python scripts/train.py)
if [[ "${SITE:-kit}" == kisski && "${CUDA_VISIBLE_DEVICES:-}" == @(MIG-*|GPU-*) ]]; then
  ppo_entry=(python -m scaldp.runs.ppo_uuid)
fi

apptainer exec --nv \
  --env WANDB_MODE="$WANDB_MODE" --env WANDB_PROJECT="$WANDB_PROJECT" \
  --env WANDB_ENTITY="$WANDB_ENTITY" --env WANDB_CONSOLE="$WANDB_CONSOLE" \
  --env WANDB_RUN_GROUP="$WANDB_RUN_GROUP" --env WANDB_JOB_TYPE="$WANDB_JOB_TYPE" \
  --env WANDB_TAGS="$WANDB_TAGS" \
  --env RUN_SITE="$RUN_SITE" \
  --env SLURM_JOB_OUTPUT="${SLURM_JOB_OUTPUT:-}" \
  --env SLURM_JOB_ID="${SLURM_JOB_ID:-}" \
  --env SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-}" \
  ${wandb_env[@]+"${wandb_env[@]}"} \
  ${policy_env[@]+"${policy_env[@]}"} \
  --bind "$REPO:/workspace" \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  --bind "$REPO/unitree_rl_mjlab:/workspace/unitree_rl_mjlab" \
  --bind "$REPO/configs:/workspace/configs:ro" \
  --bind "$LOGS:/workspace/unitree_rl_mjlab/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${tmp_bind[@]+"${tmp_bind[@]}"} \
  --pwd /workspace/unitree_rl_mjlab \
  ${scaldp_env[@]+"${scaldp_env[@]}"} \
  "$SIF" "${ppo_entry[@]}" "$TASK" \
    --env.scene.num-envs="$NUM_ENVS" \
    ${log_args[@]+"${log_args[@]}"} ${extra_args[@]+"${extra_args[@]}"} "$@" &
CHILD=$!
[ "$TERM_PENDING" -eq 0 ] || kill -TERM "$CHILD" 2>/dev/null || true

STATUS=0
while true; do
  if wait "$CHILD"; then
    STATUS=0
    break
  else
    STATUS=$?
  fi
  kill -0 "$CHILD" 2>/dev/null || break
done
trap - TERM
exit "$STATUS"
