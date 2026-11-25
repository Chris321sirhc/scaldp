#!/bin/bash
# Base TruDi box arms, resume leg 250M -> 500M (spine S-T-BOX-ARMS).
#
# [USER DECISION] Chris, 2026-09-14: resume both cells of array 6923947 for another
# 250M transitions, after both 250M cells passed verification 6930817. Closed like the
# 500M identity extension (kit-trudi-base500m-identity-extend.sbatch):
# - cell mapping, run dirs and budget are contract, not knobs;
# - each cell resumes its own model_final.pt in its own run dir, and artifacts append in
#   phase on the transition grid (evaluations every 5M, monitors every 10M, clips every
#   second evaluation);
# - the trainer reattaches the same W&B run, whose id travels inside the checkpoint;
# - a curriculum seed restores each cell's recorded terrain occupancy instead of mjlab's
#   uniform redraw.
#
# Expected totals after completion: 954 iterations, 500,170,752 transitions, 100
# evaluations, 50 monitors and 50 clips per cell, minus interior slots already lost:
# - teacherbox, leg 1: evaluation 180,355,072 and clip 40,370,176;
# - rom, leg 1: evaluations 55,050,240 and 155,189,248.
# VERIFY_LEG_END_TRANSITIONS=250085376 gives each leg its own gap budget, and every
# accepted gap is printed by slot. Per-leg budgets: teacherbox 1/1/1, rom evaluation 2,
# monitor 1, clip 1, matching Chris's decisions for leg 1.
#
# This leg passes --require-complete, so it writes run_complete.json and the in-job
# verifier uses its default marker mode.
#
#   ROUTE=tanhrate sbatch containers/kit-trudi-box-arms-extend-500m.sbatch
#
# WALL. Leg 1 took 4:41:43 (teacherbox) and 4:14:34 (rom) for 250M; 8 h leaves margin and
# is the limit that took the backfill openings (hub KIT reference, "Scheduling and backfill").

#SBATCH --array=0-1
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-box-arms-extend-500m
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out

set -euo pipefail

case "${ROUTE:-}" in
  tanhrate) ;;
  *)
    echo "kit-trudi-box-arms-extend-500m: ROUTE must be 'tanhrate' (the only route leg 1 ran), got '${ROUTE:-}'" >&2
    exit 1
    ;;
esac

case "${SLURM_ARRAY_TASK_ID:-}" in
  0)
    ARM="teacherbox"
    CONFIG="configs/trudi/stairs_teacherbox_tanhrate500m.yaml"
    CURRICULUM_SEED="configs/trudi/curriculum-seed/stairs_teacherbox_tanhrate500m_seed.json"
    EXPECT_LOG_DET="15.618156843436758"
    EVAL_GAP=1
    ;;
  1)
    ARM="rom"
    CONFIG="configs/trudi/stairs_rom_tanhrate500m.yaml"
    CURRICULUM_SEED="configs/trudi/curriculum-seed/stairs_rom_tanhrate500m_seed.json"
    EXPECT_LOG_DET="39.422677237722475"
    EVAL_GAP=2
    ;;
  *)
    echo "kit-trudi-box-arms-extend-500m: array index must be 0 (teacherbox) or 1 (rom), got '${SLURM_ARRAY_TASK_ID:-}'" >&2
    exit 1
    ;;
esac

TASK="Unitree-G1-Stairs"
SEED=0
NUM_ENVS=4096
ROLLOUT_STEPS=128
EXPECTED_ITERATIONS=954
EXPECTED_BUDGET=500000000
LEG_END=250085376
export SCALDP_ACTION_TORQUE_FRACTION=0.25

# Pinned, not derived: a fresh array job id would name new directories and fork the run.
RESUME_JOB_ID=6923947
RESUME_CKPT_NAME=model_final.pt

REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry
kit_log_args train_trudi_mjlab.py

export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"
SOURCE_COMMIT="${SCALDP_COMMIT:-unrecorded}"

array_job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
array_cell="${SLURM_ARRAY_TASK_ID}"
# §4.1 identity via kit-naming (H-E31): the old box-arms-extend-500m-… literal
# is now the purpose token; the tanh-rate route and the arm ride config
# metadata, and uniqueness comes from the scheduler uid.
RUN_PURPOSE="${RUN_PURPOSE:-ablation-boxarms}"
export RUN_PURPOSE
export RUN_SITE="${RUN_SITE:-kit}" SEED
if [ -z "${RUN_NAME:-}" ]; then
  echo "kit-trudi-box-arms-extend-500m: continuation requires RUN_NAME set to the existing W&B display name" >&2
  exit 1
fi
run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
run_dir="/workspace/logs/trudi/reverse/${TASK}/box-arms-full-${ARM}-tanhrate-${RESUME_JOB_ID}_${array_cell}_s${SEED}"
host_run_dir="$LOGS/trudi/reverse/${TASK}/box-arms-full-${ARM}-tanhrate-${RESUME_JOB_ID}_${array_cell}_s${SEED}"

if [ ! -f "$host_run_dir/$RESUME_CKPT_NAME" ]; then
  echo "kit-trudi-box-arms-extend-500m: missing $host_run_dir/$RESUME_CKPT_NAME" >&2
  exit 1
fi

echo "===== Base TruDi box arms 500M EXTENSION | arm=$ARM route=$ROUTE config=$CONFIG curriculum_seed=$CURRICULUM_SEED task=$TASK source_commit=$SOURCE_COMMIT working_commit=$SCALDP_WORKING_COMMIT profile=canonical_reverse_base format=v3 seed=$SEED num_envs=$NUM_ENVS rollout_steps=$ROLLOUT_STEPS iterations=$EXPECTED_ITERATIONS budget=$EXPECTED_BUDGET leg_end=$LEG_END resume_from=$run_dir/$RESUME_CKPT_NAME expected_log_det=$EXPECT_LOG_DET eval_gap=$EVAL_GAP wandb_mode=$WANDB_MODE partition=${SLURM_JOB_PARTITION:-unknown} array_job=$array_job array_cell=$array_cell run=$run_name run_dir=$run_dir ====="

forward_term() {
  if [ -n "${train_pid:-}" ]; then
    kill -TERM "$train_pid" 2>/dev/null || true
  else
    term_pending=1
  fi
}
train_pid=""
term_pending=0
trap forward_term TERM

apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  "${KIT_WANDB_ENV[@]}" \
  --env SCALDP_COMMIT="${SCALDP_COMMIT:-}" \
  --env SCALDP_WORKING_COMMIT="$SCALDP_WORKING_COMMIT" \
  --env SCALDP_ACTION_TORQUE_FRACTION="$SCALDP_ACTION_TORQUE_FRACTION" \
  --env TRUDI_CURRICULUM_SEED="/workspace/${CURRICULUM_SEED}" \
  --env RUN_ALGO=trudi-base \
  --env WANDB_RUN_GROUP="$WANDB_RUN_GROUP" \
  --env WANDB_JOB_TYPE="$WANDB_JOB_TYPE" \
  --env WANDB_TAGS="$WANDB_TAGS" \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
  --pwd /workspace \
  "$SIF" \
  python -u scripts/train_trudi_mjlab.py "$TASK" \
    --config "$CONFIG" \
    --profile canonical_reverse_base \
    --expect-action-bounds-log-det "$EXPECT_LOG_DET" \
    --device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" \
    --video-every-n-evaluations 2 \
    --require-complete \
    --curriculum-audit --stop-on-signal \
    --resume "$run_dir/$RESUME_CKPT_NAME" \
    --run-dir "$run_dir" \
    ${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"} \
    --run-name "$run_name" &
train_pid=$!
if [ "$term_pending" -eq 1 ]; then
  kill -TERM "$train_pid" 2>/dev/null || true
fi

set +e
wait "$train_pid"
status=$?
while kill -0 "$train_pid" 2>/dev/null; do
  wait "$train_pid"
  status=$?
done
set -e

verify_complete_artifacts() {
  # Shared fail-closed verifier, marker mode (this leg writes run_complete.json), split at
  # the leg-1 terminal so each leg keeps its own gap budget. CPU work only, no --nv.
  apptainer exec \
    --env VERIFY_ITERATIONS="$EXPECTED_ITERATIONS" \
    --env VERIFY_TARGET="$EXPECTED_BUDGET" \
    --env VERIFY_EVAL_COUNT=100 \
    --env VERIFY_MONITOR_COUNT=50 \
    --env VERIFY_CLIP_COUNT=50 \
    --env VERIFY_LEG_END_TRANSITIONS="$LEG_END" \
    --env VERIFY_EVAL_MAX_GAP="$EVAL_GAP" \
    --env VERIFY_MONITOR_MAX_GAP=1 \
    --env VERIFY_CLIP_MAX_GAP=1 \
    --bind "$REPO:/workspace" \
    --bind "$LOGS:/workspace/logs" \
    --pwd /workspace \
    "$SIF" \
    python /workspace/containers/kit-trudi-verify-100m.py "$run_dir"
}

if [ "$status" -eq 0 ]; then
  if ! verify_complete_artifacts; then
    echo "completion verifier failed for kit-trudi-box-arms-extend-500m: $run_dir" >&2
    status=1
  fi
fi

trap - TERM
echo "===== Base TruDi box arms 500M EXTENSION | arm=$ARM exit=$status run_dir=$run_dir ====="
exit "$status"
