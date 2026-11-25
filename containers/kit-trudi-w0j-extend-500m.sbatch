#!/bin/bash
# W-0j Base TruDi box arms, resume leg 250M -> 500M (spine S-T-EXTEND-500M-BOX).
#
# [USER DECISION] Chris, 2026-09-16: take the knee-and-ankle arm 6945319 and the knee, ankle
# and hip roll arm 6946218 to 500M so neither stops short of compute. Submission waits for the
# second review of bd46bfa and for the action-matching port (both gates on the spine node).
#
# Closed like the W-0i extension (kit-trudi-box-arms-extend-500m.sbatch), plus the seeded-resume
# fix that W-0i predates:
# - cell mapping, run dirs and budget are contract, not knobs;
# - each cell resumes its own model_final.pt in its own leg-1 run dir; artifacts append on the
#   transition grid (evaluations every 5M, monitors every 10M, clips every second evaluation);
# - the trainer reattaches the same W&B run, whose id travels inside the checkpoint;
# - TRUDI_CURRICULUM_SEED restores each cell's terminal occupancy from its 250M clip sidecar and
#   relocates every robot onto its seeded tile before the first action (Fix A); the startup
#   record lands in <run dir>/training_start.json for check_trudi_seeded_resume.py;
# - --initial-episode-clocks randomized staggers episode clocks (Fix B), so resumed episodes do
#   not end in one synchronized wave.
#
# Leg-1 facts (cluster run ledger, 2026-09-15 21:10 and 22:27): both cells 477 iterations,
# 250,085,376 transitions, 49 evaluations (one lost at 40,370,176 to Warp 901), 25 monitors,
# 25 clips. Per-leg gap budgets: evaluation 1, monitor 1, clip 1.
#
# SMOKE=1 resumes a COPY of the leg-1 model_final.pt in a fresh smoke dir for 3 iterations with
# W&B disabled. It never writes to the leg-1 run dir or its W&B run.
#
#   SMOKE=1 SCALDP_COMMIT=<commit> sbatch --partition=gpu_a100_short --time=00:30:00 containers/kit-trudi-w0j-extend-500m.sbatch
#   SCALDP_COMMIT=<commit> sbatch containers/kit-trudi-w0j-extend-500m.sbatch
#
# WALL. Leg 1 took 4:52:16 (knee-and-ankle) and 4:50:07 (hip roll); 8 h leaves margin.

#SBATCH --array=0-1
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-w0j-extend-500m
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out

set -euo pipefail

case "${SLURM_ARRAY_TASK_ID:-}" in
  0)
    ARM="kneeankle"
    CONFIG="configs/trudi/stairs_kneeankle_tanhrate500m.yaml"
    CURRICULUM_SEED="configs/trudi/curriculum-seed/stairs_kneeankle_tanhrate500m_seed.json"
    EXPECT_LOG_DET="4.507085541303505"
    RESUME_JOB_ID=6945319
    ;;
  1)
    ARM="hiproll"
    CONFIG="configs/trudi/stairs_kneeankle_hiproll_tanhrate500m.yaml"
    CURRICULUM_SEED="configs/trudi/curriculum-seed/stairs_kneeankle_hiproll_tanhrate500m_seed.json"
    EXPECT_LOG_DET="6.0590307564472035"
    RESUME_JOB_ID=6946218
    ;;
  *)
    echo "kit-trudi-w0j-extend-500m: array index must be 0 (kneeankle) or 1 (hiproll), got '${SLURM_ARRAY_TASK_ID:-}'" >&2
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
RESUME_CKPT_NAME=model_final.pt
export SCALDP_ACTION_TORQUE_FRACTION=0.25

case "${SMOKE:-0}" in
  1)
    MODE="smoke"
    SMOKE_ITERATIONS=480
    # Three iterations past 477 reach no evaluation, so no clip can exist; the smoke gates the
    # resume path, not the artifact schedule, and turns the clip guard off.
    VIDEO_EVERY=0
    export WANDB_MODE=disabled
    ;;
  0)
    MODE="full"
    VIDEO_EVERY=2
    ;;
  *)
    echo "kit-trudi-w0j-extend-500m: SMOKE must be 0 or 1, got '${SMOKE}'" >&2
    exit 1
    ;;
esac

REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry
kit_log_args train_trudi_mjlab.py

export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"
SOURCE_COMMIT="${SCALDP_COMMIT:-unrecorded}"

array_job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
array_cell="${SLURM_ARRAY_TASK_ID}"
# Pinned, not derived: a fresh job id would name a new directory and fork the run.
leg1_dir="trudi/reverse/${TASK}/${ARM}-full-stairs-${RESUME_JOB_ID}_s${SEED}"
if [ "$MODE" = smoke ]; then
  run_rel="trudi/reverse/${TASK}/${ARM}-extend-500m-smoke-${array_job}_${array_cell}_s${SEED}"
  mkdir -p "$LOGS/$run_rel"
  cp "$LOGS/$leg1_dir/$RESUME_CKPT_NAME" "$LOGS/$run_rel/$RESUME_CKPT_NAME"
  STOP_ARGS=(--max-iterations "$SMOKE_ITERATIONS")
else
  run_rel="$leg1_dir"
  STOP_ARGS=(--require-complete)
fi
# §4.1 identity via kit-naming (H-E31): the old w0j-extend-500m-… literal is
# now the purpose token; the arm and mode ride config metadata and the wandb
# tags, and uniqueness comes from the scheduler uid.
case "${MODE:-full}" in
  smoke) RUN_PURPOSE="${RUN_PURPOSE:-smoke}" ;;
  *)     RUN_PURPOSE="${RUN_PURPOSE:-ablation-w0j}" ;;
esac
export RUN_PURPOSE
export RUN_SITE="${RUN_SITE:-kit}" SEED
if [ "$MODE" = full ] && [ -z "${RUN_NAME:-}" ]; then
  echo "kit-trudi-w0j-extend-500m: continuation requires RUN_NAME set to the existing W&B display name" >&2
  exit 1
fi
run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
run_dir="/workspace/logs/${run_rel}"
host_run_dir="$LOGS/${run_rel}"

if [ ! -f "$host_run_dir/$RESUME_CKPT_NAME" ]; then
  echo "kit-trudi-w0j-extend-500m: missing $host_run_dir/$RESUME_CKPT_NAME" >&2
  exit 1
fi

echo "===== W-0j 500M EXTENSION | mode=$MODE arm=$ARM route=tanhrate config=$CONFIG curriculum_seed=$CURRICULUM_SEED initial_episode_clocks=randomized task=$TASK source_commit=$SOURCE_COMMIT working_commit=$SCALDP_WORKING_COMMIT profile=canonical_reverse_base format=v3 seed=$SEED num_envs=$NUM_ENVS rollout_steps=$ROLLOUT_STEPS iterations=$EXPECTED_ITERATIONS budget=$EXPECTED_BUDGET leg_end=$LEG_END resume_from=$run_dir/$RESUME_CKPT_NAME expected_log_det=$EXPECT_LOG_DET wandb_mode=$WANDB_MODE partition=${SLURM_JOB_PARTITION:-unknown} array_job=$array_job array_cell=$array_cell run=$run_name run_dir=$run_dir ====="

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
  --env TRUDI_STARTUP_DIAGNOSTICS="${run_dir}/training_start.json" \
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
    --video-every-n-evaluations "$VIDEO_EVERY" \
    "${STOP_ARGS[@]}" \
    --curriculum-audit --stop-on-signal \
    --resume "$run_dir/$RESUME_CKPT_NAME" \
    --initial-episode-clocks randomized \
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
  # Shared fail-closed verifier, marker mode, split at the leg-1 terminal so each leg keeps
  # its own gap budget. CPU work only, no --nv.
  apptainer exec \
    --env VERIFY_ITERATIONS="$EXPECTED_ITERATIONS" \
    --env VERIFY_TARGET="$EXPECTED_BUDGET" \
    --env VERIFY_EVAL_COUNT=100 \
    --env VERIFY_MONITOR_COUNT=50 \
    --env VERIFY_CLIP_COUNT=50 \
    --env VERIFY_LEG_END_TRANSITIONS="$LEG_END" \
    --env VERIFY_EVAL_MAX_GAP=1 \
    --env VERIFY_MONITOR_MAX_GAP=1 \
    --env VERIFY_CLIP_MAX_GAP=1 \
    --bind "$REPO:/workspace" \
    --bind "$LOGS:/workspace/logs" \
    --pwd /workspace \
    "$SIF" \
    python /workspace/containers/kit-trudi-verify-100m.py "$run_dir"
}

if [ "$status" -eq 0 ] && [ "$MODE" = full ]; then
  if ! verify_complete_artifacts; then
    echo "completion verifier failed for kit-trudi-w0j-extend-500m: $run_dir" >&2
    status=1
  fi
fi

trap - TERM
echo "===== W-0j 500M EXTENSION | mode=$MODE arm=$ARM exit=$status run_dir=$run_dir ====="
exit "$status"
