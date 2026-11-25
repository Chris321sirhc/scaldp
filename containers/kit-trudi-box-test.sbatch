#!/bin/bash
# Short A100 box test for the W-0j action boxes and the hip-roll box.
#
# This is a five-cell test array, not a campaign launcher and not a full-run interface:
# cell 0 is identity, cell 1 is W-0j arm (a), cell 2 is the scratch option (b), cell 3 is
# the hip-roll box (knees, ankles and hip rolls) under the same training command, and
# cell 4 runs scripts/check_trudi_box_safety.py on the hip-roll box with
# --position-gate report. Chris authorized cells 0-2 on 2026-09-15; they ran as array
# 6941911. Cells 3 and 4 follow docs/plans/hiproll-box.md and are submitted with --array=3-4.
# The parent must review this file, sync it and submit it; this lane never submits jobs.
#
# Config evaluation cadence stays at 5M transitions. At the default 12 iterations the
# first evaluation lands at iteration 10 and VIDEO_EVERY=1 records one clip. For 1–9
# iterations no 5M evaluation is reachable, so VIDEO_EVERY=0 disables clip scheduling and
# avoids the trainer's no-clip startup refusal. At 24 iterations, VIDEO_EVERY=1 records
# two clips. This is a launcher choice; shared.yaml and the 250M overlays are unchanged.
# Cell 4 never evaluates or records clips. Its pass rule is defined at exactly 12
# iterations, so it refuses any other ITERATIONS value.

#SBATCH --array=0-4
#SBATCH --partition=gpu_a100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-box-test
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out

set -euo pipefail

# Presence is forbidden even when the exported value is empty. This must run before the
# shared helper can source kit-env.sh or execute any host/in-image preflight.
if [[ ${TRUDI_CURRICULUM_SEED+x} ]]; then
  echo "kit-trudi-box-test: TRUDI_CURRICULUM_SEED must not be set for this fresh test" >&2
  exit 1
fi

# Closed cell mapping. Invalid array ids fail before the helper and before any launch.
KIND="train"
case "${SLURM_ARRAY_TASK_ID:-}" in
  0)
    ARM="identity"
    CONFIG="configs/trudi/stairs_identity_tanhrate_boxtest.yaml"
    EXPECT_LOG_DET="0.0"
    ENTROPY_TARGET="116.0"
    ;;
  1)
    ARM="a"
    CONFIG="configs/campaigns/2026-09-15-kneeankle-250m.yaml"
    EXPECT_LOG_DET="4.507085541303505"
    ENTROPY_TARGET="111.49291445869649"
    ;;
  2)
    ARM="b"
    CONFIG="configs/trudi/stairs_kneeankle_capped_boxtest.yaml"
    EXPECT_LOG_DET="2.997877831666494"
    ENTROPY_TARGET="113.00212216833351"
    ;;
  3)
    ARM="hiproll"
    CONFIG="configs/campaigns/2026-09-15-kneeankle-hiproll-250m.yaml"
    EXPECT_LOG_DET="6.0590307564472035"
    ENTROPY_TARGET="109.9409692435528"
    ;;
  4)
    ARM="hiproll-safety"
    KIND="safety"
    CONFIG="configs/campaigns/2026-09-15-kneeankle-hiproll-250m.yaml"
    EXPECT_LOG_DET="6.0590307564472035"
    ENTROPY_TARGET="109.9409692435528"
    ;;
  *)
    echo "kit-trudi-box-test: array index must be 0 (identity), 1 (a), 2 (b), 3 (hiproll) or 4 (hiproll safety check), got '${SLURM_ARRAY_TASK_ID:-}'" >&2
    exit 1
    ;;
esac

# ITERATIONS is the only bounded test override. Validate its decimal spelling and range
# without arithmetic on untrusted input, so malformed, negative, decimal and huge values
# cannot overflow before this launcher reaches the shared helper.
ITERATIONS_RAW="${ITERATIONS-12}"
if [[ ! "$ITERATIONS_RAW" =~ ^[0-9]+$ ]]; then
  echo "kit-trudi-box-test: ITERATIONS must be an integer in [1,24], got '$ITERATIONS_RAW'" >&2
  exit 1
fi
ITERATIONS_DECIMAL="$ITERATIONS_RAW"
while [[ "$ITERATIONS_DECIMAL" == 0* && "$ITERATIONS_DECIMAL" != "0" ]]; do
  ITERATIONS_DECIMAL="${ITERATIONS_DECIMAL#0}"
done
if [[ "${#ITERATIONS_DECIMAL}" -gt 2 ]] || {
  [[ "${#ITERATIONS_DECIMAL}" -eq 2 ]] && [[ "$ITERATIONS_DECIMAL" > "24" ]]
}; then
  echo "kit-trudi-box-test: ITERATIONS must be an integer in [1,24], got '$ITERATIONS_RAW'" >&2
  exit 1
fi
ITERATIONS=$((10#$ITERATIONS_DECIMAL))
if (( ITERATIONS < 1 || ITERATIONS > 24 )); then
  echo "kit-trudi-box-test: ITERATIONS must be an integer in [1,24], got '$ITERATIONS_RAW'" >&2
  exit 1
fi
if [[ "$KIND" == "safety" ]] && (( ITERATIONS != 12 )); then
  echo "kit-trudi-box-test: cell 4 (hiproll safety check) runs exactly 12 iterations, got '$ITERATIONS_RAW'" >&2
  exit 1
fi

TASK="Unitree-G1-Stairs"
SEED=0
NUM_ENVS=4096
ROLLOUT_STEPS=128
TRANSITIONS=$(( NUM_ENVS * ROLLOUT_STEPS * ITERATIONS ))
export SCALDP_ACTION_TORQUE_FRACTION=0.25

# At 4096*128 transitions per iteration, iteration 10 is the first 5M evaluation.
if (( ITERATIONS >= 10 )); then
  VIDEO_EVERY=1
else
  VIDEO_EVERY=0
fi

REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry
kit_log_args train_trudi_mjlab.py

export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"
SOURCE_COMMIT="${SCALDP_COMMIT:-unrecorded}"
job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
cell="${SLURM_ARRAY_TASK_ID}"
# §4.1 identity via kit-naming (H-E31): the old boxtest-… literal is now the
# purpose token; the arm under test rides config metadata, and uniqueness
# comes from the scheduler uid.
RUN_PURPOSE="${RUN_PURPOSE:-ablation-boxtest}"
export RUN_PURPOSE
export RUN_SITE="${RUN_SITE:-kit}" SEED
run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
run_dir="/workspace/logs/trudi/reverse/${TASK}/boxtest-${ARM}-stairs-${job}_${cell}_s${SEED}"

if [[ "$KIND" == "safety" ]]; then
  # The verdict is the tool's own gate block in $run_dir/safety.json and its exit code.
  RUN_CMD=(python -u scripts/check_trudi_box_safety.py
    --config "$CONFIG"
    --output "$run_dir"
    --expect-action-bounds-log-det "$EXPECT_LOG_DET"
    --device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" --max-iterations "$ITERATIONS"
    --position-gate report)
else
  RUN_CMD=(python -u scripts/train_trudi_mjlab.py "$TASK"
    --config "$CONFIG"
    --profile canonical_reverse_base
    --expect-action-bounds-log-det "$EXPECT_LOG_DET"
    --device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" --max-iterations "$ITERATIONS"
    --video-every-n-evaluations "$VIDEO_EVERY"
    --curriculum-audit --stop-on-signal
    --run-dir "$run_dir"
    ${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"}
    --run-name "$run_name")
fi

echo "===== TruDi short box test | arm=$ARM kind=$KIND config=$CONFIG task=$TASK source_commit=$SOURCE_COMMIT working_commit=$SCALDP_WORKING_COMMIT profile=canonical_reverse_base format=v3 seed=$SEED num_envs=$NUM_ENVS rollout_steps=$ROLLOUT_STEPS iterations=$ITERATIONS transitions=$TRANSITIONS video_every_n_evaluations=$VIDEO_EVERY expected_log_det=$EXPECT_LOG_DET entropy_target=$ENTROPY_TARGET action_torque_fraction=$SCALDP_ACTION_TORQUE_FRACTION wandb_mode=$WANDB_MODE partition=${SLURM_JOB_PARTITION:-unknown} job=$job cell=$cell run=$run_name run_dir=$run_dir ====="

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
  "${RUN_CMD[@]}" &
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
trap - TERM
echo "===== TruDi short box test | arm=$ARM kind=$KIND exit=$status run_dir=$run_dir ====="
exit "$status"
