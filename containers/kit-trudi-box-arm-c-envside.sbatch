#!/bin/bash
# Base TruDi arm C: the ratified teacherbox in the ENVIRONMENT, not the policy.
# Task Unitree-G1-Stairs-TeacherBox, one job straight to 500M (spine S-T-ENVSIDE-ARM-C).
#
# [USER DECISION] Chris, 2026-09-21: build arm C and get it onto the cluster ASAP; he needs
# at least 250M, better 500M, before answering the TruDi author. Arm B put the mapping
# a = b + c*tanh(x) inside the policy (log-det 15.618, +64 return units through the
# bootstrap, slow learning, right-heel limp). Arm C puts the same mapping in the env action
# term instead: the policy stays plain tanh on [-1,1] (log-det 0.0, entropy target 116) and
# the env applies scale = G1_ACTION_SCALE*c, offset = q0 + G1_ACTION_SCALE*b. Joint targets
# match arm B to 4.44e-16. B vs C isolates placement from box shape.
# Design, touch list, hazard: docs/plans/env-side-action-box.md.
#
# DIFFERS FROM kit-trudi-box-arms-250m.sbatch (arm B, cell 0) in exactly:
#   - TASK  Unitree-G1-Stairs-TeacherBox (was Unitree-G1-Stairs); the box lives in the id.
#   - CONFIG stairs_teacherbox_envside500m.yaml: action_bounds 1.0, no action_rate route.
#   - EXPECT_LOG_DET 0.0 (was 15.618156843436758); ENTROPY_TARGET 116 (was 100.38).
#   - No ROUTE key: at c=1 the tanh-rate route is bit-identical to mjlab's own term.
#   - Single cell, one leg to 500M. The 5M grid puts a checkpoint + evaluation at exactly
#     250,085,376 transitions (iteration 477 = arm B's 250M point) inside this same job,
#     so 250M is read without a seeded-resume confound.
# Everything else equals arm B: seed 0, 4096 envs, rollout 128, canonical_reverse_base v3,
# torque fraction 0.25, evaluation conditions and cadence, the pinned W&B key set.
#
# SMOKE FIRST. SMOKE=1 caps the run at 24 iterations (12,582,912 transitions): evaluations
# at 5M and 10M, monitor_current and one clip at 10M, metrics and video online in W&B.
#
#   sbatch --partition=gpu_h100_short --time=00:30:00 --export=ALL,SMOKE=1 containers/kit-trudi-box-arm-c-envside.sbatch   # WRONG: --export leaves jobs held here
# Pass SMOKE through the submitting shell instead (hub KIT reference: --export holds jobs):
#   SMOKE=1 sbatch --partition=gpu_h100_short --time=00:30:00 containers/kit-trudi-box-arm-c-envside.sbatch
#   sbatch containers/kit-trudi-box-arm-c-envside.sbatch        # the real 500M run
#
# BUDGET AND WALL. 500M at 524,288 transitions/iteration is 954 iterations. Arm B's leg 1
# took 4:41:43 for 250M, so 500M in one job is ~9.5 h; the 14 h wall below leaves margin for
# a wider box's longer episodes. KIT allows up to 72 h. Size from the smoke's per-iteration
# timing before the real submit.
#
# DENSITY. --expect-action-bounds-log-det 0.0 refuses to start if the resolved box is not
# the identity in policy space. train/critic_boundary_fraction is the check against the
# [-60, 80] critic support; at log-det 0.0 the +64 shove arm B carried does not exist.

#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=14:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-box-arm-c-envside
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail

ARM="teacherbox-envside"
TASK="Unitree-G1-Stairs-TeacherBox"
CONFIG="configs/trudi/stairs_teacherbox_envside500m.yaml"
EXPECT_LOG_DET="0.0"
ENTROPY_TARGET="116"
SEED=0
NUM_ENVS=4096
ROLLOUT_STEPS=128
VIDEO_EVERY=2
export SCALDP_ACTION_TORQUE_FRACTION=0.25

case "${SMOKE:-0}" in
  1)
    MODE="smoke"
    ITERATIONS=24
    ITERATION_ARGS=(--max-iterations "$ITERATIONS")
    ;;
  0)
    MODE="full"
    ITERATIONS=954
    # --require-complete writes run_complete.json after a full-budget, signal-free return,
    # for the shared completion verifier. A smoke stops at 24 iterations by design, so it
    # must not request completion.
    ITERATION_ARGS=(--require-complete)
    ;;
  *)
    echo "kit-trudi-box-arm-c-envside: SMOKE must be 0 or 1, got '${SMOKE}'" >&2
    exit 1
    ;;
esac
TRANSITIONS=$(( NUM_ENVS * ROLLOUT_STEPS * ITERATIONS ))

REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry
kit_log_args train_trudi_mjlab.py

export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"
SOURCE_COMMIT="${SCALDP_COMMIT:-unrecorded}"

job_id="${SLURM_JOB_ID:-manual}"
# §4.1 identity via kit-naming (H-E31): the old box-arm-c-… literal is now the
# purpose token, the env count is config metadata, and uniqueness comes from
# the scheduler uid. The envside teacherbox is an Arm-C ablation on this task.
case "${MODE:-full}" in
  smoke) RUN_PURPOSE="${RUN_PURPOSE:-smoke}" ;;
  *)     RUN_PURPOSE="${RUN_PURPOSE:-ablation-armc}" ;;
esac
export RUN_PURPOSE
export RUN_SITE="${RUN_SITE:-kit}" SEED
run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
run_dir="/workspace/logs/trudi/reverse/${TASK}/box-arm-c-${MODE}-${ARM}-${job_id}_s${SEED}"

echo "===== Base TruDi arm C (env-side teacherbox) | mode=$MODE arm=$ARM config=$CONFIG task=$TASK source_commit=$SOURCE_COMMIT working_commit=$SCALDP_WORKING_COMMIT profile=canonical_reverse_base format=v3 seed=$SEED num_envs=$NUM_ENVS rollout_steps=$ROLLOUT_STEPS iterations=$ITERATIONS transitions=$TRANSITIONS video_every_n_evaluations=$VIDEO_EVERY expected_log_det=$EXPECT_LOG_DET entropy_target=$ENTROPY_TARGET action_torque_fraction=$SCALDP_ACTION_TORQUE_FRACTION wandb_mode=$WANDB_MODE partition=${SLURM_JOB_PARTITION:-unknown} job=$job_id run=$run_name run_dir=$run_dir ====="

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
  python -u scripts/train_trudi_mjlab.py "$TASK" \
    --config "$CONFIG" \
    --profile canonical_reverse_base \
    --expect-action-bounds-log-det "$EXPECT_LOG_DET" \
    --device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" \
    ${ITERATION_ARGS[@]+"${ITERATION_ARGS[@]}"} \
    --video-every-n-evaluations "$VIDEO_EVERY" \
    --curriculum-audit --stop-on-signal \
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
trap - TERM
echo "===== Base TruDi arm C (env-side teacherbox) | mode=$MODE arm=$ARM exit=$status run_dir=$run_dir ====="
exit "$status"
