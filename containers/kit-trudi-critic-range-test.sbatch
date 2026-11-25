#!/bin/bash
# Short critic-range test for the `ctrlrange` action box (plan:
# docs/plans/ctrlrange-critic-range.md).
#
# WHY THIS EXISTS. The raw-route smoke 6922445 cell 0 died at iteration 2 on criterion 6.
# The cause was mjlab's action_rate_l2 reading the post-box action, which the tanh-rate
# route fixed; `ctrlrange` was then held rather than re-smoked, and it has never run on the
# cluster under that route. Chris reopened the lane on 2026-09-20 with 2 x 250M as the goal
# and short jobs first.
#
# WHAT IT RUNS. scripts/check_trudi_box_safety.py, not the trainer. The tool performs
# exactly --max-iterations 128-step collection rollouts, never enters evaluation or
# checkpoint scheduling, and writes safety.json / safety.md holding the numbers this
# question needs: critic.boundary_fraction_max, critic.return_target_min/max,
# support_restarts, the worst environment reward with its per-term breakdown, per-joint
# max velocity and past-stop penetration. Minutes per cell, not hours.
#
# THE CELLS. Four ctrlrange supports and the `rom` comparator, all on the tanh-rate route:
#
#   0  ctrlrange  [-60, 80]    151 atoms  bin 0.9333   baseline, shared.yaml's own support
#   1  ctrlrange  [-120, 80]   151 atoms  bin 1.3333   swallows the observed -117/-120 tail
#   2  ctrlrange  [-300, 100]  151 atoms  bin 2.6667   wide, coarse
#   3  ctrlrange  [-300, 100]  430 atoms  bin 0.9324   wide, bin width held at the baseline
#   4  rom        [-60, 80]    151 atoms  bin 0.9333   the arm that passed smoke 6923093
#
# Cells 2 and 3 are a pair and neither is readable alone: 2 widens the support and lets the
# bins coarsen, 3 widens it and pays for the resolution with a 430-output critic head.
#
# GATE SEMANTICS. The tool's gate is fail-closed and every cell reports it, but here a FAIL
# is data, not an error. Cell 0 exists to reproduce a number, and --position-gate report is
# set on every cell because `ctrlrange` drives joints past their stops BY DESIGN: gating on
# nominal-range overshoot would fail all five cells for a reason this test is not asking
# about. --velocity-gate report is set for the same reason: array 7086140 aborted every
# cell on the 60 rad/s joint-speed gate before any critic target existed. The reward
# already penalises that speed, so it is recorded, not a stop (Chris, 2026-09-21; the flag
# lives in scripts/check_trudi_box_safety.py and defaults to abort). The critic thresholds
# still gate.
#
# READ THE RESULT AS. boundary_fraction_max against criterion 6's 0.01, per support. That
# curve is the answer to "how do we run it". hl_gauss CLIPS targets into the support
# (trudi/networks.py:58), so a -132,374 outlier costs resolution, not stability — the
# quantity to move is the FRACTION at the edge, not the coverage of the minimum.
#
#   SCALDP_COMMIT=<stamp> sbatch containers/kit-trudi-critic-range-test.sbatch
#   ITERATIONS=4 SCALDP_COMMIT=<stamp> sbatch --array=0,4 containers/kit-trudi-critic-range-test.sbatch
#
# NEVER `--export`. The site's user-env retrieval requeue-holds any job submitted with an
# sbatch export list, in every form including ALL (four held jobs plus four probes,
# 2026-09-17/18; header of containers/ant-flat-submit.env). The assignment-prefix form above
# reaches the job through sbatch's default ALL export instead (probe 7036809). Non-export
# CLI options such as --array and --partition are fine.
#
# The parent must review this file, sync it and submit it; this lane never submits jobs.
# Partition follows the 2026-09-15 one-time A100-short test authorization, which was scoped
# to tests on the short partition and is not a durable grant. Re-probe the queue before
# submitting and ask Chris.

#SBATCH --array=0-4
#SBATCH --partition=gpu_a100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-critic-range-test
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out

set -euo pipefail

# Presence is forbidden even when the exported value is empty: check_trudi_box_safety.py
# refuses an inherited curriculum seed, and failing here is clearer than failing in-image.
if [[ ${TRUDI_CURRICULUM_SEED+x} ]]; then
  echo "kit-trudi-critic-range-test: TRUDI_CURRICULUM_SEED must not be set for this fresh test" >&2
  exit 1
fi

# Closed cell mapping. An unset or unexpected array index dies before the shared helper.
case "${SLURM_ARRAY_TASK_ID:-}" in
  0)
    ARM="ctrlrange-base"
    CONFIG="configs/trudi/stairs_ctrlrange_critictest_base.yaml"
    EXPECT_LOG_DET="64.22421364374877"
    SUPPORT="[-60,80]"
    ATOMS=151
    ;;
  1)
    ARM="ctrlrange-w120"
    CONFIG="configs/trudi/stairs_ctrlrange_critictest_w120.yaml"
    EXPECT_LOG_DET="64.22421364374877"
    SUPPORT="[-120,80]"
    ATOMS=151
    ;;
  2)
    ARM="ctrlrange-w300"
    CONFIG="configs/trudi/stairs_ctrlrange_critictest_w300.yaml"
    EXPECT_LOG_DET="64.22421364374877"
    SUPPORT="[-300,100]"
    ATOMS=151
    ;;
  3)
    ARM="ctrlrange-w300fine"
    CONFIG="configs/trudi/stairs_ctrlrange_critictest_w300fine.yaml"
    EXPECT_LOG_DET="64.22421364374877"
    SUPPORT="[-300,100]"
    ATOMS=430
    ;;
  4)
    ARM="rom-base"
    CONFIG="configs/trudi/stairs_rom_critictest_base.yaml"
    EXPECT_LOG_DET="39.422677237722475"
    SUPPORT="[-60,80]"
    ATOMS=151
    ;;
  *)
    echo "kit-trudi-critic-range-test: array index must be 0-4 (see the cell table in this file), got '${SLURM_ARRAY_TASK_ID:-}'" >&2
    exit 1
    ;;
esac

# ITERATIONS is the only bounded override. Validated as a decimal spelling without
# arithmetic on untrusted input, so malformed, negative, decimal and huge values cannot
# reach the shared helper. 8 rollouts doubles the local 4070 check's window; the tool's own
# default is 4.
ITERATIONS_RAW="${ITERATIONS-8}"
if [[ ! "$ITERATIONS_RAW" =~ ^[0-9]+$ ]]; then
  echo "kit-trudi-critic-range-test: ITERATIONS must be an integer in [1,24], got '$ITERATIONS_RAW'" >&2
  exit 1
fi
ITERATIONS_DECIMAL="$ITERATIONS_RAW"
while [[ "$ITERATIONS_DECIMAL" == 0* && "$ITERATIONS_DECIMAL" != "0" ]]; do
  ITERATIONS_DECIMAL="${ITERATIONS_DECIMAL#0}"
done
# shellcheck disable=SC2071  # string compare is deliberate, as in kit-trudi-box-test.sbatch:
# the regex above proved every character is a digit and this branch runs only at length 2,
# so lexicographic and numeric order agree and no arithmetic touches unvalidated input.
if [[ "${#ITERATIONS_DECIMAL}" -gt 2 ]] || {
  [[ "${#ITERATIONS_DECIMAL}" -eq 2 ]] && [[ "$ITERATIONS_DECIMAL" > "24" ]]
}; then
  echo "kit-trudi-critic-range-test: ITERATIONS must be an integer in [1,24], got '$ITERATIONS_RAW'" >&2
  exit 1
fi
ITERATIONS=$((10#$ITERATIONS_DECIMAL))
if (( ITERATIONS < 1 || ITERATIONS > 24 )); then
  echo "kit-trudi-critic-range-test: ITERATIONS must be an integer in [1,24], got '$ITERATIONS_RAW'" >&2
  exit 1
fi

TASK="Unitree-G1-Stairs"
SEED=0
# 4096 pins the campaign contract. The local route check ran 1024, and whether its clean
# boundary fraction survives campaign shape is half the question this array asks.
NUM_ENVS=4096
ROLLOUT_STEPS=128
TRANSITIONS=$(( NUM_ENVS * ROLLOUT_STEPS * ITERATIONS ))
export SCALDP_ACTION_TORQUE_FRACTION=0.25

REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry

export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"
SOURCE_COMMIT="${SCALDP_COMMIT:-unrecorded}"
job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
cell="${SLURM_ARRAY_TASK_ID}"
# §4.1 identity via kit-naming (H-E31): the old critictest-… literal is now a
# probe purpose (this launcher probes critic range behaviour, it does not
# ablate the action space); the arm variant rides config metadata and the
# scheduler uid keeps names unique.
RUN_PURPOSE="${RUN_PURPOSE:-probe}"
export RUN_PURPOSE
export RUN_SITE="${RUN_SITE:-kit}" SEED
run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
run_dir="/workspace/logs/trudi/reverse/${TASK}/${run_name}"

echo "===== TruDi critic-range test | arm=$ARM config=$CONFIG support=$SUPPORT atoms=$ATOMS task=$TASK source_commit=$SOURCE_COMMIT working_commit=$SCALDP_WORKING_COMMIT seed=$SEED num_envs=$NUM_ENVS rollout_steps=$ROLLOUT_STEPS iterations=$ITERATIONS transitions=$TRANSITIONS expected_log_det=$EXPECT_LOG_DET action_torque_fraction=$SCALDP_ACTION_TORQUE_FRACTION partition=${SLURM_JOB_PARTITION:-unknown} job=$job cell=$cell run=$run_name run_dir=$run_dir ====="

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
  --env PYTHONDONTWRITEBYTECODE=1 \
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
  python -B -u scripts/check_trudi_box_safety.py \
    --config "$CONFIG" \
    --output "$run_dir" \
    --expect-action-bounds-log-det "$EXPECT_LOG_DET" \
    --device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" \
    --max-iterations "$ITERATIONS" \
    --position-gate report --velocity-gate report &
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

# The tool exits non-zero on a gate FAIL. That is the measurement here, not a launcher
# error, so the cell prints the verdict and preserves the exit code without interpreting it.
echo "===== TruDi critic-range test | arm=$ARM support=$SUPPORT atoms=$ATOMS exit=$status run_dir=$run_dir ====="
if [ -f "$LOGS/trudi/reverse/${TASK}/${run_name}/safety.md" ]; then
  cat "$LOGS/trudi/reverse/${TASK}/${run_name}/safety.md"
fi
exit "$status"
