#!/bin/bash
# Action-matching TruDi student on task Ant-Flat, seed 0 — arm A3 of the Ant-Flat
# comparison (.agent/plans/ant/ant-flat-bring-up.md, hub node H-E8-A3). Modelled on
# containers/kit-trudi-ant-flat-base.sbatch: one file drives one task, so the
# task/config mapping below is a closed set of one and nothing is parameterized.
#
#   TEACHER_PATH=/workspace/logs/ant-ppo-teacher/model_final.pt \
#     sbatch --job-name=ant-flat-am containers/kit-trudi-ant-flat-action-matching.sbatch
#
# TEACHER PATH COMES FROM THE SUBMITTING SHELL, never from an sbatch --export list:
# the site's user-env retrieval requeue-holds any job carrying one (see
# containers/ant-flat-submit.env). The launcher binds the teacher's directory into
# the container read-only at the same path, so the recorded teacher_path in
# resolved_config.yaml is the path the submitting shell named.
#
# THE BUDGET IS A CONFIG OVERLAY, NOT --max-iterations. AM_CONFIG selects the
# overlay from the submit shell (whitelist below; default is the bring-up
# configs/trudi/action_matching_ant_flat.yaml; the A3 campaign overlay is
# configs/trudi/action_matching_ant_flat_vs_ppo.yaml). This launcher never
# passes an iteration count. A smoke passes its cap on the submit shell:
# MAX_ITERATIONS=3 sbatch ... (see below). A chained continuation leg passes
# RESUME=<previous leg's model_final.pt> and RUN_DIR=<the shared run dir> the
# same way.
#
# NO --no-fix-evaluation-terrain / --no-twist-metrics. The Base Ant launcher passes
# those to train_trudi_mjlab.py; train_trudi_action_matching.py has no such flags.
# The flat-safe behaviour is derived from the task table instead
# (trudi/action_matching.py ACTION_MATCHING_TASK_CONTRACTS): Ant-Flat evaluates
# twist-free and the G1 terrain machinery (stairs slice, monitor, clips) is refused
# at runner construction.
#
# NO --curriculum-audit. That flag drives the G1 terrain-curriculum audit machinery;
# Ant-Flat has no curriculum, so there is nothing to audit. --stop-on-signal is kept:
# the wall-clock checkpoint behaviour below needs it.
#
# A wall-clock hit still lands a checkpoint: --signal=B:TERM@60 plus
# --stop-on-signal stops after the current learner iteration and writes
# model_final.pt rather than losing the allocation.
#
# RUN DIRECTORY CARRIES THE JOB ID, NOT ONLY A TIMESTAMP, so two runs can never
# resolve to one <timestamp> directory and interleave checkpoints into it
# (docs/continuous/run-details.md#T3).
#
# PARTITION/WALL. gpu_h100_short like the Base Ant arm. The Base arm measured
# 16.0 s per 524,288-transition iteration at 4096 envs (job 7036061); the
# action-matching lane adds a teacher forward pass and the Huber distance per
# collection step, which the G1 campaign absorbs at a comparable rate. The A3
# budget decision (and its own wall) belongs to the A3 brief — re-measure on the
# first real run before trusting that arithmetic here.
#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=ant-flat-am
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail

# No --export needed: the task and config default here, so a plain `sbatch -D`
# submit works. The teacher path must be exported by the submitting shell; an unset
# or misspelled TEACHER_PATH must be a loud failure HERE rather than a registration
# error on the node hours later.
TASK="${TASK:-Ant-Flat}"
case "${TASK:-}" in
  Ant-Flat) : ;;
  *)
    echo "kit-trudi-ant-flat-action-matching: set TASK=Ant-Flat (got '${TASK:-}')" >&2
    exit 1 ;;
esac
# The overlay is a submit-shell value (AM_CONFIG=y sbatch ..., no --export),
# whitelisted like the Base arm's TRUDI_CONFIG: the bring-up budget
# (action_matching_ant_flat.yaml) and the A3 campaign overlay
# (action_matching_ant_flat_vs_ppo.yaml, hub node H-E8-A3: the preregistered
# 131,072,000-transition budget at the 13,107,200 grid cadence) are the only
# choices. Anything else is a loud failure here, not a node-side surprise.
AM_CONFIG="${AM_CONFIG:-configs/trudi/action_matching_ant_flat.yaml}"
case "$AM_CONFIG" in
  configs/trudi/action_matching_ant_flat.yaml|configs/trudi/action_matching_ant_flat_vs_ppo.yaml) config="$AM_CONFIG" ;;
  *)
    echo "kit-trudi-ant-flat-action-matching: AM_CONFIG must be configs/trudi/action_matching_ant_flat.yaml or configs/trudi/action_matching_ant_flat_vs_ppo.yaml (got '$AM_CONFIG')" >&2
    exit 1 ;;
esac
TEACHER_PATH="${TEACHER_PATH:?set TEACHER_PATH to the frozen Ant PPO teacher checkpoint (model_*.pt)}"
if [ ! -f "$TEACHER_PATH" ]; then
  echo "kit-trudi-ant-flat-action-matching: no teacher checkpoint at $TEACHER_PATH" >&2
  exit 1
fi
TEACHER_DIR="$(cd "$(dirname "$TEACHER_PATH")" && pwd)"
TEACHER_PATH="$TEACHER_DIR/$(basename "$TEACHER_PATH")"

# Shared launch invariants (T25): sources kit-env.sh, makes LOGS/CACHE, runs the
# pre-compute preflight, builds KIT_WANDB_ENV and KIT_TMP_BIND.
# The Ant tree is fixed at $HOME/scaldp-ant and its submit values (REPO,
# WANDB_MODE) live in the branch-controlled file below, never on the sbatch CLI
# (2026-09-17/18 requeue-hold record). SLURM_SUBMIT_DIR cannot discover the tree —
# Slurm records the submit shell's cwd ($HOME) even under sbatch -D.
. "$HOME/scaldp-ant/containers/ant-flat-submit.env"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs \
  trudi.supervision.action_matching_config trudi.runs.action_matching_runner trudi.envs.oracle trudi.supervision.ppo trudi.runs.telemetry
kit_log_args train_trudi_action_matching.py

# AFTER kit_launch_init, not before. kit-env.sh is what reads $REPO/.scaldp-commit into
# SCALDP_COMMIT, and the site has no git, so exporting this first pins the working
# commit to "unrecorded" every time.
export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"

NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-0}"
# A smoke passes its iteration cap on the submit shell (like TRUDI_ARGS on the Base
# arm): MAX_ITERATIONS=3 sbatch ... Empty by default — a plain submit is the real run.
MAX_ITERATIONS="${MAX_ITERATIONS:-}"
max_iter_args=()
if [ -n "$MAX_ITERATIONS" ]; then
  max_iter_args=(--max-iterations "$MAX_ITERATIONS")
fi
# RESUME names the previous leg's checkpoint for a chained continuation leg
# (pair it with RUN_DIR pointing at the same directory). Optional: a plain
# submit starts from scratch. An existence check here keeps a typo a loud
# submit-time failure instead of a node-side crash. The trainer's seeded
# startup stays disengaged -- no --initial-episode-clocks, which the flat task
# cannot run (no tensor terrain_levels; the Base Ant arm's 7058310 record) --
# so a resumed leg restores the learner exactly and restarts the 4096 envs
# synchronized. That synchronized reset is the campaign's recorded deviation.
#
# RESUME IS A CONTAINER PATH, like RUN_DIR: the trainer reads it inside the
# container, where only /workspace/logs exists. The host check maps the leading
# /workspace/logs/ onto $LOGS (the directory bound there, set by kit_launch_init
# above). Any other prefix has no host counterpart and is refused. Resume smoke
# 7060151 failed because the check tested the container path on the host.
RESUME="${RESUME:-}"
resume_args=()
if [ -n "$RESUME" ]; then
  case "$RESUME" in
    /workspace/logs/*) resume_host="$LOGS/${RESUME#/workspace/logs/}" ;;
    *)
      echo "kit-trudi-ant-flat-action-matching: RESUME must be a container path under /workspace/logs/ (got '$RESUME')" >&2
      exit 1 ;;
  esac
  if [ ! -f "$resume_host" ]; then
    echo "kit-trudi-ant-flat-action-matching: RESUME set but no checkpoint at $RESUME (host path $resume_host)" >&2
    exit 1
  fi
  resume_args=(--resume "$RESUME")
fi
RUN_ALGO=trudi-action-matching
RUN_PURPOSE=ant-flat-am
# Ant-Flat has no scan-noise axis: kit_mode_slug falls through to the G1 bare-id
# token `uniformnoise`, which would name a condition this task does not have.
RUN_MODE=nonoise
export SEED RUN_ALGO RUN_PURPOSE RUN_MODE
export RUN_SITE="${RUN_SITE:-kit}"
job="${SLURM_JOB_ID:-manual}"

# kit_run_name lives in containers/kit-naming.sh, which kit-env.sh sources. It derives the
# uid from the scheduler rather than the clock, so the name is unique per job by
# construction: ant-flat-am.trudi-action-matching-ant-flat-nonoise-s0-job<id>.
run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
# RUN_DIR overrides the whole path for chained-leg runs, where every leg of one
# seed must write into one directory and resume the previous leg's
# model_final.pt (pass RUN_DIR from the submitting shell, no --export). The
# default keeps the job id and the seed in the directory name.
RUN_DIR="${RUN_DIR:-/workspace/logs/trudi/action_matching/${TASK}/${run_name}}"
run_dir_host="$LOGS/${RUN_DIR#/workspace/logs/}"
if [ -z "$RESUME" ]; then
  resume_checkpoint=""
  resume_iteration=-1
  for checkpoint in "$run_dir_host"/model_*.pt; do
    [ -f "$checkpoint" ] || continue
    iteration="${checkpoint##*/model_}"
    iteration="${iteration%.pt}"
    [[ "$iteration" =~ ^[0-9]+$ ]] || continue
    if (( 10#$iteration > resume_iteration )); then
      resume_checkpoint="$checkpoint"
      resume_iteration=$((10#$iteration))
    fi
  done
  if [ -n "$resume_checkpoint" ]; then
    resume_args=(--resume "/workspace/logs/${resume_checkpoint#"$LOGS"/}")
  fi
fi

echo "===== ant-flat-am | task=$TASK config=$config teacher=$TEACHER_PATH seed=$SEED num_envs=$NUM_ENVS run=$run_name run_dir=$RUN_DIR resume=${RESUME:-none} parent_working=$SCALDP_WORKING_COMMIT ====="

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
  --env RUN_ALGO=trudi-action-matching \
  --env RUN_NAME="$run_name" \
  --env WANDB_RUN_GROUP="$WANDB_RUN_GROUP" \
  --env WANDB_JOB_TYPE="$WANDB_JOB_TYPE" \
  --env WANDB_TAGS="$WANDB_TAGS" \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  --bind "${TEACHER_DIR}:${TEACHER_DIR}:ro" \
  ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
  --pwd /workspace \
  "$SIF" \
  python -u scripts/train_trudi_action_matching.py \
    --config "$config" \
    --teacher "$TEACHER_PATH" \
    --device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" \
    --stop-on-signal \
    --run-dir "$RUN_DIR" \
    ${max_iter_args[@]+"${max_iter_args[@]}"} \
    ${resume_args[@]+"${resume_args[@]}"} \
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
echo "===== ant-flat-am | task=$TASK exit=$status ====="
exit "$status"
