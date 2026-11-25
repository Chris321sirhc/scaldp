#!/bin/bash
# Base TruDi arm on task Ant-Flat, seed 0 — the flat-plane reference arm of the
# Ant-Flat bring-up lane (.agent/plans/ant/ant-flat-bring-up.md). Reduced from
# containers/kit-trudi-base250m.sbatch: one file drives one task, so the
# task/config mapping below is a closed set of one and nothing is parameterized.
#
#   sbatch --job-name=ant-flat-base containers/kit-trudi-ant-flat-base.sbatch
#
# NEVER add --export to this submit: the site's user-env retrieval requeue-holds
# any job carrying an --export list (see containers/ant-flat-submit.env).
#
# THE BUDGET IS A CONFIG OVERLAY, NOT --max-iterations. trudi/runner.py:558 drives
# the loop from training.total_transitions, and --max-iterations is documented in
# the CLI as a smoke override. configs/trudi/ant_flat.yaml carries the task
# identity and the budget; this launcher never passes an iteration count.
#
# budget: measured on the cluster, not from G1 numbers. The 8 h / 250 M
# arithmetic that justifies kit-trudi-base250m's wall is G1-measured and does
# not transfer to Ant-Flat (different env shape, no terrain curriculum). H100
# dev smoke 2026-09-18 (job 7036061): 16.0 s per 524,288-transition iteration
# at 4096 envs (16.5 s first, JIT) ~= 3.1e-5 s/transition -> the overlay's
# 50M budget = 95 iterations ~= 26 min; --time=01:00:00 adds margin. A
# 250M-class budget ~= 2.1 h at this rate and its own decision.
#
# NO --curriculum-audit. That flag drives the G1 terrain-curriculum audit
# machinery; Ant-Flat has no curriculum, so there is nothing to audit.
# --stop-on-signal is kept: the wall-clock checkpoint behaviour below needs it.
#
# A wall-clock hit still lands a checkpoint: --signal=B:TERM@60 plus
# --stop-on-signal stops after the current learner iteration and writes
# model_final.pt rather than losing the allocation.
#
# RUN DIRECTORY CARRIES THE JOB ID, NOT ONLY A TIMESTAMP, so two runs can never
# resolve to one <timestamp> directory and interleave checkpoints into it. The
# collision that motivates this is docs/continuous/run-details.md#T3.
#
# PARTITION. gpu_h100_short is selected for the measured 30-minute 50M run. Queue wait
# on this site
# moves by hours inside a day; RE-PROBE BEFORE SUBMITTING and do not trust a
# recorded figure:
#   containers/kit-probe.sh wait
#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00              # measured 2026-09-18 on H100 (job 7036061): 16.0 s per
                                     # 524,288-transition iteration at 4096 envs (16.5 s first,
                                     # JIT) -> the overlay's 50M budget = 95 iterations ~= 26 min
                                     # training; 1 h keeps a >2x margin for JIT, startup and the
                                     # final checkpoint. A 250M-class budget ~= 2.1 h at this rate
                                     # and would need its own decision (and a larger wall).
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=ant-flat-base
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail

# No --export needed: the task defaults here, so a plain `sbatch -D` submit
# works (the site's env retrieval rejects path values in --export anyway).
# An unset or misspelled override must be a loud failure here rather than a
# registration error on the node hours later, so the mapping stays a closed
# set of one.
TASK="${TASK:-Ant-Flat}"
case "${TASK:-}" in
  Ant-Flat) : ;;
  *)
    echo "kit-trudi-ant-flat-base: set TASK=Ant-Flat (got '${TASK:-}')" >&2
    exit 1 ;;
esac
# The overlay is a submit-shell value (TRUDI_CONFIG=y sbatch ..., no --export),
# whitelisted for the same closed-set reason: the bring-up 50M budget
# (ant_flat.yaml) and the preregistered 131M campaign overlay
# (ant_flat_vs_ppo.yaml, docs/reports/2026-09-19-ant-vs-ppo/prereg.md) are the only
# choices. Anything else is a loud failure here, not a node-side surprise.
TRUDI_CONFIG="${TRUDI_CONFIG:-configs/trudi/ant_flat.yaml}"
case "$TRUDI_CONFIG" in
  configs/trudi/ant_flat.yaml|configs/trudi/ant_flat_vs_ppo.yaml) config="$TRUDI_CONFIG" ;;
  *)
    echo "kit-trudi-ant-flat-base: TRUDI_CONFIG must be configs/trudi/ant_flat.yaml or configs/trudi/ant_flat_vs_ppo.yaml (got '$TRUDI_CONFIG')" >&2
    exit 1 ;;
esac

# Shared launch invariants (T25): sources kit-env.sh, makes LOGS/CACHE, runs the
# pre-compute preflight, builds KIT_WANDB_ENV and KIT_TMP_BIND.
# The Ant tree is fixed at $HOME/scaldp-ant and its submit values (REPO,
# WANDB_MODE, TRUDI_ARGS) live in the branch-controlled file below, never on
# the sbatch CLI: the site's user-env retrieval requeue-holds any job
# submitted with an --export list — any form, path value or scalar
# (2026-09-17/18). SLURM_SUBMIT_DIR cannot discover the tree — Slurm records
# the submit shell's cwd ($HOME) even under sbatch -D.
. "$HOME/scaldp-ant/containers/ant-flat-submit.env"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry
kit_log_args train_trudi_mjlab.py

# AFTER kit_launch_init, not before. kit-env.sh is what reads $REPO/.scaldp-commit into
# SCALDP_COMMIT, and the site has no git, so exporting this first (as B1 did) pins the
# working commit to "unrecorded" every time.
export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"

NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-0}"
# Extra train_trudi_mjlab.py flags, word-split on purpose (same pattern as the
# ARGS hook in kit-train-ant-flat.sbatch). The default comes from
# containers/ant-flat-submit.env: the S-C12 video opt-out only, no iteration
# cap — a plain submit is the real 50M run. A smoke passes its cap on the
# submit shell instead: TRUDI_ARGS="--max-iterations 3" sbatch ... (and must
# keep the video opt-out; see the env file).
# Flat-safe evaluation flags are fixed in the python call below, not in
# TRUDI_ARGS, so overriding smoke arguments cannot drop them.
TRUDI_ARGS="${TRUDI_ARGS:-}"
RUN_ALGO=ctrudi
RUN_PURPOSE=ant-flat-base
# Ant-Flat has no scan-noise axis: kit_mode_slug falls through to the G1 bare-id
# token `uniformnoise`, which would name a condition this task does not have.
RUN_MODE=nonoise
export SEED RUN_ALGO RUN_PURPOSE RUN_MODE
export RUN_SITE="${RUN_SITE:-kit}"
job="${SLURM_JOB_ID:-manual}"

# kit_run_name lives in containers/kit-naming.sh, which kit-env.sh sources. It derives the
# uid from the scheduler rather than the clock, so the name is unique per job by
# construction: ant-flat-base.ctrudi-ant-flat-nonoise-s0-job<id>.
run_name="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
# The seed is in the directory name, not only the banner: two runs of the same
# task must never share a run dir, and a bare _s0 would mislabel seeds 1000+
# (the preregistered campaign's five seeds). The job id keeps it unique anyway.
# RUN_DIR overrides the whole path for chained-leg runs, where every leg of one
# seed must write into one directory and resume the previous leg's
# model_final.pt (pass RUN_DIR from the submitting shell, no --export).
RUN_DIR="${RUN_DIR:-/workspace/logs/trudi/reverse/${TASK}/${run_name}}"
run_dir_host="$LOGS/trudi/reverse/${TASK}/$(basename "$RUN_DIR")"
if [[ "$RUN_DIR" == /workspace/logs/* ]]; then
  run_dir_host="$LOGS/${RUN_DIR#/workspace/logs/}"
fi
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
resume_args=()
if [ -n "$resume_checkpoint" ]; then
  resume_args=(--resume "/workspace/logs/${resume_checkpoint#"$LOGS"/}")
fi

echo "===== ant-flat-base | task=$TASK config=$config profile=canonical_reverse_base format=3 seed=$SEED num_envs=$NUM_ENVS transitions_per_iteration=$(( NUM_ENVS * 128 )) run=$run_name run_dir=$RUN_DIR parent_working=$SCALDP_WORKING_COMMIT ====="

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
  --env RUN_ALGO=ctrudi \
  --env RUN_NAME="$run_name" \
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
    --config "$config" \
    --device cuda:0 --num-envs "$NUM_ENVS" --seed "$SEED" \
    --stop-on-signal \
    --no-fix-evaluation-terrain --no-twist-metrics \
    --run-dir "$RUN_DIR" \
    "${resume_args[@]}" \
    ${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"} \
    --run-name "$run_name" \
    $TRUDI_ARGS &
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
echo "===== ant-flat-base | task=$TASK exit=$status ====="
exit "$status"
