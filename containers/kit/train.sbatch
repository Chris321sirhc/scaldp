#!/bin/bash
# Managed training dispatch: native PPO, TruDi and action matching.
#
# The campaign values live in containers/kit/campaigns/<slug>.env. This file
# carries zero campaign values: no task, no config, no seed, no budget, no
# terrain name. tests/test_kit_campaign_launchers.py fails if one leaks in.
#
# SUBMIT ONLY THROUGH SUBMIT.SH, and never with an sbatch export list:
#
#   containers/kit/submit.sh <slug> train
#
# The site's user-env retrieval requeue-holds ANY job submitted with an
# `sbatch export` list, in every form (four held jobs plus four probes,
# 2026-09-17/18; containers/ant-flat-submit.env header). submit.sh sources the
# campaign .env into the submitting shell and calls sbatch plain, so the job
# body inherits every value through the plain submission environment -- the
# sanctioned channel (probe 7036809). PARTITION and TIME leave the .env as
# plain sbatch CLI options, which the site accepts.
#
# Required in the .env (fail-closed below; the launcher prints every name it
# is missing and exits before touching the site setup):
#   CAMPAIGN      date-first slug, ^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$
#   CONFIG        overlay under configs/, passed as --config
#   TASK          task id. train_trudi_mjlab.py takes it positionally.
#                 train_trudi_action_matching.py takes no task argument: the
#                 config's top-level task_id names the task, and the launcher
#                 refuses a TASK that disagrees with it.
#   ENTRY_POINT   train_trudi_mjlab.py | train_trudi_action_matching.py
#   SEED          passed as --seed
#   PARTITION     becomes --partition at submit time
#   TIME          becomes --time at submit time
#   RUN_PURPOSE   smoke | probe | capacity | repair | resume | warmstart |
#                 ablation-<slug> | none. Required so a campaign states its purpose;
#                 `none` declares a main run, whose §4.1 name has no purpose token.
#   RUN_ALGO      run identity: trudi-base | trudi-action-matching | ctrudi (the
#                 legacy format-1 records). Forwarded into the container by name
#                 and carried in the run's display name (run-naming-convention
#                 §4.2.1: new records name the algorithm, never bare ctrudi).
# Optional:
#   ARGS          extra entry-point flags, word-split (house convention);
#                 passed last, so a campaign flag can override a launcher default
#   ARRAY         becomes --array at submit time; submit.sh defaults 0-0
#   PROFILE       --profile, when the entry point accepts one
#   NUM_ENVS      --num-envs
#   ROLLOUT_STEPS banner arithmetic only (transitions per iteration); the
#                 config owns the rollout length itself
#   VIDEO_EVERY   --video-every-n-evaluations
#   SCALDP_*      forwarded into the container verbatim
#   GRID_AFTER_TRAINING=1  score the recipe's managed checkpoint grid in the same
#                 job once run_complete.json meets its target. Needs
#                 RUNTIME_EVIDENCE (in-container receipt path) and IMAGE_DIGEST,
#                 or the receipt directory $LOGS/receipts/ that build.sh writes.
#   GRID_MIN_SECONDS  wall time the grid needs; with less left, the job stops
#                 and the next chained leg scores it. Default 0 (always try).
#   GRID_ARGS     extra eval_checkpoint_grid.py flags, word-split
#
# LEGS. Every leg is idempotent: a cell whose run_complete.json meets its target
# skips training, and a complete grid.json skips scoring, so a spare chained leg
# costs seconds.
#
# ARRAY CELLS. One .env drives the whole array. Cell-specific values ride
# prefixed variables: CELL_<n>_<NAME> overrides <NAME> for array cell <n>,
# including ARGS (for example CELL_2_ARGS="--expect-action-bounds-log-det
# 3.5"). Unprefixed values are the defaults every cell inherits.
# See campaigns/README.md for the full convention.

#SBATCH --nodes=1
#SBATCH --gres=gpu:1                  # the repo has no multi-GPU path -> 1 GPU/job
#SBATCH --cpus-per-task=24            # matches DefCpuPerGPU on the H100 nodes
#SBATCH --signal=B:TERM@60
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out
# NOTE: --output is relative to the SUBMIT directory and Slurm opens it before
# this body runs, so slurm-logs/ must exist before the first submit. It is
# deliberately not absolute: the workspace moves when it expires and is
# re-allocated, and an #SBATCH header cannot read kit-env.sh.
# NOTE: no --partition, --time or --array line. They are campaign values and
# live in the .env; submit.sh passes them as plain CLI options. No --account
# line: the site derives it from the association.

set -euo pipefail

if (( $# )); then
  [[ $# -ge 3 && "$3" == /* ]] || { echo 'managed job requires SITE SLUG absolute-REPO' >&2; exit 2; }
  source "$3/containers/site-profile.sh"
  scaldp_job_load "$@"
fi

# --- array cell resolution ----------------------------------------------------
# Cell values ride prefixed variables in the campaign .env; this block is the
# only per-cell machinery the launcher keeps. Without a cell id -- a non-array
# submission -- every lookup lands on cell 0.
cell_id="${SLURM_ARRAY_TASK_ID:-0}"
cell_val() {  # cell_val NAME -> CELL_<id>_NAME if set, else NAME
  local name="$1" per_cell
  per_cell="CELL_${cell_id}_${name}"
  if [ -n "${!per_cell:-}" ]; then
    printf '%s\n' "${!per_cell}"
  else
    printf '%s\n' "${!name:-}"
  fi
}

ENTRY_POINT="$(cell_val ENTRY_POINT)"
CONFIG="$(cell_val CONFIG)"
TASK="$(cell_val TASK)"
SEED="$(cell_val SEED)"
PROFILE="$(cell_val PROFILE)"
NUM_ENVS="$(cell_val NUM_ENVS)"
ROLLOUT_STEPS="$(cell_val ROLLOUT_STEPS)"
VIDEO_EVERY="$(cell_val VIDEO_EVERY)"
ARGS="$(cell_val ARGS)"
RUN_PURPOSE="$(cell_val RUN_PURPOSE)"
# One array may mix trudi-base and trudi-action-matching cells (the final Go2 campaign).
RUN_ALGO="$(cell_val RUN_ALGO)"
RUN_TERRAIN="$(cell_val RUN_TERRAIN)"
GRID_MIN_SECONDS="$(cell_val GRID_MIN_SECONDS)"

# --- fail-closed campaign validation, BEFORE any site setup -------------------
# A launcher that starts an allocation on an incomplete campaign costs queue
# time and dies confusingly inside kit-env.sh. Print every name that is
# missing, then stop.
missing=()
for var in CAMPAIGN CONFIG TASK ENTRY_POINT SEED PARTITION TIME RUN_PURPOSE RUN_ALGO; do
  [ -n "${!var:-}" ] || missing+=("$var")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "kit/train.sbatch: refusing to launch - missing required campaign variables:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  echo "Set them in containers/kit/campaigns/<slug>.env and submit with:" >&2
  echo "  containers/kit/submit.sh <slug> train" >&2
  exit 1
fi

campaign_re='^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$'
if ! [[ "$CAMPAIGN" =~ $campaign_re ]]; then
  echo "kit/train.sbatch: CAMPAIGN '$CAMPAIGN' must match $campaign_re (date-first slug)" >&2
  exit 1
fi

# Closed list. kit_log_args below is the logging-flag half of the same
# contract and errors on an entry point it does not know; this case is the
# exec half. Native PPO delegates to its own argument and resume adapter;
# TruDi/action matching use the config/run-dir shape assembled below.
case "$ENTRY_POINT" in
  train.py|train_trudi_mjlab.py|train_trudi_action_matching.py) ;;
  *)
    echo "kit/train.sbatch: ENTRY_POINT '$ENTRY_POINT' is not supported here; supported: train.py, train_trudi_mjlab.py, train_trudi_action_matching.py" >&2
    exit 1
    ;;
esac

# The two entry points take the task differently. train_trudi_mjlab.py reads it
# as its one positional argument. train_trudi_action_matching.py has no
# positional at all and reads the task from the config's task_id, so passing
# TASK there exits with "unrecognized arguments" (S-T-KIT-AM-ENTRY).
REPO="${REPO:-$HOME/scaldp}"
case "$ENTRY_POINT" in
  train.py)
    source "$REPO/containers/managed-ppo.sh"
    scaldp_managed_ppo
    exit $?
    ;;
  train_trudi_mjlab.py)
    task_positional=("$TASK")
    ;;
  train_trudi_action_matching.py)
    task_positional=()
    # TASK still names the run directory and the display name, so it has to be
    # the task the trainer actually runs. The action-matching loader merges the
    # overlay over configs/trudi/shared.yaml, which carries no task_id, so the
    # overlay's top-level task_id is the trainer's task. Checked here, before
    # any site setup, from the host copy the container will bind.
    config_host="$REPO/$CONFIG"
    if [ ! -f "$config_host" ]; then
      echo "kit/train.sbatch: CONFIG '$CONFIG' not found at $config_host; cannot check its task_id against TASK '$TASK'" >&2
      exit 1
    fi
    config_task="$(sed -n 's/^task_id:[[:space:]]*//p' "$config_host" | tail -n 1 \
      | sed -e 's/[[:space:]]*#.*$//' -e 's/[[:space:]]*$//' -e "s/^[\"']//" -e "s/[\"']\$//")"
    if [ -z "$config_task" ]; then
      echo "kit/train.sbatch: CONFIG '$CONFIG' has no top-level task_id; train_trudi_action_matching.py reads its task from there" >&2
      exit 1
    fi
    if [ "$config_task" != "$TASK" ]; then
      echo "kit/train.sbatch: refusing to launch - TASK '$TASK' disagrees with task_id '$config_task' in CONFIG '$CONFIG'" >&2
      echo "train_trudi_action_matching.py runs the config's task_id; set TASK to match it or pick the matching config." >&2
      exit 1
    fi
    ;;
esac

# --- shared launch invariants (T25) -------------------------------------------
# Sources kit-env.sh, makes LOGS/CACHE, runs the in-image preflight, builds
# KIT_WANDB_ENV and KIT_TMP_BIND.
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry
kit_log_args "$ENTRY_POINT"

# AFTER kit_launch_init, not before: kit-env.sh reads $REPO/.scaldp-commit into
# SCALDP_COMMIT, and exporting SCALDP_WORKING_COMMIT first (as B1 did) pins the
# working commit to "unrecorded" every time.
export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"

# Every exported SCALDP_* variable rides into the container, so a campaign can
# add e.g. SCALDP_ACTION_TORQUE_FRACTION without this file knowing the name.
scaldp_env_args=()
while IFS= read -r line; do
  scaldp_env_args+=(--env "${line%%=*}=${line#*=}")
done < <(env | grep '^SCALDP_')

# --- run identity -------------------------------------------------------------
# <LOGS>/<CAMPAIGN>/ is the campaign's home. The tail carries the job id and
# the cell because two array tasks starting in the same second must never
# share a run directory: on 2026-08-13 two cells interleft checkpoints into
# one timestamped directory and silently overwrote each other (T3).
#
# Two spellings of one directory, the verify.sbatch convention: $LOGS/<rel> is
# the host side of the "$LOGS:/workspace/logs" bind below, and the trainer runs
# INSIDE the container, so --run-dir must be the container side
# (/workspace/logs/<rel>). The deleted campaign launchers passed the container
# path (plan 06-code Batch E review); a host-absolute --run-dir writes outside
# the bind mount.
array_job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
# The display name is the §4.1 run name (run-naming-convention §4.1), composed by
# the ONE identity function like every other producer (H-E31). The campaign slug
# and the cell are launch-batch facts, not name facts: they ride the campaign:
# tag, and the scheduler uid (job<id>-<cell> for an array) keeps names unique.
# Batch B's dialect RUN_ALGO-CAMPAIGN-TASK-cellN-sSEED carried no terrain, no
# noise and no robot prefix, and kit_run_name fails loudly rather than guess one.
# kit-naming.sh comes from kit-env.sh via kit_launch_init; the explicit source
# keeps the launcher readable when kit_launch_init is stubbed in the tests.
# shellcheck source=/dev/null
source "$REPO/containers/kit-naming.sh"
[ -n "$RUN_TERRAIN" ] && export RUN_TERRAIN
# RUN_PURPOSE=none is the declared "main run" (the §4.1 purpose slot is optional):
# validated as present above, emptied here so neither the name nor the tags carry it.
[ "$RUN_PURPOSE" = none ] && RUN_PURPOSE=""
export SEED
export RUN_SITE="${RUN_SITE:-kit}"
export RUN_CAMPAIGN="$CAMPAIGN"
[ -n "$PROFILE" ] && export RUN_PROFILE="${RUN_PROFILE:-$PROFILE}"
RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"
kit_export_wandb_fields "$TASK"
# Only the registry lookup below may allocate a cell. A fresh cell must pass
# the same static producer gate first; dry-run previews are not admission.
run_trainer() {
apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  "${KIT_WANDB_ENV[@]}" \
  --env SCALDP_COMMIT="${SCALDP_COMMIT:-}" \
  --env SCALDP_WORKING_COMMIT="$SCALDP_WORKING_COMMIT" \
  --env CAMPAIGN="$CAMPAIGN" \
  --env RUN_SITE="$RUN_SITE" \
  --env RUN_CAMPAIGN="$RUN_CAMPAIGN" \
  --env RUN_PURPOSE="$RUN_PURPOSE" \
  --env RUN_ALGO="$RUN_ALGO" \
  --env WANDB_RUN_GROUP="$WANDB_RUN_GROUP" \
  --env WANDB_JOB_TYPE="$WANDB_JOB_TYPE" \
  --env WANDB_TAGS="$WANDB_TAGS" \
  ${scaldp_env_args[@]+"${scaldp_env_args[@]}"} \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
  --pwd /workspace \
  "$SIF" \
  python -u "scripts/$ENTRY_POINT" ${task_positional[@]+"${task_positional[@]}"} \
    "${train_args[@]}" \
    --run-dir "$run_dir_container" \
    ${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"} \
    --run-name "$RUN_NAME" \
    $ARGS "$@"
}
train_args=(--config "$CONFIG" --device cuda:0 --seed "$SEED")
if [ -n "$PROFILE" ];     then train_args+=(--profile "$PROFILE"); fi
if [ -n "$NUM_ENVS" ];    then train_args+=(--num-envs "$NUM_ENVS"); fi
if [ -n "$VIDEO_EVERY" ]; then train_args+=(--video-every-n-evaluations "$VIDEO_EVERY"); fi

registry="$LOGS/$CAMPAIGN/runs.tsv"
run_dir_container="/workspace/logs/$CAMPAIGN/$RUN_NAME"
if [ ! -f "$registry" ] || ! awk -F '\t' -v cell="$cell_id" 'NR > 1 && $1 == cell { found=1 } END { exit !found }' "$registry"; then
  run_trainer --eval-preflight-only
fi
lookup="$(bash "$REPO/containers/kit/run-lookup.sh" "$LOGS" "$CAMPAIGN" "$cell_id" "$SEED" "$array_job" "$RUN_NAME")"
IFS=$'\t' read -r RUN_NAME run_dir run_state <<< "$lookup"
run_rel="${run_dir#"$LOGS"/}"
run_dir_container="/workspace/logs/$run_rel"

# Every later leg resumes this cell's latest numeric checkpoint. `--resume` is
# the current trainer interface; the integrator may remove that public flag.
resume_checkpoint=""
for checkpoint in "$run_dir"/model_*.pt; do
  [ -f "$checkpoint" ] || continue
  iteration="${checkpoint##*/model_}"
  iteration="${iteration%.pt}"
  [[ "$iteration" =~ ^[0-9]+$ ]] || continue
  if [ -z "$resume_checkpoint" ] || (( 10#$iteration > resume_iteration )); then
    resume_checkpoint="$checkpoint"
    resume_iteration=$(( 10#$iteration ))
  fi
done
if [ "$run_state" = existing ] && [ -z "$resume_checkpoint" ]; then
  echo "kit/train.sbatch: existing cell $cell_id has no numeric model_<T>.pt in $run_dir; refusing to start a fresh run" >&2
  exit 1
fi

transitions_per_iter=""
if [ -n "$NUM_ENVS" ] && [ -n "$ROLLOUT_STEPS" ]; then
  transitions_per_iter=$(( NUM_ENVS * ROLLOUT_STEPS ))
fi

echo "===== kit/train | campaign=$CAMPAIGN purpose=$RUN_PURPOSE task=$TASK entry=$ENTRY_POINT config=$CONFIG profile=${PROFILE:-unset} seed=$SEED num_envs=${NUM_ENVS:-config-default} rollout_steps=${ROLLOUT_STEPS:-config-default} transitions_per_iter=${transitions_per_iter:-unknown} run_name=$RUN_NAME run_dir=$run_dir run_dir_in_container=$run_dir_container cell=$cell_id job=$array_job partition=$PARTITION time=$TIME wandb=$WANDB_MODE parent_working=$SCALDP_WORKING_COMMIT ====="

if [ -n "$resume_checkpoint" ]; then
  # A declaration still selects managed checks inside the producer.
  train_args+=(--resume "$run_dir_container/${resume_checkpoint##*/}" --legacy-eval-resume)
  echo "===== kit/train | resuming checkpoint=$resume_checkpoint ====="
fi

forward_term() {
  if [ -n "${audit_pid:-}" ]; then
    kill -TERM "$audit_pid" 2>/dev/null || true
  else
    term_pending=1
  fi
}
term_pending=0
trap forward_term TERM

# run_watched CMD... runs CMD in the background so the batch shell can forward
# Slurm's TERM to it, and sets status to CMD's exit code.
run_watched() {
  audit_pid=""
  "$@" &
  audit_pid=$!
  if [ "$term_pending" -eq 1 ]; then
    kill -TERM "$audit_pid" 2>/dev/null || true
  fi
  set +e
  wait "$audit_pid"
  status=$?
  while kill -0 "$audit_pid" 2>/dev/null; do
    wait "$audit_pid"
    status=$?
  done
  set -e
  audit_pid=""
}

# training_complete DIR -> 0 when DIR/run_complete.json records its full target.
training_complete() {
  python3 - "$1/run_complete.json" <<'PY'
import json, sys
try:
    marker = json.load(open(sys.argv[1]))
    done = int(marker["actual_transitions"]) >= int(marker["target_transitions"]) > 0
except (OSError, ValueError, KeyError, TypeError):
    done = False
sys.exit(0 if done else 1)
PY
}

# seconds_left -> remaining wall time of this job, or a large number off-Slurm.
seconds_left() {
  local left
  left="$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null | head -n1)" || left=""
  python3 - "$left" <<'PY'
import re, sys
text = sys.argv[1].strip()
m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text)
if not m:
    print(10**9)
else:
    d, h, mi, s = (int(x or 0) for x in m.groups())
    print(((d * 24 + h) * 60 + mi) * 60 + s)
PY
}

run_grid() {
  local receipt_host receipt_container
  IFS=$'\t' read -r receipt_host receipt_container < <(scaldp_grid_receipt_paths)
  local evidence="${RUNTIME_EVIDENCE:-$receipt_container/runtime-evidence.json}"
  local digest="${IMAGE_DIGEST:-}"
  if [ -z "$digest" ] && [ -r "$receipt_host/image-digest" ]; then
    digest="$(tr -d '[:space:]' < "$receipt_host/image-digest")"
  fi
  [ -n "$digest" ] || { echo "kit/train.sbatch: GRID_AFTER_TRAINING=1 needs IMAGE_DIGEST or $receipt_host/image-digest" >&2; return 1; }
  local parent env_commit
  parent="$(tr -d '[:space:]' < "$REPO/.scaldp-commit")"
  env_commit="$(tr -d '[:space:]' < "$REPO/.scaldp-mjlab-commit")"
  apptainer exec --nv \
    --env MUJOCO_GL=egl \
    --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
    --bind "$REPO:/workspace" \
    --bind "$LOGS:/workspace/logs" \
    --bind "$CACHE:${HOME}/.cache" \
    ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
    --pwd /workspace \
    "$SIF" \
    python -u scripts/eval_checkpoint_grid.py \
      --run-dir "$run_dir_container" \
      --output "$run_dir_container/managed-grid" \
      --parent-commit "$parent" --env-commit "$env_commit" \
      --image-digest "$digest" --runtime-evidence "$evidence" \
      --device cuda:0 ${GRID_ARGS:-}
}

status=0
if training_complete "$run_dir"; then
  echo "===== kit/train | cell=$cell_id training already complete; skipping the trainer ====="
else
  run_watched run_trainer
fi
echo "===== kit/train | campaign=$CAMPAIGN task=$TASK cell=$cell_id exit=$status ====="

if [ "$status" -eq 0 ] && [ "${GRID_AFTER_TRAINING:-0}" = 1 ] && [ "$term_pending" -eq 0 ] && training_complete "$run_dir"; then
  grid_dir="$run_dir/managed-grid"
  if grep -q '"state": "complete"' "$grid_dir/grid.json" 2>/dev/null; then
    echo "===== kit/train | cell=$cell_id grid already complete ====="
  elif (( $(seconds_left) < ${GRID_MIN_SECONDS:-0} )); then
    echo "===== kit/train | cell=$cell_id grid deferred: $(seconds_left)s left < GRID_MIN_SECONDS=${GRID_MIN_SECONDS}; the next leg scores it ====="
  else
    if [ -e "$grid_dir" ]; then
      # The scorer refuses an existing grid point; keep the partial attempt for audit.
      mv "$grid_dir" "$grid_dir.partial-$array_job-$(date +%s)"
    fi
    echo "===== kit/train | cell=$cell_id scoring checkpoint grid -> $grid_dir ====="
    run_watched run_grid
    echo "===== kit/train | campaign=$CAMPAIGN task=$TASK cell=$cell_id grid exit=$status ====="
  fi
fi
trap - TERM
exit "$status"
