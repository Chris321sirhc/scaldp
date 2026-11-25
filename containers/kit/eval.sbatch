#!/bin/bash
# Parameterised evaluator -- ONE file for every eval-shaped campaign.
#
# The campaign values live in containers/kit/campaigns/<slug>.env. This file
# carries zero campaign values: no task, no checkpoint, no entry point,
# no terrain name. tests/test_kit_campaign_launchers.py fails if one leaks in.
#
# SUBMIT ONLY THROUGH SUBMIT.SH, and never with an sbatch export list:
#
#   containers/kit/submit.sh <slug> eval
#
# The site's user-env retrieval requeue-holds ANY job submitted with an
# `sbatch export` list, in every form (four held jobs plus four probes,
# 2026-09-17/18; containers/ant-flat-submit.env header). submit.sh sources the
# campaign .env into the submitting shell and calls sbatch plain, so the job
# body inherits every value through the plain submission environment -- the
# sanctioned channel (probe 7036809).
#
# Required in the .env (fail-closed below; the launcher prints every name it
# is missing and exits before touching the site setup):
#   CAMPAIGN      date-first slug, ^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$
#   TASK          task id, passed positionally
#   ENTRY_POINT   a scripts/eval_*.py basename, or a repo-side trainer
#                 basename when the campaign re-runs a training entry point
#   PARTITION     becomes --partition at submit time
#   TIME          becomes --time at submit time
#   RUN_PURPOSE   smoke | probe | cap | repair | resume | warm | abl-<slug>
# No CONFIG or SEED requirement on purpose: the evaluators take no --config,
# and a cell pins its checkpoint through ARGS (eval_trudi_mjlab.py needs
# --checkpoint there).
# Optional:
#   ARGS          the evaluator's flags, word-split (house convention):
#                 --checkpoint, --episodes, --output, whatever the campaign
#                 needs; passed last, so a campaign flag can override a
#                 launcher default
#   ARRAY         becomes --array at submit time; submit.sh defaults 0-0
#   PROFILE       --profile, when the entry point accepts one
#   SCALDP_*      forwarded into the container verbatim
#
# LOGGER FLAGS. Evaluators carry no logger flags, so kit_log_args runs only
# when ENTRY_POINT is a known trainer. kit_log_args errors on an unknown
# entry point by design; that guard stays.
#
# ARRAY CELLS. One .env drives the whole array. Cell-specific values ride
# prefixed variables: CELL_<n>_<NAME> overrides <NAME> for array cell <n>,
# including ARGS. Unprefixed values are the defaults every cell inherits.
# See campaigns/README.md for the full convention.

#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24            # matches DefCpuPerGPU on the H100 nodes
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out
# NOTE: --output is relative to the SUBMIT directory and Slurm opens it before
# this body runs, so slurm-logs/ must exist before the first submit. It is
# deliberately not absolute: the workspace moves when it expires and is
# re-allocated, and an #SBATCH header cannot read kit-env.sh.
# NOTE: no --partition, --time or --array line. They are campaign values and
# live in the .env; submit.sh passes them as plain CLI options.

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
TASK="$(cell_val TASK)"
PROFILE="$(cell_val PROFILE)"
ARGS="$(cell_val ARGS)"
RUN_PURPOSE="$(cell_val RUN_PURPOSE)"

# --- fail-closed campaign validation, BEFORE any site setup -------------------
missing=()
for var in CAMPAIGN TASK ENTRY_POINT PARTITION TIME RUN_PURPOSE; do
  [ -n "${!var:-}" ] || missing+=("$var")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "kit/eval.sbatch: refusing to launch - missing required campaign variables:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  echo "Set them in containers/kit/campaigns/<slug>.env and submit with:" >&2
  echo "  containers/kit/submit.sh <slug> eval" >&2
  exit 1
fi

# RUN_PURPOSE=none is the declared main run (the §4.1 purpose slot is optional).
# Validate it was supplied above, then clear the sentinel before naming.
[ "$RUN_PURPOSE" = none ] && RUN_PURPOSE=""

campaign_re='^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$'
if ! [[ "$CAMPAIGN" =~ $campaign_re ]]; then
  echo "kit/eval.sbatch: CAMPAIGN '$CAMPAIGN' must match $campaign_re (date-first slug)" >&2
  exit 1
fi

# Evaluators, plus the repo-side trainers (the image-internal entry points
# run under their own launchers: their binds and pwd differ).
KIT_LOG_ARGS=()
case "$ENTRY_POINT" in
  train_trudi_mjlab.py|train_trudi_action_matching.py|train_ppo_safe_rl_mjlab.py)
    kit_log_args "$ENTRY_POINT"
    ;;
  eval_*.py) ;;
  *)
    echo "kit/eval.sbatch: ENTRY_POINT '$ENTRY_POINT' is not supported here; name a scripts/eval_*.py entry point or a repo-side trainer basename" >&2
    exit 1
    ;;
esac

# --- shared launch invariants (T25) -------------------------------------------
# Sources kit-env.sh, makes LOGS/CACHE, runs the in-image preflight, builds
# KIT_WANDB_ENV and KIT_TMP_BIND.
REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry

# AFTER kit_launch_init, not before: kit-env.sh reads $REPO/.scaldp-commit into
# SCALDP_COMMIT, and exporting SCALDP_WORKING_COMMIT first (as B1 did) pins the
# working commit to "unrecorded" every time.
export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"

# Every exported SCALDP_* variable rides into the container.
scaldp_env_args=()
while IFS= read -r line; do
  scaldp_env_args+=(--env "${line%%=*}=${line#*=}")
done < <(env | grep '^SCALDP_')

# --- run identity -------------------------------------------------------------
# <LOGS>/<CAMPAIGN>/ is the campaign's home; the tail carries the job id and
# the cell so concurrent cells never share a directory. An evaluator writes
# where its ARGS send it; this path is the campaign's provenance slot.
array_job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"
run_dir="$LOGS/$CAMPAIGN/${TASK}-${array_job}_${cell_id}"

echo "===== kit/eval | campaign=$CAMPAIGN purpose=$RUN_PURPOSE task=$TASK entry=$ENTRY_POINT profile=${PROFILE:-unset} run_dir=$run_dir cell=$cell_id job=$array_job partition=$PARTITION time=$TIME wandb=$WANDB_MODE parent_working=$SCALDP_WORKING_COMMIT ====="

eval_args=()
if [ -n "$PROFILE" ]; then eval_args+=(--profile "$PROFILE"); fi

apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONFAULTHANDLER=1 \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  "${KIT_WANDB_ENV[@]}" \
  --env SCALDP_COMMIT="${SCALDP_COMMIT:-}" \
  --env SCALDP_WORKING_COMMIT="$SCALDP_WORKING_COMMIT" \
  --env CAMPAIGN="$CAMPAIGN" \
  --env RUN_SITE="${RUN_SITE:-kit}" \
  --env RUN_CAMPAIGN="$CAMPAIGN" \
  --env RUN_PURPOSE="$RUN_PURPOSE" \
  ${scaldp_env_args[@]+"${scaldp_env_args[@]}"} \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
  --pwd /workspace \
  "$SIF" \
  python -u "scripts/$ENTRY_POINT" "$TASK" \
    ${eval_args[@]+"${eval_args[@]}"} \
    ${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"} \
    $ARGS
