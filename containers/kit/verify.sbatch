#!/bin/bash
# Verify-only completion check -- ONE file for every campaign. It writes
# nothing inside the run dirs.
#
# This replaces the two T25 violators, the only launchers that open-coded
# their own `apptainer exec` block. They are named in plan 06-code Batch B,
# not here, so this file stays free of campaign tokens. They retire once
# their campaigns' .env files exist; this batch defers that to the campaign
# migration batches.
#
# SUBMIT ONLY THROUGH SUBMIT.SH, and never with an sbatch export list:
#
#   containers/kit/submit.sh <slug> verify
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
#   CAMPAIGN                  date-first slug, ^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$
#   RUN_DIR                   run directory, RELATIVE TO THE LOGS ROOT:
#                             "<slug>/<task>-<arrayjob>_<cell>_s<seed>".
#                             $LOGS does not resolve in the submitting shell,
#                             so the .env carries the relative form and this
#                             launcher builds both the host and the
#                             /workspace/logs path from it.
#   VERIFY_ITERATIONS         expected iteration count. The verifier's built-in
#                             defaults describe one specific campaign; this
#                             launcher refuses to guess.
#   VERIFY_COMPLETION_SOURCE  marker | slurm-out (the verifier validates this too;
#                             catching it here costs seconds, not an allocation)
#   VERIFY_SLURM_OUT          with slurm-out only: the cell's .out file,
#                             RELATIVE TO THE REPO ROOT (slurm-logs/...); it is
#                             handed to the verifier as /workspace/<path>
# Optional, forwarded verbatim: VERIFY_TARGET, VERIFY_EVAL_COUNT,
# VERIFY_MONITOR_COUNT, VERIFY_CLIP_COUNT, VERIFY_*_MAX_GAP,
# VERIFY_LEG_END_TRANSITIONS, VERIFY_EVAL_SECTIONS, VERIFY_START_TRANSITIONS,
# VERIFY_EVAL_INTERVAL, VERIFY_MONITOR_INTERVAL, and every SCALDP_* variable.
#
# ARRAY CELLS. One .env drives the whole array. Cell-specific values ride
# prefixed variables: CELL_<n>_<NAME> overrides <NAME> for array cell <n>
# (RUN_DIR and VERIFY_SLURM_OUT are the usual per-cell values). Without a
# cell id every lookup lands on cell 0. See campaigns/README.md.

#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out
# NOTE: no --gres line: this job is CPU-only and runs on dev_cpu via the .env.
# NOTE: --output is relative to the SUBMIT directory; slurm-logs/ must exist
# before the first submit. No --partition or --time line: campaign values,
# passed by submit.sh as plain CLI options.

set -euo pipefail
if (( $# )); then
  [[ $# -ge 3 && "$3" == /* ]] || { echo 'managed job requires SITE SLUG absolute-REPO' >&2; exit 2; }
  source "$3/containers/site-profile.sh"
  scaldp_job_load "$@"
fi

REPO="${REPO:-$HOME/scaldp}"

# --- array cell resolution ----------------------------------------------------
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

RUN_DIR="$(cell_val RUN_DIR)"
VERIFY_ITERATIONS="$(cell_val VERIFY_ITERATIONS)"
VERIFY_COMPLETION_SOURCE="$(cell_val VERIFY_COMPLETION_SOURCE)"
VERIFY_SLURM_OUT="$(cell_val VERIFY_SLURM_OUT)"

# --- fail-closed campaign validation, BEFORE any site setup -------------------
missing=()
for var in CAMPAIGN RUN_DIR VERIFY_ITERATIONS VERIFY_COMPLETION_SOURCE; do
  [ -n "${!var:-}" ] || missing+=("$var")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "kit/verify.sbatch: refusing to launch - missing required campaign variables:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  echo "Set them in containers/kit/campaigns/<slug>.env and submit with:" >&2
  echo "  containers/kit/submit.sh <slug> verify" >&2
  exit 1
fi

campaign_re='^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$'
if ! [[ "$CAMPAIGN" =~ $campaign_re ]]; then
  echo "kit/verify.sbatch: CAMPAIGN '$CAMPAIGN' must match $campaign_re (date-first slug)" >&2
  exit 1
fi

case "$VERIFY_COMPLETION_SOURCE" in
  marker) host_slurm_out="" ;;
  slurm-out)
    if [ -z "$VERIFY_SLURM_OUT" ]; then
      echo "kit/verify.sbatch: VERIFY_COMPLETION_SOURCE=slurm-out needs VERIFY_SLURM_OUT (repo-relative, e.g. slurm-logs/<job-name>-<array>_<cell>.out)" >&2
      exit 1
    fi
    host_slurm_out="$REPO/$VERIFY_SLURM_OUT"
    # The verifier reads the .out inside the container.
    VERIFY_SLURM_OUT="/workspace/$VERIFY_SLURM_OUT"
    ;;
  *)
    echo "kit/verify.sbatch: VERIFY_COMPLETION_SOURCE must be 'marker' or 'slurm-out', got '$VERIFY_COMPLETION_SOURCE'" >&2
    exit 1
    ;;
esac

# --- shared launch invariants (T25) -------------------------------------------
# Sources kit-env.sh, makes LOGS/CACHE, runs the in-image preflight, builds
# KIT_WANDB_ENV and KIT_TMP_BIND. No module list: the verifier imports no repo
# package, so the preflight runs on its default two modules.
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init

# Every exported VERIFY_* and SCALDP_* variable rides into the container, so
# the .env owns the whole verifier contract (counts, gaps, leg ends) without
# this file knowing the names. VERIFY_SLURM_OUT was rewritten to its
# /workspace form above.
verify_env_args=()
while IFS= read -r line; do
  verify_env_args+=(--env "${line%%=*}=${line#*=}")
done < <(env | grep -E '^(VERIFY|SCALDP)_')

# --- paths and banner ----------------------------------------------------------
host_run_dir="$LOGS/$RUN_DIR"
container_run_dir="/workspace/logs/$RUN_DIR"
array_job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}"

echo "===== kit/verify | campaign=$CAMPAIGN run_dir=$host_run_dir source=$VERIFY_COMPLETION_SOURCE iterations=$VERIFY_ITERATIONS cell=$cell_id job=$array_job partition=${PARTITION:-unset} time=${TIME:-unset} ====="
if [ -n "$host_slurm_out" ]; then
  echo "===== kit/verify | slurm evidence: $host_slurm_out ====="
fi

overall=0
if apptainer exec \
    --bind "$REPO:/workspace" \
    --bind "$LOGS:/workspace/logs" \
    --pwd /workspace \
    ${verify_env_args[@]+"${verify_env_args[@]}"} \
    "$SIF" \
    python /workspace/containers/kit-trudi-verify-100m.py "$container_run_dir"; then
  echo "===== kit/verify | campaign=$CAMPAIGN cell=$cell_id PASS ====="
else
  echo "===== kit/verify | campaign=$CAMPAIGN cell=$cell_id FAIL =====" >&2
  overall=1
fi

if [ "$overall" -eq 0 ]; then
  echo "===== kit/verify | campaign=$CAMPAIGN: all checks PASS ====="
else
  echo "===== kit/verify | campaign=$CAMPAIGN: verification FAILED =====" >&2
fi
exit "$overall"
