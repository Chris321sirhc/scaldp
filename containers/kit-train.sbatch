#!/bin/bash
# Slurm JOB ARRAY: the PPO expert baseline on bwUniCluster 3.0, via Apptainer.
# One array index per (terrain, seed) pair, each an independent single-GPU job,
# so the whole campaign pays the queue wait once instead of twelve times.
#
# `make` targets do NOT work here (they call podman); this is the cluster
# equivalent of `make train-seq`. See docs/current/deploy.md for setup.
#
# Submit (default 4 terrains x 3 seeds = indices 0-11):
#   mkdir -p slurm-logs && sbatch containers/kit-train.sbatch
# Subset / overrides (array size must match TERRAINS x SEEDS):
#   TERRAINS="Unitree-G1-Stairs-Noisy" SEEDS="0 1 2" sbatch --array=0-2 containers/kit-train.sbatch
# Continue one cell only: RUN_NAME='<first-leg-name>' sbatch --array=<original-index>-<original-index> containers/kit-train.sbatch
# Reuse the original TERRAINS and SEEDS overrides when the first leg used them.
#
# Re-probe the queue before submitting — wait times moved ~50% inside an hour
# during site measurement:
#   containers/kit-probe.sh wait

#SBATCH --nodes=1
#SBATCH --gres=gpu:1                  # the repo has no multi-GPU path -> 1 GPU/job
#SBATCH --cpus-per-task=24            # matches DefCpuPerGPU on the H100 nodes
#SBATCH --time=24:00:00               # MUST be explicit: the site default is 10 MINUTES
#SBATCH --signal=B:TERM@60            # warn the batch shell, which forwards TERM to Python
#SBATCH --job-name=g1-ppo-baseline
#SBATCH --array=0-11                  # 4 terrains x 3 seeds; override on the CLI
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out
# NOTE: --output is relative to the SUBMIT directory and Slurm opens it before
# this body runs, so `mkdir -p slurm-logs` must happen before the first submit.
# It is deliberately not an absolute path: the workspace moves when it expires
# and is re-allocated, and an #SBATCH header cannot read kit-env.sh.
# NOTE: no --account line. The site derives it from the association; add
# `--account=ka` on the sbatch CLI if submission is rejected.

set -euo pipefail
if (( $# )); then
  [[ $# -ge 3 && "$3" == /* ]] || { echo 'managed job requires SITE SLUG absolute-REPO' >&2; exit 2; }
  source "$3/containers/site-profile.sh"
  scaldp_job_load "$@"
  [[ -n "${TERRAINS:-}" && -n "${SEEDS:-}" ]] || {
    echo 'managed PPO campaign must declare TERRAINS and SEEDS; refusing G1 defaults' >&2; exit 2;
  }
fi

reject_array_run_name_collision() {
  [ -n "${RUN_NAME:-}" ] || return 0
  local task_count="${SLURM_ARRAY_TASK_COUNT:-}"
  if [[ -z "$task_count" && -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
    if [[ "${SLURM_ARRAY_TASK_MIN:-}" =~ ^[0-9]+$ && "${SLURM_ARRAY_TASK_MAX:-}" =~ ^[0-9]+$ ]]; then
      if (( SLURM_ARRAY_TASK_MIN == SLURM_ARRAY_TASK_MAX )); then
        task_count=1
      else
        task_count=2 # Cannot prove an array with distinct bounds is a single cell.
      fi
    else
      task_count=2 # Fail closed if this Slurm version omits usable array metadata.
    fi
  fi
  if [[ -n "$task_count" ]]; then
    if ! [[ "$task_count" =~ ^[0-9]+$ ]]; then
      printf '%s\n' 'Cannot determine Slurm array size; omit RUN_NAME or resubmit one array cell.' >&2
      return 2
    fi
    if (( task_count > 1 )); then
      printf '%s\n' 'RUN_NAME cannot name a multi-cell PPO array. Continue with RUN_NAME=<first-leg-name> and --array=<original-index>-<original-index>; keep the original TERRAINS/SEEDS overrides.' >&2
      return 2
    fi
  fi
}
reject_array_run_name_collision

# --- what to run (overridable via env) ---------------------------------------
# Both PPO and C-TruDi train on the v1-noisy variants so the wandb curves are
# directly comparable. The clean tasks are the generic-Unoise condition.
TERRAINS="${TERRAINS:-Unitree-G1-Stairs-Noisy Unitree-G1-Slopes-Noisy Unitree-G1-RandomRough-Noisy Unitree-G1-Waves-Noisy}"
SEEDS="${SEEDS:-0 1 2}"
export NUM_ENVS="${NUM_ENVS:-4096}"
# kit-run.sh inspects the exact cell's numeric checkpoints and supplies the
# legacy fallback automatically; fresh cells still require an eval declaration.
export LEGACY_EVAL_RESUME=auto
ARGS="${ARGS:-}"                      # extra train.py flags (num-envs added by kit-run.sh)

read -r -a terrain_arr <<< "$TERRAINS"
read -r -a seed_arr <<< "$SEEDS"

idx="${SLURM_ARRAY_TASK_ID:-0}"
n_seeds="${#seed_arr[@]}"
TASK="${terrain_arr[$(( idx / n_seeds ))]}"
export SEED="${seed_arr[$(( idx % n_seeds ))]}"

REPO_FOR_NAMING="${REPO:-$HOME/scaldp}"

# Three seeds per terrain because the first campaign was rejected on a point
# estimate whose interval straddled zero. A baseline without spread repeats that.
# Name the run after what it IS, not when it started. mjlab builds the run dir as
# `<timestamp>[_<run_name>]` and rsl_rl hands that same string to wandb as the run
# name, so without this every run in the project is an anonymous timestamp and the
# comparison supervisor item 1 asks for has to be reconstructed by opening each one.
# Continue a leg by submitting RUN_NAME=<exact name printed by the first leg>;
# without that override the fresh-run naming expression below is unchanged.
#
# This is NOT cosmetic, and must not be removed. mjlab's run dir is timestamped to
# the SECOND, so two array tasks that start in the same second get the SAME
# directory and then interleave checkpoints into it for hours. That happened on
# 2026-08-13: arrays 5 (slopes-noisy-s2) and 6 (roughonly-noisy-s0) both logged to
# 2026-08-13_19-03-40, Slurm reported both COMPLETED 0:0, and roughonly-s0's
# model_10000.pt was silently overwritten by slopes-s2's. Appending the run name
# makes the path a function of (task, seed) rather than of start time, so the
# collision cannot recur. See docs/continuous/run-details.md#T3.
# As of docs/current/run-naming-convention.md the name also carries the ALGORITHM,
# the OBSERVATION MODE and the CONTRACT version, and its uid comes from Slurm rather
# than from the clock. The mode matters here specifically: this launcher's default
# TERRAINS are the `-Noisy` ids while the C-TruDi half of the same wandb project
# trains on the bare `Unoise` ids, and the old name spelled that difference only in
# a slug nobody parsed.
#
# RUN_TAG still works and now lands in the purpose slot, so an old submission line
# reproduces a distinguishable name. It is redundant for the corrected campaign:
# RUN_CONTRACT=c1 already says what `corrected-v1` said, and dropping the tag gives
# the shorter canonical name.
RUN_TAG="${RUN_TAG:-}"
export RUN_ALGO="${RUN_ALGO:-ppo}"
. "$REPO_FOR_NAMING/containers/kit-naming.sh"
# Stable per-cell identities let a whole array continue across scheduler jobs.
cell_run_name_var="CELL_${idx}_RUN_NAME"
RUN_NAME="${!cell_run_name_var:-${RUN_NAME:-}}"
RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"
export RUN_NAME
export RUN_SITE="${RUN_SITE:-kit}"
export SLURM_JOB_OUTPUT="${SLURM_JOB_OUTPUT:-${SLURM_SUBMIT_DIR:-$PWD}/slurm-logs/${SLURM_JOB_NAME:-g1-ppo-baseline}-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-unknown}}_${SLURM_ARRAY_TASK_ID:-0}.out}"

echo "===== array=$idx task=$TASK seed=$SEED run_name=$RUN_NAME ====="

REPO="${REPO:-$HOME/scaldp}"
exec "$REPO/containers/kit-run.sh" "$TASK" $ARGS
