#!/bin/bash
# PPO teacher for the single task Ant-Flat on bwUniCluster 3.0, via Apptainer.
# One flat-corridor specialist job, not an array: reduced from
# containers/kit-train.sbatch, whose four-terrain x three-seed campaign text and
# same-second collision record live there. See .agent/plans/ant/ant-flat-bring-up.md.
#
# `make` targets do NOT work here (they call podman); this is the cluster
# equivalent of `make train-seq`. See docs/current/deploy.md for setup.
#
# Submit:
#   mkdir -p slurm-logs && sbatch containers/kit-train-ant-flat.sbatch
# Override the seed:
#   SEED=1 sbatch containers/kit-train-ant-flat.sbatch
#
# Re-probe the queue before submitting — wait times moved ~50% inside an hour
# during site measurement:
#   containers/kit-probe.sh wait

#SBATCH --partition=gpu_h100          # H100 94 GB, 72 h max wall. See kit-env.sh.
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                  # the repo has no multi-GPU path -> 1 GPU/job
#SBATCH --cpus-per-task=24            # matches DefCpuPerGPU on the H100 nodes
#SBATCH --time=01:00:00               # MUST be explicit (site default is 10 MINUTES). Measured
                                      # 2026-09-18 on H100 (job 7036059): 0.76-0.77 s/iteration at
                                      # 4096 envs (131,072 transitions/iter), so the default 1000
                                      # iterations ~= 13 min; 1 h keeps a >4x margin over JIT and
                                      # startup. (Desktop 4070, 2026-09-17: 1.49 s/iter.)
#SBATCH --job-name=ant-ppo-flat
#SBATCH --signal=B:TERM@60            # warn the batch shell, which forwards TERM to Python
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out
# NOTE: --output is relative to the SUBMIT directory and Slurm opens it before
# this body runs, so `mkdir -p slurm-logs` must happen before the first submit.
# It is deliberately not an absolute path: the workspace moves when it expires
# and is re-allocated, and an #SBATCH header cannot read kit-env.sh.
# NOTE: no --account line. The site derives it from the association; add
# `--account=ka` on the sbatch CLI if submission is rejected.

set -euo pipefail

# --- what to run (overridable via env) ---------------------------------------
TASK="Ant-Flat"
export SEED="${SEED:-0}"
export NUM_ENVS="${NUM_ENVS:-4096}"
ARGS="${ARGS:-}"                      # extra train.py flags (num-envs added by kit-run.sh)

# The Ant tree is fixed at $HOME/scaldp-ant and its submit values live in the
# branch-controlled file below, never on the sbatch CLI: the site's user-env
# retrieval requeue-holds any job submitted with an --export list — any form,
# path value or scalar (2026-09-17/18). SLURM_SUBMIT_DIR cannot discover the
# tree — Slurm records the submit shell's cwd ($HOME) even under sbatch -D.
. "$HOME/scaldp-ant/containers/ant-flat-submit.env"
REPO_FOR_NAMING="$REPO"

# Name the run after what it IS, not when it started, and derive the uid from
# Slurm rather than from the clock: mjlab builds the run dir as
# `<timestamp>[_<run_name>]` timestamped to the SECOND, so a clock-derived name
# can interleave checkpoints of two runs into one directory. The full rationale
# and the name grammar live in containers/kit-train.sbatch and
# docs/current/run-naming-convention.md; kit-naming.sh keeps it in force here.
# Continue a leg with RUN_NAME set to the exact name printed by its first submit.
export RUN_ALGO="${RUN_ALGO:-ppo}"
# Ant-Flat has no scan-noise axis: kit_mode_slug falls through to the G1 bare-id
# token `uniformnoise`, which would name a condition this task does not have.
export RUN_MODE="${RUN_MODE:-nonoise}"
. "$REPO_FOR_NAMING/containers/kit-naming.sh"
RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"
export RUN_NAME
export RUN_SITE="${RUN_SITE:-kit}"
export SLURM_JOB_OUTPUT="${SLURM_JOB_OUTPUT:-${SLURM_SUBMIT_DIR:-$PWD}/slurm-logs/${SLURM_JOB_NAME:-ant-ppo-flat}-${SLURM_JOB_ID:-unknown}.out}"

echo "===== task=$TASK seed=$SEED run_name=$RUN_NAME ====="

exec "$REPO/containers/kit-run.sh" "$TASK" $ARGS
