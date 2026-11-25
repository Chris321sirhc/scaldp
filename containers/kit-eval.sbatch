#!/bin/bash
# Slurm JOB ARRAY: the matched three-way benchmark sweep on bwUniCluster 3.0.
#
# One array index per evaluation cell -- (policy, terrain, training seed) -- so the
# whole sweep pays the queue wait once. A cell is ~100 episodes plus a rollout clip,
# minutes rather than hours, which is why this asks for a short wall clock.
#
# Submit. ALWAYS check the cell count first: it changes as runs land, and an array
# larger than the cell count produces tasks that exit 1 on an out-of-range index.
#
#   python scripts/benchmark_cells.py --list          # what will run, and what is pending
#   n=$(python scripts/benchmark_cells.py --count)
#   mkdir -p slurm-logs && sbatch --array=0-$((n-1)) containers/kit-eval.sbatch
#
# Smoke ONE cell before sweeping. The --wandb path (RunLogger -> record_deployment_clip
# -> video upload) had never executed on the PPO half before 2026-08-14:
#
#   sbatch --array=0-0 containers/kit-eval.sbatch
#
# Then summarize (needs `ratified: true` in the contract):
#   python scripts/summarize_trudi_benchmark.py --eval-root logs/trudi/benchmark

#SBATCH --partition=gpu_h100          # H100 94 GB. See kit-env.sh.
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24            # matches DefCpuPerGPU on the H100 nodes
#SBATCH --exclude=uc3n082,uc3n088     # EGL clips fail there (H-E44; hub .agent/references/kit-cluster.md)
#SBATCH --time=02:00:00               # MUST be explicit: the site default is 10 MINUTES.
                                      # A cell is minutes; 2 h is slack for a slow
                                      # terrain plus the video encode.
#SBATCH --job-name=g1-benchmark-eval
#SBATCH --array=0-17                  # override on the CLI from --count
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out
# --output is relative to the SUBMIT directory and Slurm opens it before this body
# runs, so `mkdir -p slurm-logs` must happen before the first submit. Deliberately
# not absolute: the workspace moves when it expires and is re-allocated, and an
# #SBATCH header cannot read kit-env.sh.

set -euo pipefail

REPO="${REPO:-$HOME/scaldp}"
"$REPO/containers/kit-eval-run.sh" "${SLURM_ARRAY_TASK_ID:-0}"
