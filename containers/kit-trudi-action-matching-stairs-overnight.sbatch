#!/bin/bash
# Conditional 8-hour KIT run for the 250M stairs-only action-matching TruDi student.
#
# This run is strictly exploratory projected-PPO reward shaping, not faithful teacher
# imitation. It is not eligible for submission until the dedicated smoke passes. The
# stairs-overnight launcher fixes seed 0, 4096 environments, 250M transitions, 5M
# checkpoint/evaluation cadence, monitor cadence from the canonical config, and W&B/video
# capture.
#
# Submit only after the smoke gate and the parent's no-pending-job/source-sync checks:
#   mkdir -p slurm-logs && sbatch containers/kit-trudi-action-matching-stairs-overnight.sbatch
# A bounded dev-GPU override is for syntax/capacity work only:
#   sbatch --partition=dev_gpu_h100 --time=00:30:00 containers/kit-trudi-action-matching-stairs-overnight.sbatch

#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-action-match-stairs-overnight
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail
REPO="${REPO:-$HOME/scaldp}"
exec bash "$REPO/containers/kit-trudi-action-matching-run.sh" stairs-overnight
