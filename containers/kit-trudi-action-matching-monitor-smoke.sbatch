#!/bin/bash
# Dedicated 30-minute dev-H100 smoke for the action-matching monitor lifecycle.
#
# Its purpose is to cross the first fixed 10M monitor boundary with the production-shaped
# contract: 4096 environments, exactly 20 standard 128-step iterations (10,485,760
# transitions), 5M checkpoint/evaluation cadence, and the second deployment clip before
# monitor_current runs. The canonical monitor remains enabled at its default 100 episodes.
#
# Submit only after the parent has reconciled and synced the tree:
#   mkdir -p slurm-logs && sbatch containers/kit-trudi-action-matching-monitor-smoke.sbatch

#SBATCH --partition=dev_gpu_h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-action-match-monitor
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail
REPO="${REPO:-$HOME/scaldp}"
exec bash "$REPO/containers/kit-trudi-action-matching-run.sh" monitor-smoke
