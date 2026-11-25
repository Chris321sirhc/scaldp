#!/bin/bash
# Matching-weight ablation, 250M stairs-only action-matching runs.
#
# Cell 0 is A0 (lambda 0), and cell 1 is A10 (lambda 10). Both use seed 0, the
# unit action box, and the shared action-matching runner's 250M stairs-overnight mode.
# The unit-box log determinant is pinned at 0.0 as a loader assertion, not a training knob.
#
# Submit only after the prerequisites in docs/plans/match-weight-ablation.md are cleared:
#   sbatch containers/kit-trudi-action-matching-stairs-lambda-ablation.sbatch

#SBATCH --array=0-1
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-action-match-lambda-ablation
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out

set -euo pipefail

case "${SLURM_ARRAY_TASK_ID:-}" in
  0)
    ARM="lambda0"
    CONFIG="configs/trudi/action_matching_stairs_lambda0.yaml"
    ;;
  1)
    ARM="lambda10"
    CONFIG="configs/trudi/action_matching_stairs_lambda10.yaml"
    ;;
  *)
    echo "kit-trudi-action-matching-stairs-lambda-ablation: array index must be 0 (lambda0) or 1 (lambda10), got '${SLURM_ARRAY_TASK_ID:-}'" >&2
    exit 1
    ;;
esac

REPO="${REPO:-$HOME/scaldp}"
export SEED=0
export BOX_CONFIG="$CONFIG"
export EXPECT_LOG_DET="0.0"
export RUN_NAME="action-matching-stairs-${ARM}-250m"

exec bash "$REPO/containers/kit-trudi-action-matching-run.sh" stairs-overnight
