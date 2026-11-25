#!/usr/bin/env bash
# Submit from the archived tree root; the target travels as a script argument.
# KISSKI drops submission-shell exports, so the body owns all site settings.
#SBATCH --job-name=go2-depth-ppo
#SBATCH --partition=kisski-h100
#SBATCH --account=kisski-agxcave
#SBATCH --nodes=1
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out
set -euo pipefail
[[ $# == 1 && $1 =~ ^[1-9][0-9]{0,3}$ ]] && (( $1 <= 5087 )) || {
  echo 'usage: go2-depth-ppo.sbatch <target-updates: 1..5087>' >&2; exit 2;
}
export REPO="$(pwd -P)" SITE=kisski WANDB_MODE=offline
export LOGS="$REPO/logs/kisski-depth"
export RUN_PURPOSE=none
if [[ "$1" == 2 ]]; then RUN_PURPOSE=smoke; fi
exec bash "$REPO/containers/kit/train.sbatch" kisski \
  2026-10-16-go2-depth-stairs-smoke "$REPO" "$1"
