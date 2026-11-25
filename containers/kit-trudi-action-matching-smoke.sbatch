#!/bin/bash
# Dedicated KIT smoke for the single-policy action-matching TruDi student.
#
# This is exploratory projected-PPO reward shaping, not faithful teacher imitation. It
# uses the canonical action-matching config, 4096 environments, two production-shaped
# Base iterations, 100-episode seeded-ODE task-only evaluation, and one deployment clip.
# The smoke cadence is supplied as explicit CLI overrides so the source config remains the
# current canonical config rather than a second drifting YAML file.
#
# Submit only after the parent has reconciled and synced the tree:
#   mkdir -p slurm-logs && sbatch containers/kit-trudi-action-matching-smoke.sbatch
# Short dev-GPU override:
#   sbatch --partition=dev_gpu_h100 --time=00:30:00 containers/kit-trudi-action-matching-smoke.sbatch
# Boxed stairs smoke (W3d): BOX_CONFIG selects the boxed stairs overlay and takes this
# sbatch to the stairs-box-smoke path. EXPECT_LOG_DET is that arm's pre-registered
# log-det pin; the run script refuses to start a boxed run without it, e.g.
#   BOX_CONFIG=configs/trudi/action_matching_stairs_kneeankle_box250m.yaml EXPECT_LOG_DET=4.507085541303505 sbatch --partition=dev_gpu_h100 --time=01:00:00 containers/kit-trudi-action-matching-smoke.sbatch

#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-action-match-smoke
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail
REPO="${REPO:-$HOME/scaldp}"
# W3d: the boxed knobs pass through the submit environment unchanged; BOX_CONFIG set is
# what selects the boxed stairs path. Every other submit is the plain smoke, unchanged.
mode=smoke
if [ -n "${BOX_CONFIG:-}" ]; then
  mode=stairs-box-smoke
fi
exec bash "$REPO/containers/kit-trudi-action-matching-run.sh" "$mode"
