#!/bin/bash
# W3d stairs action-matching students, resume leg 250M -> 500M (spine S-T-AM-RESUME-PORT).
#
# Resumes both W-0j box students: array cell 0 is knee-and-ankle (job 6948951, log-det
# 4.507085541303505), cell 1 is hip roll (job 6948952, log-det 6.0590307564472035).
# kit-trudi-action-matching-run.sh stairs-extend-500m owns the contract; this wrapper only
# maps the array cell to ARM. Per cell:
# - resume <run dir>/model_final.pt in its own leg-1 run dir, same box config and pin,
#   500M total, 4096 environments, seed 0;
# - same cadence as leg 1: checkpoint and evaluation every 5M, stairs slice with each
#   evaluation, monitor every 10M, a clip every second evaluation;
# - reattach the W&B run whose id travels in the checkpoint metadata;
# - TRUDI_CURRICULUM_SEED puts every robot back on the tile it held at 250,085,376
#   (configs/trudi/curriculum-seed/action_matching_stairs_<arm>_box500m_seed.json), and
#   --initial-episode-clocks randomized staggers the episode clocks before the first
#   action. The startup record lands in <run dir>/training_start.json and the voided first
#   episodes in <run dir>/initial_episode_guard.jsonl.
#
# Expected totals per cell after completion: 954 iterations, 500,170,752 transitions,
# 100 evaluations and 100 stairs slices, 50 clips, 50 monitors, minus interior slots
# already lost in leg 1. No in-job completion verifier runs: kit-trudi-verify-100m.py reads
# the Base lane's evaluation sections, not this lane's.
#
# GATE. Do not submit before the 16-env GPU check in
# docs/plans/resume-seed-fix.action-matching-port.md passes and Chris approves the leg.
#
# SMOKE=1 runs mode stairs-extend-500m-smoke instead: it resumes a COPY of each leg-1
# model_final.pt in a fresh smoke run dir, with the same pins, seed, randomized clocks and
# startup diagnostics, for three iterations (477 -> 480) with W&B disabled. It never writes
# to the leg-1 run dir or its W&B run. Those iterations reach no checkpoint, evaluation,
# slice, clip or monitor slot; the action-matching trainer does not require any.
#
#   mkdir -p slurm-logs && SMOKE=1 SCALDP_COMMIT=<commit> sbatch --partition=gpu_a100_short --time=00:30:00 containers/kit-trudi-action-matching-stairs-extend-500m.sbatch
#   mkdir -p slurm-logs && SCALDP_COMMIT=<commit> sbatch containers/kit-trudi-action-matching-stairs-extend-500m.sbatch
#
# WALL. Leg 1 took 5:05:06 (knee-and-ankle) and 4:58:42 (hip roll) for 250M; 8 h leaves
# margin.

#SBATCH --array=0-1
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --job-name=trudi-action-match-stairs-extend-500m
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out

set -euo pipefail

case "${SLURM_ARRAY_TASK_ID:-}" in
  0) ARM=kneeankle ;;
  1) ARM=hiproll ;;
  *)
    echo "kit-trudi-action-matching-stairs-extend-500m: array index must be 0 (kneeankle) or 1 (hiproll), got '${SLURM_ARRAY_TASK_ID:-}'" >&2
    exit 1
    ;;
esac

case "${SMOKE:-0}" in
  0) MODE=stairs-extend-500m ;;
  1) MODE=stairs-extend-500m-smoke ;;
  *)
    echo "kit-trudi-action-matching-stairs-extend-500m: SMOKE must be 0 or 1, got '${SMOKE}'" >&2
    exit 1
    ;;
esac

REPO="${REPO:-$HOME/scaldp}"
ARM="$ARM" exec bash "$REPO/containers/kit-trudi-action-matching-run.sh" "$MODE"
