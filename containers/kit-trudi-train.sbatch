#!/bin/bash
# Slurm batch: the C-TruDi specialist campaign on bwUniCluster 3.0, via Apptainer.
# Sequential over the four terrains in ONE job, because the driver resolves
# capacity per terrain and isolates a failing task from the rest.
#
# Submit:
#   mkdir -p slurm-logs && sbatch containers/kit-trudi-train.sbatch
# Subset (restart after a failure) / overrides:
#   TRUDI_TASKS="slopes rough waves" sbatch containers/kit-trudi-train.sbatch
#   NUM_ENVS=2048 TARGET_MINIBATCH_SIZE=2048 sbatch containers/kit-trudi-train.sbatch
#   VIDEO=0 sbatch containers/kit-trudi-train.sbatch       # disable clips
#   VIDEO=2 sbatch containers/kit-trudi-train.sbatch       # every second evaluation
# Extra seeds (seed 0 already exists from job 6304769):
#   SEEDS="1 2" sbatch containers/kit-trudi-train.sbatch
#   PROFILE=forward_trajectory_kl_base sbatch containers/kit-trudi-train.sbatch
#
# Resume. A cell killed by the wall clock, preemption or node death is continued by
# resubmitting the SAME submission line with RESUME=1: the driver locates the cell's
# newest run directory and checkpoint under logs/trudi/<profile>/<task>/, passes
# them to train_trudi_mjlab.py's --resume/--run-dir, and the wandb run id rides in
# the checkpoint metadata, so a cell resumed any number of times is still one run.
#   RESUME=1 sbatch containers/kit-trudi-train.sbatch
#
# --signal asks SLURM for a warning 300 s before the wall clock; the script forwards
# it to the cell, which finishes the current iteration (about two minutes at campaign
# size), writes any checkpoint boundary it crosses, and exits on the latest
# checkpoint instead of being killed mid-flight by SIGKILL.

#SBATCH --partition=gpu_h100          # H100 94 GB, 72 h max wall
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --exclude=uc3n082,uc3n088     # EGL clips fail there (H-E44; hub .agent/references/kit-cluster.md)
#SBATCH --time=08:00:00               # Chris, 2026-08-29: 8 h is more than sufficient for a
                                      # base run (observed 6-7 h) and asking for the 72 h
                                      # partition maximum only costs scheduling priority.
                                      # Override per submit with `sbatch -t HH:MM:SS`; the
                                      # student may need longer and that is Chris's call.
#SBATCH --signal=B:USR1@300           # warn the cell 300 s before the wall clock
#SBATCH --job-name=g1-trudi-campaign
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out
# See kit-train.sbatch for why --output is relative and why there is no --account.

set -euo pipefail

# The whole point of the cluster run: locally, only stairs fit at 2048 on a 12 GB
# card, so the parallelism result rests on one terrain. 94 GB should clear that
# for all four and turn it into a four-terrain claim.
export NUM_ENVS="${NUM_ENVS:-}"                        # empty = run the capacity ladder
export TARGET_MINIBATCH_SIZE="${TARGET_MINIBATCH_SIZE:-2048}"
if [[ -n "${VIDEO:-}" && ! "${VIDEO}" =~ ^[0-9]+$ ]]; then
  echo "kit-trudi-train: VIDEO must be a non-negative integer (unset keeps the config default), got ${VIDEO@Q}" >&2
  exit 2
fi
export VIDEO="${VIDEO:-}"
# 0 = the bare (Unoise headline) task ids. Was 1 for the retired 50M campaign,
# whose -Noisy cell set is superseded (D25): training happens under bare ids
# only, the four provided teachers trained under bare ids, and the evaluated
# matrix is headline (bare) + transfer_noisefree (-Clean). NOISY=1 would train
# students in a mode no teacher and no evaluation cell uses, and nothing
# downstream would catch it -- train_trudi_mjlab.py accepts the '-Noisy'
# variant against a bare config on purpose and lets the CLI win.
export NOISY="${NOISY:-0}"                             # bare ids; see D25
# One seed reproduces the original campaign. The PPO baseline runs three, and a
# one-seed C-TruDi row cannot carry an interval against a three-seed one, so the
# matched comparison needs SEEDS="1 2" on top of the seed-0 runs already on disk.
# Budget: the four-terrain campaign took 07:08:51, so two more seeds is ~14 h.
export SEEDS="${SEEDS:-0}"
export PROFILE="${PROFILE:-canonical_reverse_base}"
TRUDI_TASKS="${TRUDI_TASKS:-}"                         # empty = all four
RESUME="${RESUME:-0}"                                  # 1 = continue the cells from their newest checkpoints
export RESUME

REPO="${REPO:-$HOME/scaldp}"
"$REPO/containers/kit-trudi-run.sh" --profile "$PROFILE" $TRUDI_TASKS
