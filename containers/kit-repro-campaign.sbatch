#!/bin/bash
# Slurm array: the paper-repro two-arm comparison on bwUniCluster 3.0, via Apptainer.
#
# One array task per (task, arm, seed) cell. An array rather than one sequential job
# because the full matrix is ~63 GPU-hours: it fits a 72 h wall only with no margin and
# no survivable failure, whereas an array spreads the same GPU-hours across slots and
# loses only the failing cell.
#
# Submit the default campaign (Chris's 8 tasks x 2 arms x 5 seeds = 80 cells):
#   mkdir -p slurm-logs && sbatch --array=0-79 containers/kit-repro-campaign.sbatch
#
# The cell count MUST match --array. Print it first, and never guess:
#   containers/kit-repro-campaign.sbatch --count
#
# Subsets and overrides:
#   TASKS="CartpoleBalance CheetahRun" SEEDS="1000 2000" sbatch --array=0-3 ...
#   ARMS="reference" sbatch --array=0-39 ...
#   STEPS=1000000 EVALS=2 sbatch -p gpu_a100_short -t 00:30:00 --array=0-0 ...   # gate run
#     gpu_a100_short caps at 30 min, far too short for a 15M cell, but it starts in
#     minutes where gpu_h100 is hours out, which is what a gate wants.
#
# Resume. A cell killed by the scheduler (wall clock, preemption, node death) is
# continued by resubmitting the SAME submission line with RESUME=1: the cell finds its
# newest checkpoint under its deterministic run directory (runs/<task>/ours_runner/seed<seed>)
# and keeps going with the same wandb run id, so a cell resumed any number of times is
# still one run. RESUME_CKPT_INTERVAL bounds how much work a kill can lose (default:
# the cell budget's eighth). A fresh (RESUME=0) submission into a directory that
# already holds a run is refused rather than overwriting it.
#   RESUME=1 sbatch --array=0-0 containers/kit-repro-campaign.sbatch
#
# --signal asks SLURM for a warning 120 s before the wall clock, which the script
# forwards to the cell; the cell finishes the current iteration and closes on its
# latest checkpoint instead of being killed mid-flight by SIGKILL with nothing new
# on disk.
#
# Re-probe the queue first:  containers/kit-probe.sh wait -t 24:00:00

#SBATCH --partition=gpu_h100          # H100 94 GB, 72 h max wall
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=08:00:00               # per CELL, not the campaign; explicit (site default is 10 min)
#SBATCH --signal=B:USR1@120           # warn the cell 120 s before the wall clock
#SBATCH --job-name=paper-repro
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --error=slurm-logs/%x-%A_%a.out
# --output is relative to the submit dir, so `mkdir -p slurm-logs` first.
# No --account line: see kit-train.sbatch.

set -euo pipefail

REPO="${REPO:-$HOME/scaldp}"
SUBDIR="$REPO/paper-repro"

# Chris's campaign selection, 2026-08-27. Override with TASKS=... to run any subset,
# including all 21. Kept here rather than read from tasks.toml so that the cell ordering
# is fixed by the launcher and an array index always means the same cell.
TASKS="${TASKS:-CartpoleBalance BallInCup FingerSpin ReacherEasy CheetahRun HopperHop WalkerRun Ant-Flat}"
# ours_runner is P9's arm and is deliberately NOT in the default pair: it only runs on
# mjlab tasks, so including it here would fail six of every eight cells. Select it
# explicitly: ARMS="ours_runner" TASKS="Ant-Flat".
ARMS="${ARMS:-reference ours}"
# The reference's own DMC seeds, experiments/dmc_reppo_dime_rev_kl.yaml, first five.
SEEDS="${SEEDS:-1000 2000 3000 4000 5000}"
STEPS="${STEPS:-}"                      # empty = the task table's campaign_steps (15M)
# Evaluations over the run. The recipe REFUSES a budget that would evaluate fewer times
# than asked, because upstream only evaluates from iteration measure_burnin=3 and a short
# run otherwise produces a healthy-looking wandb run carrying no result. A 1M gate run is
# 8 iterations, so it needs EVALS=2, not the campaign's 20.
EVALS="${EVALS:-}"
VIDEO="${VIDEO:-0}"
export VIDEO
RESUME="${RESUME:-0}"
RESUME_CKPT_INTERVAL="${RESUME_CKPT_INTERVAL:-}"
export RESUME RESUME_CKPT_INTERVAL
JOB_START_EPOCH="$(date +%s)"

# --- build the cell list -------------------------------------------------------
# SEED-major, not task-major. With few concurrent slots a task-major order finishes all
# five seeds of one task before starting the next, so a half-done campaign covers one task
# instead of eight. This order gives seed 1000 of every task first, so partial results are
# already a full-width comparison at one seed.
CELLS=()
for seed in $SEEDS; do
  for task in $TASKS; do
    for arm in $ARMS; do
      CELLS+=("$task|$arm|$seed")
    done
  done
done

if [ "${1:-}" = "--count" ]; then
  echo "${#CELLS[@]} cells -> sbatch --array=0-$(( ${#CELLS[@]} - 1 ))"
  printf '%s\n' "${CELLS[@]}" | head -5
  echo "..."
  exit 0
fi

INDEX="${SLURM_ARRAY_TASK_ID:?this script must be submitted as an array; see --count}"
if [ "$INDEX" -ge "${#CELLS[@]}" ]; then
  echo "array index $INDEX is beyond the ${#CELLS[@]} cells this matrix defines" >&2
  exit 2
fi
IFS='|' read -r TASK ARM SEED <<< "${CELLS[$INDEX]}"

# --- the shared invariants -----------------------------------------------------
# Point the preflight at OUR image before init. kit-env.sh assigns
# SIF="${SIF:-$BASE/unitree-rl-mjlab.sif}", so an exported value wins; without this the
# preflight would exercise the sim image, which verifies nothing about this campaign and
# could fail the job for reasons that have nothing to do with it.
BASE_GUESS="$(ws_find scaldp 2>/dev/null || echo "")"
export SIF="${REPRO_SIF:-${BASE_GUESS:-$HOME}/paper-repro.sif}"
# The vendored tree is deliberately absent from this path, so `src` resolves solely to
# unitree_rl_mjlab and the two-src collision cannot confuse the check.
export PREFLIGHT_PYTHONPATH="/workspace/src:/workspace:/workspace/unitree_rl_mjlab"

# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
# Explicit modules: what this campaign actually imports. trudi/ is the code under test,
# mujoco_playground is the mjx backend, src.tasks registers Ant-Flat for the mjlab one.
kit_launch_init trudi.trainers.base.registry mujoco_playground mjlab.tasks src.tasks
kit_log_args run_arm.py
[ -f "$SIF" ] || { echo "image not found: $SIF (build locally, podman save, rsync, apptainer build)" >&2; exit 2; }

# The vendored reference is NOT rsynced: it is reproducible from the hash-checked
# archive, so shipping it would only create a copy that can drift. Extract it ONCE on
# the login node before submitting, never here: 80 array tasks racing to write the same
# 1928 files would interleave. Fail fast instead, because discovering this after a queue
# wait costs hours.
# The image sets MUJOCO_GL=egl, which podman+CDI satisfies but apptainer --nv does not
# on every host: every `import mujoco` then dies with
# "'NoneType' object has no attribute 'eglQueryString'". Physics needs no GL at all --
# MJX runs on JAX and mjlab on warp -- so EGL is only required when actually rendering.
# Ask for it only when video is on, and let the physics-only path run without it.
if [ "${VIDEO:-0}" -gt 0 ]; then
  MUJOCO_GL_MODE=egl
else
  MUJOCO_GL_MODE=""
fi

VENDOR="$SUBDIR/vendor/trudi-b564c531"
if [ ! -d "$VENDOR" ]; then
  echo "vendored reference missing at $VENDOR" >&2
  echo "run once on the login node: cd ~/scaldp/paper-repro && python3 scripts/setup_vendor.py" >&2
  exit 2
fi

STEP_ARGS=()
[ -n "$STEPS" ] && STEP_ARGS+=(--steps "$STEPS")
[ -n "$EVALS" ] && STEP_ARGS+=(--evals "$EVALS")

echo "[cell $INDEX/${#CELLS[@]}] task=$TASK arm=$ARM seed=$SEED steps=${STEPS:-campaign_default} resume=$RESUME"
echo "[provenance] scaldp=${SCALDP_COMMIT:-unknown} wandb=$WANDB_MODE"

# SLURM signals the batch shell, not the children, so nothing reaches the cell
# unless the shell forwards it. USR1 is the wall-clock warning (--signal above);
# TERM arrives at the limit ahead of SIGKILL. Both mean the same thing to the
# cell: finish the current iteration, land a checkpoint, exit.
WARNED=0
forward() {
  WARNED=1
  if [ -n "${CHILD:-}" ]; then
    kill -"$1" "$CHILD" 2>/dev/null || true
  fi
}
trap 'forward TERM' TERM
trap 'forward USR1' USR1

# Handling a trapped signal interrupts `wait`, and falling out of the script here
# would tear the cell down mid-grace, SIGKILLing the very clean stop the signal
# was for (observed: jobs 6738769/6738912 died at the USR1 line). Re-enter wait
# until the cell has actually exited, then propagate its status.

# The PARENT repo is bound, not just paper-repro: our arm imports trudi/ and the mjlab
# backend needs unitree_rl_mjlab/src. Binding only the subdirectory gives
# ModuleNotFoundError: No module named 'trudi'.
apptainer exec --nv \
  --bind "$REPO:/workspace/scaldp" \
  --bind "$LOGS:/workspace/scaldp/paper-repro/runs" \
  --bind "$CACHE:$HOME/.cache" \
  "${KIT_TMP_BIND[@]}" \
  "${KIT_WANDB_ENV[@]}" \
  --env PYTHONUNBUFFERED=1 \
  --env MUJOCO_GL="$MUJOCO_GL_MODE" \
  --env RESUME="$RESUME" \
  --env RESUME_CKPT_INTERVAL="$RESUME_CKPT_INTERVAL" \
  --pwd /workspace/scaldp/paper-repro \
  "$SIF" \
  python scripts/run_arm.py \
    --task "$TASK" --arm "$ARM" --seed "$SEED" \
    "${STEP_ARGS[@]}" "${KIT_LOG_ARGS[@]}" &
CHILD=$!
STATUS=0
# `if ! wait "$CHILD"; then STATUS=$?; fi` captured the status of the negation,
# which is 0 whenever wait failed, so STATUS was always 0 and every crash exited
# clean. Job 6739245_4 core-dumped and recorded COMPLETED 0:0 because of it.
# Capture wait's own status, and re-enter the loop while the child is alive: a
# trapped signal interrupts wait and returns 128+signum without the child having
# exited.
while kill -0 "$CHILD" 2>/dev/null; do
  wait "$CHILD"
  STATUS=$?
done

# Campaign accounting reads health as "N of M COMPLETED", so a wall-clock kill
# must not look like a crash. The cell exits 0 when it stopped cleanly on the
# warning. If the scheduler still killed it mid-flight, the presence of a
# checkpoint newer than this job decides the code: 75 (resumable -- resubmit
# with RESUME=1) or 76 (killed with nothing on disk -- a real loss). Anything
# else is the cell's own exit code, which is a real failure.
# The 75/76 mapping is for a SCHEDULER kill and nothing else. WARNED is set by
# the traps, so a signal death we never warned about is what it looks like: a
# crash. Job 6739245_4 aborted inside the clip path with SIGABRT (134); laundering
# that into "resumable" would hide a real failure behind a resubmit instruction.
if [ "$STATUS" -gt 128 ] && [ "${WARNED:-0}" -eq 1 ]; then
  if [ -n "$(find "$LOGS/$TASK/$ARM/seed$SEED" -name '*.pt' -newermt "@${JOB_START_EPOCH}" -print -quit 2>/dev/null)" ]; then
    echo "[cell] killed mid-flight with a checkpoint on disk; exit 75 (resumable, resubmit with RESUME=1)"
    exit 75
  fi
  echo "[cell] killed with nothing on disk; exit 76"
  exit 76
fi

# A cell that claims success must have left the artefact a finished run leaves.
# Job 6739245_4 exited 0 with five evaluation records instead of twenty-two and
# no checkpoint at all, and nothing noticed until the record count was counted by
# hand. Cheap invariant, checked here rather than trusted.
if [ "$STATUS" -eq 0 ]; then
  CELL_DIR="$LOGS/$TASK/$ARM/seed$SEED"
  if [ -z "$(find "$CELL_DIR" -name '*.pt' -print -quit 2>/dev/null)" ]; then
    echo "[cell] FAILED INVARIANT: exited 0 but left no checkpoint in $CELL_DIR; exit 77"
    exit 77
  fi
fi
exit "$STATUS"
