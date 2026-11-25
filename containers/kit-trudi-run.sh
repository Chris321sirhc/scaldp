#!/bin/bash
# Run the C-TruDi specialist campaign in the Apptainer image on bwUniCluster 3.0.
#
# This is the cluster equivalent of `make trudi-campaign`, which cannot run here:
# that target shells out to podman, and the site has no podman and no docker.
# The campaign driver itself (scripts/train_trudi_four.sh) is container-agnostic
# and is reused unchanged — capacity ladder, per-task failure isolation and all.
#
#   batch:        invoked by containers/kit-trudi-train.sbatch
#   interactive:  srun containers/kit-trudi-run.sh stairs      (inside salloc)
#
# Usage:
#   kit-trudi-run.sh                       # all four terrains
#   kit-trudi-run.sh slopes rough waves    # a subset (restart after a failure)
#
# Site constants come from kit-env.sh. Campaign knobs, passed through to the
# driver:
#   NUM_ENVS               force a count and skip the capacity ladder
#   CANDIDATES             ladder to probe (default "8192 4096 2048")
#   TARGET_MINIBATCH_SIZE  keep minibatch size equal across terrain capacities
#   RESUME=1               continue each cell from its newest checkpoint
#                          (logs/trudi/<profile>/<task>/*_<seed>), same run dir,
#                          same wandb run id; a completed cell is skipped.
#                          The checkpoint interval stays the config's own.
#   NOISY=1                train on the -Noisy task variants. NOT the default any
#                          more: that was the retired 50M campaign's cell set.
#                          Bare (Unoise headline) ids are the default -- see D25
#                          and containers/kit-trudi-train.sbatch.
#   SEEDS                  training seeds per terrain (default "0"). The PPO
#                          baseline runs three, so a matched C-TruDi row needs
#                          three too — a single seed carries no interval.
#
# VIDEO is a non-negative evaluation cadence. Unset preserves the
# `training.video_every_n_evaluations` value in configs/trudi/shared.yaml; zero
# disables clips and a positive value records every Nth evaluation. This launcher
# passes it through train_trudi_four.sh to train_trudi_mjlab.py.
#
# WANDB_ENTITY defaults to `chrismitschmiss` from kit-env.sh. C-TruDi seed 0
# (job 6362903) is on `christopher-gabrian/mjlab` with the T5 PPO baselines, so
# the matched seeds 1-2 must pin the old entity or the comparison splits:
#   WANDB_ENTITY=christopher-gabrian sbatch containers/kit-trudi-train.sbatch
# kit-env.sh carries the reasoning and the rsync warning.
set -euo pipefail

CANONICAL_PROFILE="canonical_reverse_base"
FORWARD_PROFILE="forward_trajectory_kl_base"
profile_env="${PROFILE:-}"
profile_arg=""
dry_run=0
tasks=()
while (($#)); do
  case "$1" in
    --profile)
      (($# >= 2)) || { echo "--profile requires a value" >&2; exit 2; }
      profile_arg="$2"
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    *)
      tasks+=("$1")
      shift
      ;;
  esac
done
if [[ -n "$profile_arg" && -n "$profile_env" && "$profile_arg" != "$profile_env" ]]; then
  echo "kit-trudi-run: profile mismatch: --profile=$profile_arg PROFILE=$profile_env" >&2
  exit 2
fi
if [[ -n "${VIDEO:-}" && ! "${VIDEO}" =~ ^[0-9]+$ ]]; then
  echo "kit-trudi-run: VIDEO must be a non-negative integer (unset keeps the config default), got ${VIDEO@Q}" >&2
  exit 2
fi
export VIDEO="${VIDEO:-}"
PROFILE="${profile_arg:-${profile_env:-$CANONICAL_PROFILE}}"
case "$PROFILE" in
  "$CANONICAL_PROFILE"|"$FORWARD_PROFILE") ;;
  *) echo "kit-trudi-run: unsupported Base profile: $PROFILE" >&2; exit 2 ;;
esac
export PROFILE
CANDIDATES="${CANDIDATES:-8192 4096 2048}"
export CANDIDATES
TRUDI_WANDB_PROJECT="${TRUDI_WANDB_PROJECT:-${WANDB_PROJECT:-mjlab}}"
export TRUDI_WANDB_PROJECT

if ((dry_run)); then
  repo="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
  echo "[kit] dry-run profile=$PROFILE tasks=${tasks[*]:-all four} video=${VIDEO:-config-default} config=terrain-owned+profile-overlay"
  if [[ -x "$repo/scripts/train_trudi_four.sh" || -f "$repo/scripts/train_trudi_four.sh" ]]; then
    PROFILE="$PROFILE" DRY_RUN=1 bash "$repo/scripts/train_trudi_four.sh" --dry-run "${tasks[@]}"
  else
    echo "[kit] missing driver: $repo/scripts/train_trudi_four.sh" >&2
    exit 2
  fi
  exit 0
fi

# Shared host-layout guard, site setup, and in-image import preflight.
source "$(dirname "${BASH_SOURCE[0]}")/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry

# Sized for the H100's 94 GB, not the workstation's 12 GB. The old "2048 1024 512"
# was a workstation-era leftover that capped the campaign at 2048 on a card that
# fits far more, and it disagreed with configs/trudi/shared.yaml's own preflight
# ladder ([4096, 2048, 1024]) -- the lower one silently governed the run.
#
# Raising this does NOT change the optimisation. TARGET_MINIBATCH_SIZE derives the
# minibatch COUNT from the resolved environment count (see target_minibatches in
# scripts/train_trudi_mjlab.py), so each minibatch still holds 2048 transitions and
# the total optimiser work is 4 epochs * total_transitions / 2048 regardless of
# num_envs. More environments buy parallel sampling, not a different training run.
# 128 rollout steps * 8192 envs / 2048 = 512 minibatches, so divisibility holds.
#
# The ladder still degrades loudly: a rung that cannot both roll out and update is
# rejected and the next is probed, so the worst case is the previous behaviour.
CANDIDATES="${CANDIDATES:-8192 4096 2048}"

# See kit-env.sh: a missing or rejected key degrades to offline capture rather
# than burning the queue wait. kit-wandb-sync.sh uploads metrics and videos later.
JOB_START_EPOCH="$(date +%s)"
WANDB_MODE="$(kit_wandb_effective_mode)"
wandb_env=()
[ "$WANDB_MODE" = online ] && wandb_env=(--env WANDB_API_KEY="$WANDB_API_KEY")

# Slurm's node-local TMPDIR is not mounted by Apptainer — see kit-env.sh.
tmp_bind=()
[ -n "${KIT_TMPDIR:-}" ] && [ -d "$KIT_TMPDIR" ] && tmp_bind=(--bind "$KIT_TMPDIR")

format=3
[[ "$PROFILE" == "$FORWARD_PROFILE" ]] && format=4
echo "===== C-TruDi campaign | profile=$PROFILE format=v$format sampler=ode tasks=${tasks[*]:-all four} seeds=${SEEDS:-0} noisy=${NOISY:-0} resume=${RESUME:-0} video=${VIDEO:-config-default} wandb=$WANDB_MODE dest=$WANDB_ENTITY/$TRUDI_WANDB_PROJECT console=$WANDB_CONSOLE commit=${SCALDP_COMMIT:-unavailable} output=$LOGS sif=$(basename "$SIF") ====="

# SLURM signals the batch shell, not the children: without this forward, the
# cell never sees the wall-clock warning or the pre-KILL SIGTERM and dies with
# nothing new on disk. Forwarded, train_trudi_mjlab.py's existing stop handler
# finishes the current iteration and exits on the latest checkpoint.
forward() {
  if [ -n "${CHILD:-}" ]; then
    kill -"$1" "$CHILD" 2>/dev/null || true
  fi
}
trap 'forward TERM' TERM
trap 'forward USR1' USR1

apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  --env WANDB_MODE="$WANDB_MODE" --env WANDB_PROJECT="$TRUDI_WANDB_PROJECT" \
  --env WANDB_ENTITY="$WANDB_ENTITY" --env WANDB_CONSOLE="$WANDB_CONSOLE" \
  --env SCALDP_COMMIT="${SCALDP_COMMIT:-}" \
  --env NUM_ENVS="${NUM_ENVS:-}" \
  --env CANDIDATES="$CANDIDATES" \
  --env TARGET_MINIBATCH_SIZE="${TARGET_MINIBATCH_SIZE:-}" \
  --env NOISY="${NOISY:-}" --env PROFILE="$PROFILE" \
  --env SEEDS="${SEEDS:-0}" \
  --env TASKS="${tasks[*]}" \
  --env RESUME="${RESUME:-0}" \
  ${wandb_env[@]+"${wandb_env[@]}"} \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${tmp_bind[@]+"${tmp_bind[@]}"} \
  --pwd /workspace \
  "$SIF" bash scripts/train_trudi_four.sh &
CHILD=$!
# Handling a trapped signal interrupts `wait`, and falling out of the script here
# would tear the cell down mid-grace, SIGKILLing the very clean stop the signal
# was for. Re-enter wait until the cell has actually exited, then propagate its
# status.
STATUS=0
while kill -0 "$CHILD" 2>/dev/null; do
  if ! wait "$CHILD"; then
    STATUS=$?
  fi
done

# Same accounting rule as kit-repro-campaign.sbatch: a cell that stopped cleanly
# on the warning exits 0; a scheduler kill with checkpoints newer than this job
# is resumable (75); one with nothing on disk is a real loss (76).
if [ "$STATUS" -gt 128 ]; then
  if [ -n "$(find "$LOGS/trudi" -name 'model_*.pt' -newermt "@${JOB_START_EPOCH}" -print -quit 2>/dev/null)" ]; then
    echo "[kit] killed mid-flight with checkpoints on disk; exit 75 (resumable, resubmit with RESUME=1)"
    exit 75
  fi
  echo "[kit] killed with nothing on disk; exit 76"
  exit 76
fi
exit "$STATUS"
