#!/usr/bin/env bash
# Re-measure the PPO reference after the command-contract fix (2026-08-12).
#
# Two defects invalidated the original reference:
#   1. the "command_vel" curriculum term overrode the forward/yaw-only pin at
#      runtime -> teachers saw a 3-DOF command they never trained on;
#   2. the teachers were fine-tuned on the FFS-reconstructor scan variants, but
#      configs/trudi/artifacts.json maps them to the clean task ids.
#
# (1) is fixed in the env. (2) can only be tested on stairs -- it is the one
# terrain with -Noisy / -Noisy2 registered, in our fork and in karam_mjlab alike.
# Which of the three stairs runs scores best is evidence for which variant the
# teacher actually trained on.
#
# No --std-floor anywhere: with the command pinned, dimension 7 is 0 against a
# teacher mean of 0, so the floor should no longer be needed. If a run still
# collapses, the floor was masking something else.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/logs/trudi/ppo-reference-fixed"
mkdir -p "$OUT"
LOG="$OUT/queue.log"
: > "$LOG"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

run() {
  local terrain="$1"; shift
  local label="$1"; shift
  log "  $terrain / $label"
  if podman run --rm --device nvidia.com/gpu=all --ipc=host -e MUJOCO_GL=egl \
      -e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
      -v "$ROOT/src:/workspace/src" -v "$ROOT/scripts:/workspace/scripts" \
      -v "$ROOT/configs:/workspace/configs" -v "$ROOT/artifacts:/workspace/artifacts" \
      -v "$ROOT/unitree_rl_mjlab:/workspace/unitree_rl_mjlab" -v "$ROOT/logs:/workspace/logs" \
      -w /workspace unitree-rl-mjlab:latest \
      python -u /workspace/scripts/eval_ppo_reference.py "$terrain" "$@" \
      > "$OUT/$terrain-$label.log" 2>&1; then
    log "    ok"
  else
    log "    FAILED (see $terrain-$label.log)"
  fi
}

log "=== PPO reference re-run, command contract fixed ==="

# Stairs: the scan-variant question. Same teacher, three environments.
log "--- stairs: which scan variant was the teacher trained on?"
run stairs clean
run stairs noisy  --task Unitree-G1-Stairs-Noisy
run stairs noisy2 --task Unitree-G1-Stairs-Noisy2

# The other three have no noisy task registered in either repo, so this
# isolates the command fix alone and is NOT the corrected reference for them.
log "--- slopes/rough/waves: command fix only, clean scan (no noisy task exists)"
run slopes clean
run rough  clean
run waves  clean

log "=== done ==="
