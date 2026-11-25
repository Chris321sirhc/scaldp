#!/usr/bin/env bash
# Re-score the five C-TruDi specialists under the corrected command contract
# (2026-08-12), logging metrics and a deployment clip to wandb for each.
#
# Why this is needed. The teacher reference has been re-measured with the
# command contract fixed (963-993 steps, 2-7% falls), but the specialist numbers
# on record (68-754) were measured in the broken environment. Until both sides
# are measured the same way the comparison table is not internally consistent.
#
# What this does NOT do. These checkpoints were *trained* with a 3-DOF command,
# so evaluating them on the corrected 2-DOF environment is off-distribution for
# them. The result quantifies how much of the specialists' deficit came from the
# extra commanded axis; it is not a substitute for retraining under the fixed
# contract, which stays blocked on the noisy task definitions.
#
# It also covers the two runs that never reached wandb (stairs@512 and the waves
# resume), which were launched without --wandb.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/logs/trudi/rescore-fixed-contract"
mkdir -p "$OUT"
LOG="$OUT/queue.log"
: > "$LOG"

: "${WANDB_API_KEY:?export WANDB_API_KEY (e.g. from ~/.netrc) before running}"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# task | run directory | checkpoint | envs it was trained with
RUNS=(
  "Unitree-G1-Stairs|2026-08-11_01-10_resume-35M|model_50069504.pt|2048"
  "Unitree-G1-Stairs|2026-08-11_23-13-23|model_50003968.pt|512"
  "Unitree-G1-Slopes|2026-08-11_09-51-10|model_50003968.pt|512"
  "Unitree-G1-RoughOnly|2026-08-11_13-12-19|model_50003968.pt|512"
  "Unitree-G1-Waves|2026-08-11_21-53-59|model_50003968.pt|512"
)

log "=== specialist re-score, corrected command contract ==="

for entry in "${RUNS[@]}"; do
  IFS='|' read -r task run ckpt envs <<< "$entry"
  name="${task#Unitree-G1-}-${envs}env"
  log "  $name  ($run/$ckpt)"
  if podman run --rm --device nvidia.com/gpu=all --ipc=host -e MUJOCO_GL=egl \
      -e WANDB_API_KEY="$WANDB_API_KEY" -e WANDB_MODE=online \
      -e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
      -v "$ROOT/src:/workspace/src" -v "$ROOT/scripts:/workspace/scripts" \
      -v "$ROOT/configs:/workspace/configs" \
      -v "$ROOT/unitree_rl_mjlab:/workspace/unitree_rl_mjlab" -v "$ROOT/logs:/workspace/logs" \
      -w /workspace unitree-rl-mjlab:latest \
      python -u /workspace/scripts/eval_trudi_mjlab.py "$task" \
        --checkpoint "/workspace/logs/trudi/$task/$run/$ckpt" \
        --episodes 100 \
        --output "/workspace/logs/trudi/rescore-fixed-contract/$name.json" \
        --wandb --wandb-name "rescore-fixed-$name" \
      > "$OUT/$name.log" 2>&1; then
    log "    ok"
  else
    log "    FAILED (see $name.log)"
  fi
done

log "=== done ==="
