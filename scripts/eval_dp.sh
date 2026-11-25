#!/usr/bin/env bash
# Closed-loop eval for the G11 DiffusionPolicy (Phase 3.2). Boots the DP inference
# server (lerobot-dp container) and runs scripts/eval_dp.py in the sim container,
# producing logs/dp/closedloop_metrics.json + per-terrain MP4 rollouts. Tears both
# containers down on exit. See scripts/view.py --family dp for the interactive
# counterpart.
#
# Usage:
#   scripts/eval_dp.sh                        # all 4 terrains, 1 env x 1000 steps
#   scripts/eval_dp.sh flat rough              # subset of terrains
#   scripts/eval_dp.sh flat --steps 500       # extra args pass through
#   INFERENCE_STEPS=20 scripts/eval_dp.sh     # slower/higher-fidelity sampling
#
# Requires both images locally: `lerobot-dp:latest` + `unitree-rl-mjlab:latest`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CHECKPOINT="${CHECKPOINT:-logs/dp/dp_merged_locomotion/train/checkpoints/last/pretrained_model}"
INFERENCE_STEPS="${INFERENCE_STEPS:-10}"
QUANTIZE_DEPTH="${QUANTIZE_DEPTH:-0}"
PORT="${PORT:-8790}"
SERVER_NAME="${SERVER_NAME:-dp-server}"

LEROBOT_IMAGE="${LEROBOT_IMAGE:-lerobot-dp:latest}"
SIM_IMAGE="${SIM_IMAGE:-unitree-rl-mjlab:latest}"

if [[ ! -d "$ROOT/$CHECKPOINT" ]]; then
  echo "[eval] checkpoint dir not found: $ROOT/$CHECKPOINT" >&2
  echo "       sync first: scripts/sync_dp.sh" >&2
  exit 1
fi

cleanup() {
  echo "[eval] shutting down server container..."
  podman rm -f "$SERVER_NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

# --- 1. start the DP policy server ---------------------------------------------
echo "[eval] starting DP policy server ($LEROBOT_IMAGE)..."
podman rm -f "$SERVER_NAME" >/dev/null 2>&1 || true
quant_flag=""
[[ "$QUANTIZE_DEPTH" == "1" ]] && quant_flag="--quantize-depth"
podman run -d --rm --name "$SERVER_NAME" --network host \
  --device nvidia.com/gpu=all --ipc=host \
  -v "$ROOT/scripts:/workspace/scripts" \
  -v "$ROOT/logs:/workspace/logs" \
  -v "$ROOT/datasets:/workspace/datasets" \
  -w /workspace "$LEROBOT_IMAGE" \
  python -u /workspace/scripts/dp_policy_server.py \
  --checkpoint "/workspace/$CHECKPOINT" \
  --num-inference-steps "$INFERENCE_STEPS" \
  --port "$PORT" $quant_flag

# --- 2. wait for readiness ------------------------------------------------------
echo "[eval] waiting for server health on 127.0.0.1:$PORT..."
ok=""
for i in $(seq 1 90); do
  if curl -s -m 1 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "[eval] server healthy after ${i}s"; ok=1; break
  fi
  sleep 1
done
if [[ -z "$ok" ]]; then
  echo "[eval] server did not become healthy; logs:" >&2
  podman logs "$SERVER_NAME" >&2 || true
  exit 1
fi

# --- 3. run eval_dp.py (sim container) -----------------------------------------
echo "[eval] running closed-loop eval ($SIM_IMAGE)..."
podman run --rm --device nvidia.com/gpu=all --ipc=host --network host \
  -e MUJOCO_GL=egl \
  -e PYTHONPATH=/workspace/unitree_rl_mjlab \
  -v "$ROOT:/workspace" -w /workspace/unitree_rl_mjlab \
  "$SIM_IMAGE" \
  python -u /workspace/scripts/eval_dp.py \
  --server-url "http://127.0.0.1:$PORT" \
  --out-dir /workspace/logs/dp \
  "$@"
