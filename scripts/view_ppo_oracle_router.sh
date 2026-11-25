#!/usr/bin/env bash
# Launch the deterministic mixed-grid oracle PPO router in Viser.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-unitree-rl-mjlab:latest}"
HOST_PORT="${HOST_PORT:-18080}"
WARP_CACHE="${WARP_CACHE:-$ROOT/.cache/warp}"
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      [[ $# -ge 2 ]] || { echo "--port requires a value" >&2; exit 2; }
      HOST_PORT="$2"
      shift 2
      ;;
    --port=*)
      HOST_PORT="${1#*=}"
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

mkdir -p "$WARP_CACHE" "$ROOT/logs"
exec podman run --rm -it \
  --device nvidia.com/gpu=all \
  --ipc=host \
  -p "$HOST_PORT:8080" \
  -v "$ROOT/scripts:/workspace/scripts:ro" \
  -v "$ROOT/configs:/workspace/configs:ro" \
  -v "$ROOT/src:/workspace/src:ro" \
  -v "$ROOT/unitree_rl_mjlab:/workspace/unitree_rl_mjlab" \
  -v "$ROOT/logs:/workspace/logs" \
  -v "$ROOT/artifacts/trudi:/workspace/artifacts/trudi:ro" \
  -v "$WARP_CACHE:/root/.cache/warp" \
  -e MUJOCO_GL=egl \
  -e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  -w /workspace \
  "$IMAGE" \
  python -u /workspace/scripts/view_ppo_oracle_router.py \
    --port 8080 "${ARGS[@]}"
