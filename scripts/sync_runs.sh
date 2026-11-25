#!/usr/bin/env bash
# Pull the latest cluster run artifacts (checkpoints, configs, ONNX, videos) from
# JUWELS scratch into the local logs/ tree, for BOTH frameworks (rsl_rl + safe_rl).
# JUWELS is retired (2026-08-13); data retrieval only — this tool only pulls data.
#
# Skips bulky TensorBoard event files and wandb offline dirs. Non-destructive
# (no --delete). Requires a live JUWELS SSH session (2FA once, then multiplexed).
#
# Examples:
#   scripts/sync_runs.sh                 # sync rsl_rl + safe_rl
#   scripts/sync_runs.sh rsl_rl          # sync just one framework
#   REMOTE_HOST=juwels-booster scripts/sync_runs.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

REMOTE_HOST="${REMOTE_HOST:-juwels-cluster}"
REMOTE_BASE="${REMOTE_BASE:-/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER/scaldp-logs}"
LOCAL_LOGS="${LOCAL_LOGS:-$ROOT/logs}"

# Which frameworks to sync (default: both). Override via args.
if [[ "$#" -gt 0 ]]; then
  FRAMEWORKS=("$@")
else
  FRAMEWORKS=(rsl_rl safe_rl)
fi

RSYNC_EXCLUDES=(
  --exclude='events.out.tfevents.*'
  --exclude='wandb/'
)

for fw in "${FRAMEWORKS[@]}"; do
  src="$REMOTE_HOST:$REMOTE_BASE/$fw/"
  dst="$LOCAL_LOGS/$fw/"
  echo "===== sync $fw: $src -> $dst ====="
  mkdir -p "$dst"
  # Tolerate a framework dir that does not exist yet on the cluster (rc 23 = some
  # files/attrs not transferred, e.g. missing source subtree). Report and continue.
  if rsync -a --info=progress2 "${RSYNC_EXCLUDES[@]}" "$src" "$dst"; then
    :
  else
    rc=$?
    echo "[warn] rsync for '$fw' exited with code $rc (source may not exist yet on the cluster); continuing." >&2
  fi
done

echo "Done. Local runs under: $LOCAL_LOGS"
