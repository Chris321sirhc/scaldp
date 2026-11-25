#!/usr/bin/env bash
# Pull the Phase-3 DiffusionPolicy training output + the DP-trained dataset from
# JUWELS scratch into local logs/dp/ + datasets/lerobot_dp/, for local
# eval/visualisation (scripts/eval_dp*, scripts/view.py --family dp).
# JUWELS is retired (2026-08-13); data retrieval only — this tool only pulls data.
#
# Default fetches ONLY the final checkpoint's inference weights
# (checkpoints/last/pretrained_model, ~1 GB) + the wandb offline run dir
# (training metrics, tiny) + the merged_locomotion dataset (~200 MB).
#   --all-ckpts : also fetch every checkpoint's pretrained_model (~12 GB more)
#   --full-ckpt : also fetch training_state (optimizer state, for resuming — large)
#
# Non-destructive (no --delete). Requires a live JUWELS SSH master (2FA once).
#
# Examples:
#   scripts/sync_dp.sh                 # last ckpt weights + wandb + dataset (~1.2 GB)
#   scripts/sync_dp.sh --all-ckpts     # + all 12 checkpoints' weights (~13 GB)
#   scripts/sync_dp.sh --full-ckpt     # + training_state of the last ckpt (+2 GB)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

REMOTE_HOST="${REMOTE_HOST:-juwels-cluster}"
REMOTE_BASE="${REMOTE_BASE:-/p/KIT_WORKSPACE//JSC_USER_PLACEHOLDER}"
OUT_RUN="${OUT_RUN:-dp_merged_locomotion}"
DATASET="${DATASET:-merged_locomotion}"

ALL_CKPTS=0
FULL_CKPT=0
for arg in "$@"; do
  case "$arg" in
    --all-ckpts) ALL_CKPTS=1 ;;
    --full-ckpt) FULL_CKPT=1 ;;
    -h|--help)
      sed -n '2,21p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown flag: $arg (try --help)" >&2; exit 2 ;;
  esac
done

REMOTE_OUT="$REMOTE_BASE/scaldp-dp-outputs/$OUT_RUN"
REMOTE_DS="$REMOTE_BASE/scaldp-datasets/lerobot_dp/$DATASET"
LOCAL_OUT="$ROOT/logs/dp/$OUT_RUN"
LOCAL_DS="$ROOT/datasets/lerobot_dp/$DATASET"

EXCLUDES=(--exclude='events.out.tfevents.*')

mode="default (last pretrained_model + wandb + dataset)"
[[ "$ALL_CKPTS" -eq 1 ]] && mode="all checkpoints' pretrained_model + wandb + dataset"
[[ "$FULL_CKPT" -eq 1 ]] && mode="$mode [+ training_state]"

echo "===== DP sync: $REMOTE_HOST -> local ====="
echo "  outputs: $REMOTE_OUT -> $LOCAL_OUT"
echo "  dataset: $REMOTE_DS -> $LOCAL_DS"
echo "  mode:    $mode"
# Pre-flight sizes (read-only; tolerate missing remote dirs).
ssh "$REMOTE_HOST" \
  "echo '  remote output:'; du -sh '$REMOTE_OUT' 2>/dev/null || echo '    (missing)';
   echo '  remote dataset:'; du -sh '$REMOTE_DS' 2>/dev/null || echo '    (missing)'" || true

mkdir -p "$LOCAL_OUT/train/checkpoints/last/pretrained_model" "$LOCAL_DS"

# 1. Checkpoints.
if [[ "$ALL_CKPTS" -eq 1 ]]; then
  # All checkpoints' weights (skip the 'last' symlink on the wire; recreate locally).
  if [[ "$FULL_CKPT" -eq 1 ]]; then
    exc=(--exclude='last')
    what="weights + training_state"
  else
    exc=(--exclude='training_state/' --exclude='last')
    what="weights only"
  fi
  echo "===== sync: all checkpoints ($what) ====="
  rsync -aL --info=progress2 "${EXCLUDES[@]}" "${exc[@]}" \
    "$REMOTE_HOST:$REMOTE_OUT/train/checkpoints/" \
    "$LOCAL_OUT/train/checkpoints/"
  # Point the local 'last' at the highest step (060000 for the 60k run).
  last_step=$(ls "$LOCAL_OUT/train/checkpoints" | grep -E '^[0-9]+$' | sort -n | tail -1)
  [[ -n "$last_step" ]] && ln -snf "$last_step" "$LOCAL_OUT/train/checkpoints/last"
else
  echo "===== sync: final checkpoint weights (pretrained_model) ====="
  # -L dereferences the remote 'last' symlink so the local copy is a real dir.
  rsync -aL --info=progress2 "${EXCLUDES[@]}" \
    "$REMOTE_HOST:$REMOTE_OUT/train/checkpoints/last/pretrained_model/" \
    "$LOCAL_OUT/train/checkpoints/last/pretrained_model/"
  if [[ "$FULL_CKPT" -eq 1 ]]; then
    mkdir -p "$LOCAL_OUT/train/checkpoints/last/training_state"
    echo "===== sync: final checkpoint training_state ====="
    rsync -aL --info=progress2 "${EXCLUDES[@]}" \
      "$REMOTE_HOST:$REMOTE_OUT/train/checkpoints/last/training_state/" \
      "$LOCAL_OUT/train/checkpoints/last/training_state/"
  fi
fi

# 2. Wandb offline run dir (training metrics; small — for the loss curve + later
#    wandb-sync from a networked machine).
mkdir -p "$LOCAL_OUT/train/wandb"
echo "===== sync: wandb offline run dir ====="
rsync -a --info=progress2 "${EXCLUDES[@]}" \
  "$REMOTE_HOST:$REMOTE_OUT/train/wandb/" \
  "$LOCAL_OUT/train/wandb/" || echo "[warn] wandb dir not found remotely; continuing"

# 3. DP-ready dataset.
echo "===== sync: dataset $DATASET ====="
rsync -a --info=progress2 "${EXCLUDES[@]}" \
  "$REMOTE_HOST:$REMOTE_DS/" \
  "$LOCAL_DS/"

echo "Done. Local DP outputs: $LOCAL_OUT"
echo "Local DP dataset:      $LOCAL_DS"
