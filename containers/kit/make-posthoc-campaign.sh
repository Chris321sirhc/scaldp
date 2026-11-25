#!/usr/bin/env bash
# Write a campaign .env that renders post-hoc clips for many finished Go2 depth runs.
#
#   containers/kit/make-posthoc-campaign.sh <slug> <run-dir-under-LOGS>... [-- extra flags]
#   containers/kit/submit.sh <slug> eval
#
# One array cell per run dir (cell n = nth argument), each running
# scripts/eval_posthoc_clips.py on <run-dir>/model_final.pt inside the 30-minute
# gpu_h100_short wall. Run dirs are paths inside the container's /workspace/logs.
# submit.sh already keeps KIT EGL jobs off uc3n082 and uc3n088 (H-E44).
# LOGS and SIF in the calling environment are written into the .env (a campaign that
# lives outside the default workspace, such as a proof tree).
# Extra flags after `--` go to every cell, e.g. `-- --clips-per-terrain 2 --wandb-upload`.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
slug="${1:?slug, e.g. 2026-10-22-posthoc-clips}"; shift
campaign_re='^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$'
[[ "$slug" =~ $campaign_re ]] || { echo "slug must match $campaign_re" >&2; exit 1; }
runs=()
while (( $# )) && [[ "$1" != -- ]]; do runs+=("$1"); shift; done
(( $# )) && shift
extra="$*"
(( ${#runs[@]} )) || { echo "name at least one run dir" >&2; exit 1; }
out="$here/campaigns/$slug.env"
[ ! -e "$out" ] || { echo "refusing to overwrite $out" >&2; exit 1; }
{
  echo "# Post-hoc clips (H-E125): ${#runs[@]} finished Go2 depth run(s), one cell each."
  echo "# Renders media/clip per terrain from model_final.pt; see scripts/eval_posthoc_clips.py."
  echo "export CAMPAIGN=$slug"
  echo "export TASK=Unitree-Go2-Rough-G1Cmd-Depth ROBOT=go2"
  echo "export ENTRY_POINT=eval_posthoc_clips.py RUN_PURPOSE=none"
  [ -z "${LOGS:-}" ] || echo "export LOGS=$LOGS"
  [ -z "${SIF:-}" ] || echo "export SIF=$SIF"
  echo "export PARTITION=gpu_h100_short TIME=00:30:00 ARRAY=0-$(( ${#runs[@]} - 1 ))"
  for i in "${!runs[@]}"; do
    echo "export CELL_${i}_ARGS=\"--run-dir /workspace/logs/${runs[$i]} $extra\""
  done
} > "$out"
echo "$out"
