#!/usr/bin/env bash
# Retry H-E184 row 0 without a campaign alias that disappears before job start.
# REPO points at the retained, receipt-pinned deployment, not this wrapper's tree.
set -euo pipefail
[[ $# -ge 1 && $# -le 2 ]] || { echo 'usage: retry-waves-s1-row0.sh ABSOLUTE_REPO [--dry-run]' >&2; exit 2; }
REPO="$1"; export REPO
mode="${2:-submit}"
[[ "$REPO" == /* && ( "$mode" == submit || "$mode" == --dry-run ) ]] || exit 2
slug=2026-10-27-go2-fwdscan-waves-s1-sensitivity
source "$REPO/containers/site-profile.sh"
# Replay the same retained campaign now and on the compute node.
scaldp_job_load kit "$slug" "$REPO"
[[ "$PARTITION" == gpu_h100_short && "$TIME" == 00:30:00 && "$ENTRY_POINT" == eval_policy.py ]] || exit 2
[[ "$CELL_0_TASK" == Unitree-Go2-Rough-G1Cmd-FwdScan ]] || exit 2
command=(sbatch --account=ka --job-name="eval-$slug-row0-retry"
  --chdir="$REPO" --gres=gpu:1 --cpus-per-task=24
  --partition="$PARTITION" --time="$TIME" --array=0
  --exclude=uc3n082,uc3n088
  "$REPO/containers/kit/eval.sbatch" kit "$slug" "$REPO")
echo "H-E184 Go2 waves row=0 task=$CELL_0_TASK"
if [[ "$mode" == --dry-run ]]; then
  printf '%q ' "${command[@]}"; printf '\n'
else
  [[ "${LOGS:-}" == /* ]] || { echo "set LOGS to the retained isolated output root" >&2; exit 2; }
  export LOGS
  mkdir -p "$REPO/slurm-logs"
  "${command[@]}"
fi
