#!/bin/bash
# Read-only "evaluate a training run" helper for bwUniCluster 3.0. Run on a LOGIN
# node (no GPU, no container, no srun): it only queries Slurm and reads the
# workspace logs. Light enough for a login node, which the site polices strictly —
# anything compute-like there is killed without notice.
#
#   ssh kit-cluster                                  # (or non-interactively:)
#   ssh kit-cluster '$HOME/scaldp/containers/kit-status.sh'
#
# Shows, in order:
#   1. your queued/running jobs        (squeue --me — this site shows ONLY your own)
#   2. today's finished jobs           (sacct: state / elapsed / exit code)
#   3. recent run dirs + latest model_*.pt iteration + policy.onnx presence
#   4. tail of the newest slurm-*.out  (rsl_rl prints per-iteration reward there)
#   5. workspace expiry                (ws_list — results are NOT backed up)
#
# Override via env: BASE LOGS TAIL_LINES RUNS_SHOWN SLURM_OUT_DIR
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/kit-env.sh"

TAIL_LINES="${TAIL_LINES:-30}"
RUNS_SHOWN="${RUNS_SHOWN:-8}"
# kit-*.sbatch write --output relative to the submit dir (see the header there).
SLURM_OUT_DIR="${SLURM_OUT_DIR:-$REPO/slurm-logs}"

SCHED_DOWN=0
echo "===== 1. queued / running jobs (squeue --me) ====="
# The Slurm controller can be unreachable (restart / maintenance) even when the
# SSH login node is fine. Guard it so a controller outage does NOT abort the
# script (set -e): the disk-side sections below need no scheduler and stay valid.
if squeue --me -o '%.10i %.20j %.9T %.10M %.6D %R' 2>/dev/null; then
  :
else
  SCHED_DOWN=1
  echo ">>> SCHEDULER UNREACHABLE — Slurm controller down (restart/maintenance)."
  echo ">>> squeue/sacct skipped; you cannot submit jobs until it returns."
  echo ">>> Disk-side run state below is still valid. Re-check later; do not spin."
fi

echo
echo "===== 2. finished jobs since midnight (sacct) ====="
if [ "$SCHED_DOWN" = 1 ]; then
  echo "(skipped — scheduler unreachable)"
else
  sacct -X --starttime=today -o JobID,JobName%20,State,Elapsed,ExitCode 2>/dev/null \
    || echo "(sacct unavailable)"
fi

echo
echo "===== 3. recent run dirs under $LOGS (newest $RUNS_SHOWN) ====="
found_runs=0
for family in rsl_rl trudi; do
  [ -d "$LOGS/$family" ] || continue
  found_runs=1
  echo "--- $family ---"
  find "$LOGS/$family" -mindepth 2 -maxdepth 2 -type d -printf '%T@ %p\n' 2>/dev/null \
    | sort -rn | head -n "$RUNS_SHOWN" | while read -r _ts run; do
      last_ckpt=$(find "$run" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' 2>/dev/null \
        | sed 's/[^0-9]//g' | sort -n | tail -1)
      onnx="no"; [ -f "$run/policy.onnx" ] && onnx="yes"
      printf '  %s | last_ckpt=model_%s.pt | onnx=%s\n' \
        "${run#"$LOGS"/"$family"/}" "${last_ckpt:-none}" "$onnx"
    done
done
[ "$found_runs" = 0 ] && echo "(no rsl_rl or trudi run dirs under $LOGS yet)"

echo
echo "===== 4. tail of newest slurm-*.out in $SLURM_OUT_DIR (last $TAIL_LINES lines) ====="
newest_out=$(find "$SLURM_OUT_DIR" -maxdepth 1 -name '*.out' -printf '%T@ %p\n' 2>/dev/null \
  | sort -rn | head -1 | cut -d' ' -f2-)
if [ -n "$newest_out" ]; then
  echo "--- $newest_out ---"
  tail -n "$TAIL_LINES" "$newest_out"
else
  echo "(no *.out in $SLURM_OUT_DIR)"
fi

echo
echo "===== 5. workspace expiry (ws_list) ====="
# Workspaces expire (10 d default, 60 d max, 3 extensions) and are NOT backed up.
# Results must be evacuated before the date below, not after.
ws_list 2>/dev/null || echo "(ws_list unavailable)"
