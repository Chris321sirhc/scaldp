#!/bin/bash
# Verify-only completion check for the W-0i box-arm array (default 6923947), after both
# cells finish. It writes nothing inside the run dirs.
#
# The array was launched without --require-complete, so there is no run_complete.json.
# The shared verifier (containers/kit-trudi-verify-100m.py) runs in its Slurm-log evidence
# mode, VERIFY_COMPLETION_SOURCE=slurm-out (decision T42). It reads the full budget, the
# single model_final.pt line and launcher exit=0 from each cell's own .out, and keeps every
# evaluation, monitor and clip grid check at the 250M counts.
#
# [USER DECISION] Chris, 2026-09-14: tolerate one missing interior slot per artifact type,
# as the 500M extension did. The teacherbox cell lost the evaluation at 180,355,072 and the
# clip at 40,370,176 to transient Warp CUDA error 901 captures. Terminal artifacts at
# 250,085,376 stay mandatory; the verifier prints every tolerated slot by name, and a second
# loss of the same type still fails.
#
#   VERIFY_ARRAY_JOB=6923947 sbatch containers/kit-trudi-verify-box-arms.sbatch
#
# Requires the synced tree to carry the T42 verifier mode: sync containers/ only after
# every cell of the array has finished.

#SBATCH --partition=dev_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --job-name=trudi-verify-box-arms
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail

REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-env.sh"

ARRAY_JOB="${VERIFY_ARRAY_JOB:-6923947}"
SEED=0
TASK="Unitree-G1-Stairs"

# Closed mapping, mirrors kit-trudi-box-arms-250m.sbatch on ROUTE=tanhrate.
cell_arm() {
  case "$1" in
    0) echo "teacherbox" ;;
    1) echo "rom" ;;
    *) return 1 ;;
  esac
}

overall=0
for cell in 0 1; do
  arm="$(cell_arm "$cell")"
  # [USER DECISION] Chris, 2026-09-14: rom lost two evaluations (55,050,240 to Warp CUDA
  # error 901 and 155,189,248 to a CUDA allocation failure), so its evaluation gap budget
  # is 2. Teacherbox keeps 1. Monitor and clip budgets stay at 1 for both cells.
  case "$cell" in
    0) eval_gap=1 ;;
    1) eval_gap=2 ;;
  esac
  run_name="box-arms-full-${arm}-tanhrate-${ARRAY_JOB}_${cell}_s${SEED}"
  container_dir="/workspace/logs/trudi/reverse/${TASK}/${run_name}"
  slurm_out="/workspace/slurm-logs/trudi-box-arms-250m-${ARRAY_JOB}_${cell}.out"
  echo "===== verify cell $cell ($arm): $container_dir with $slurm_out ====="
  if apptainer exec \
      --env VERIFY_ITERATIONS=477 \
      --env VERIFY_TARGET=250000000 \
      --env VERIFY_EVAL_COUNT=50 \
      --env VERIFY_MONITOR_COUNT=25 \
      --env VERIFY_CLIP_COUNT=25 \
      --env VERIFY_EVAL_MAX_GAP="$eval_gap" \
      --env VERIFY_MONITOR_MAX_GAP=1 \
      --env VERIFY_CLIP_MAX_GAP=1 \
      --env VERIFY_COMPLETION_SOURCE=slurm-out \
      --env VERIFY_SLURM_OUT="$slurm_out" \
      --bind "$REPO:/workspace" \
      --bind "$LOGS:/workspace/logs" \
      --pwd /workspace \
      "$SIF" \
      python /workspace/containers/kit-trudi-verify-100m.py "$container_dir"; then
    echo "===== cell $cell ($arm): PASS ====="
  else
    echo "===== cell $cell ($arm): FAIL =====" >&2
    overall=1
  fi
done

if [ "$overall" -eq 0 ]; then
  echo "===== both W-0i cells PASS ====="
else
  echo "===== at least one W-0i cell FAILED verification =====" >&2
fi
exit "$overall"
