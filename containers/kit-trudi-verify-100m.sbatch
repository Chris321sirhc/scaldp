#!/bin/bash
# Verify-only re-check for the fixed 100M Base TruDi identity campaign run dirs.
#
# The campaign launcher (kit-trudi-base100m-identity.sbatch) fails a cell when the
# completion verifier rejects its run dir. When the verifier itself is wrong — as for
# array 6756957, whose four cells trained to 100,139,008 transitions and then tripped a
# schema-drifted transitions check — this job re-runs the corrected verifier against the
# PRESERVED run dirs without retraining. It writes nothing inside the run dirs.
#
# Default target is array 6756957; override at submit for a later array:
#   VERIFY_ARRAY_JOB=<jobid> sbatch containers/kit-trudi-verify-100m.sbatch
# The verifier is containers/kit-trudi-verify-100m.py — the same file the campaign
# launcher calls, so the two can never drift apart.

#SBATCH --partition=dev_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --job-name=trudi-verify-100m
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail

REPO="${REPO:-$HOME/scaldp}"
# shellcheck source=/dev/null
source "$REPO/containers/kit-env.sh"

ARRAY_JOB="${VERIFY_ARRAY_JOB:-6756957}"
SEED=0

# Closed mapping, mirrors kit-trudi-base100m-identity.sbatch. No default task.
cell_task() {
  case "$1" in
    0) echo "Unitree-G1-Stairs stairs" ;;
    1) echo "Unitree-G1-Slopes slopes" ;;
    2) echo "Unitree-G1-RandomRough rough" ;;
    3) echo "Unitree-G1-Waves waves" ;;
    *) return 1 ;;
  esac
}

overall=0
for cell in 0 1 2 3; do
  read -r TASK TERRAIN <<< "$(cell_task "$cell")"
  host_dir="$LOGS/trudi/reverse/${TASK}/base100m-identity-${TERRAIN}-${ARRAY_JOB}_${cell}_s${SEED}"
  container_dir="/workspace/logs/trudi/reverse/${TASK}/base100m-identity-${TERRAIN}-${ARRAY_JOB}_${cell}_s${SEED}"
  echo "===== verify cell $cell ($TASK): $host_dir ====="
  if apptainer exec \
      --bind "$REPO:/workspace" \
      --bind "$LOGS:/workspace/logs" \
      --pwd /workspace \
      "$SIF" \
      python /workspace/containers/kit-trudi-verify-100m.py "$container_dir"; then
    echo "===== cell $cell ($TASK): PASS ====="
  else
    echo "===== cell $cell ($TASK): FAIL =====" >&2
    overall=1
  fi
done

if [ "$overall" -eq 0 ]; then
  echo "===== all four cells PASS ====="
else
  echo "===== at least one cell FAILED verification =====" >&2
fi
exit "$overall"
