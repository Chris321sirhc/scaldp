#!/bin/bash
# First-run verification for bwUniCluster 3.0 — the executable form of the K7
# checklist in docs/current/deploy.md. Run INSIDE a GPU job, not on a login node:
#
#   sbatch --partition=dev_gpu_h100 --time=00:30:00 --gres=gpu:1 --nodes=1 \
#     --cpus-per-task=24 --job-name=kit-verify \
#     --output=slurm-logs/kit-verify-%j.out --error=slurm-logs/kit-verify-%j.out \
#     --wrap "\$HOME/scaldp/containers/kit-verify.sh"
#
# Checks, in order:
#   1. the .sif runs and sees the GPU (cuda True)
#   2. the lateral-command pin holds AT RUNTIME, in both curriculum modes
#
# (2) is the one that matters. A dropped `cfg.curriculum.pop("command_vel")`
# silently re-enabled lateral commands and invalidated a 50M-transition campaign;
# the fix is verified on the workstation, and this confirms it HERE rather than
# assuming it transfers. obs[7] must be flat 0.
#
# Side effect worth having: this warms the Warp JIT kernel cache in $CACHE, so
# the first real training job does not pay the compile cost.
set -euo pipefail

# Shared host-layout guard, site setup, and in-image import preflight.
source "$(dirname "${BASH_SOURCE[0]}")/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks

TASK="${TASK:-Unitree-G1-Stairs-Noisy}"

# Slurm's node-local TMPDIR is not mounted by Apptainer — see kit-env.sh.
tmp_bind=()
[ -n "${KIT_TMPDIR:-}" ] && [ -d "$KIT_TMPDIR" ] && tmp_bind=(--bind "$KIT_TMPDIR")

echo "===== 1. image + GPU ====="
apptainer exec --nv \
  --bind "$REPO:/workspace" \
  --bind "$CACHE:${HOME}/.cache" \
  ${tmp_bind[@]+"${tmp_bind[@]}"} \
  --pwd /workspace \
  "$SIF" python -c "import torch; print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo
echo "===== 2. lateral-command pin on $TASK ====="
echo "PASS means obs[7] is flat 0 in BOTH curriculum modes."
apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  --bind "$REPO:/workspace" \
  --bind "$CACHE:${HOME}/.cache" \
  ${tmp_bind[@]+"${tmp_bind[@]}"} \
  --pwd /workspace \
  "$SIF" python -u scripts/probe_lateral_command.py --task "$TASK" --device cuda:0

echo
echo "===== verification complete ====="
