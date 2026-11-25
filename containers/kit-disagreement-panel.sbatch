#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --partition=gpu_h100_short
#SBATCH --time=00:30:00
#SBATCH --account=ka
#SBATCH --job-name=go2.g1cmd.eval-disagreement-probe
#SBATCH --output=slurm-logs/disagreement-panel-%j.out
#SBATCH --error=slurm-logs/disagreement-panel-%j.out
set -euo pipefail
# Explicit pinned smoke/final declarations, visible INSIDE /workspace.
if [ "${DISAGREEMENT_H1A_SMOKE:-0}" != 1 ]; then
: "${DISAGREEMENT_SPEC:?set container-visible managed spec path}"
: "${DISAGREEMENT_BOX:?set container-visible action-box JSON path}"
: "${DISAGREEMENT_ORACLE:?set oracle policy id in spec}"
: "${DISAGREEMENT_CONDITION:?set mixed suite condition id}"
: "${DISAGREEMENT_PANEL_ID:?set immutable panel identity}"
fi
export REPO="${REPO:-$HOME/scaldp}"
export WANDB_MODE=disabled
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks scaldp.eval.diagnostics.collect_disagreement
export MPLCONFIGDIR="${TMPDIR:-/tmp}/disagreement-matplotlib"
if [ "${DISAGREEMENT_H1A_SMOKE:-0}" = 1 ]; then
  apptainer exec --nv --env MUJOCO_GL=egl --env PYTHONFAULTHANDLER=1 \
    --env PYTHONPATH=/workspace/src:/workspace/unitree_rl_mjlab \
    --env MPLCONFIGDIR="$MPLCONFIGDIR" --env WANDB_MODE=disabled \
    --bind "$REPO:/workspace" --bind "$LOGS:/workspace/logs" \
    --bind "$CACHE:${HOME}/.cache" "${KIT_TMP_BIND[@]}" \
    --pwd /workspace "$SIF" \
    python -u scripts/probes/smoke_disagreement_h1a.py \
      --output "${DISAGREEMENT_OUTPUT:-/workspace/logs/disagreement-h1a-${SLURM_JOB_ID}}"
  exit
fi
args=(--spec "$DISAGREEMENT_SPEC" --box "$DISAGREEMENT_BOX"
      --oracle "$DISAGREEMENT_ORACLE" --condition "$DISAGREEMENT_CONDITION"
      --panel-id "$DISAGREEMENT_PANEL_ID"
      --teacher-manifest "${DISAGREEMENT_TEACHER_MANIFEST:-/workspace/configs/go2_teachers/fwdscan/artifacts.json}"
      --output "${DISAGREEMENT_OUTPUT:-/workspace/logs/disagreement-panel-${SLURM_JOB_ID}}"
      --device cuda:0)
if [ -n "${DISAGREEMENT_STUDENT:-}" ]; then
  : "${DISAGREEMENT_CELL_ID:?student requires cell identity}"
  : "${DISAGREEMENT_SEED:?student requires training seed}"
  args+=(--student "$DISAGREEMENT_STUDENT" --cell-id "$DISAGREEMENT_CELL_ID" --seed "$DISAGREEMENT_SEED")
fi
if [ "${DISAGREEMENT_CONSTRUCT_ONLY:-0}" = 1 ]; then
  args+=(--construct-only)
fi
echo 'Robot: Go2; task: Unitree-Go2-Rough-G1Cmd-FwdScan (388-value scan), or Unitree-Go2-Rough-G1Cmd-Depth (student); versioned disagreement diagnostic'
apptainer exec --nv --env MUJOCO_GL=egl --env PYTHONFAULTHANDLER=1 \
  --env PYTHONPATH=/workspace/src:/workspace/unitree_rl_mjlab \
  --env MPLCONFIGDIR="$MPLCONFIGDIR" --env WANDB_MODE=disabled \
  --bind "$REPO:/workspace" --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" "${KIT_TMP_BIND[@]}" \
  --pwd /workspace "$SIF" \
  python -u /workspace/scripts/collect_expert_disagreement.py "${args[@]}"
