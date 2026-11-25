#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --partition=gpu_a100_short
#SBATCH --time=00:30:00
#SBATCH --account=ka
#SBATCH --array=0-15
#SBATCH --job-name=go2.g1cmd.probe-expert-learning-curve
#SBATCH --output=/HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement/slurm-logs/learning-curve-%A_%a.out
#SBATCH --error=/HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement/slurm-logs/learning-curve-%A_%a.out
set -euo pipefail
export REPO=/HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement
export WANDB_MODE=disabled
export CAMPAIGN=2026-10-03-go2-expert-learning-curve
source /HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement/containers/kit-launch-common.sh
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner
export MPLCONFIGDIR="${TMPDIR}/ct-matplotlib"
echo "Robot: Go2; task: Unitree-Go2-Rough-G1Cmd; package 3 cell ${SLURM_ARRAY_TASK_ID}"
apptainer exec --nv --env MUJOCO_GL=egl --env PYTHONFAULTHANDLER=1 \
 --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
 --bind "$REPO:/workspace" --bind "$LOGS:/workspace/logs" \
 --bind "$CACHE:${HOME}/.cache" "${KIT_TMP_BIND[@]}" \
 --pwd /workspace "$SIF" \
 python -u /workspace/scripts/eval_expert_learning_curve.py \
 --manifest /workspace/configs/expert-learning-curve-manifest.json \
 --cell "$SLURM_ARRAY_TASK_ID" \
 --protocol-checkpoint /workspace/logs/2026-09-30-candidate-a-go2-mixed-rerun/go2.g1cmd.ablation-kd0.trudi-base-mixed-uniformnoise-s0-job7382074-3/model_144179200.pt \
 --output /workspace/logs/herdr-scratch/expert-disagreement/package-3/records
