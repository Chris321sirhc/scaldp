#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --partition=gpu_a100_short
#SBATCH --time=00:30:00
#SBATCH --account=ka
#SBATCH --array=0-3
#SBATCH --job-name=go2.g1cmd.probe-expert-cross-family
#SBATCH --output=/HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement/slurm-logs/cross-family-%A_%a.out
#SBATCH --error=/HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement/slurm-logs/cross-family-%A_%a.out
set -euo pipefail
export REPO=/HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement
export WANDB_MODE=disabled
export CAMPAIGN=2026-10-03-go2-expert-cross-family
families=(stairs slopes rough waves)
family="${families[${SLURM_ARRAY_TASK_ID}]}"
source /HOME_PLACEHOLDER/ka_anthropomatik/KIT_USER_PLACEHOLDER/scaldp-expert-disagreement/containers/kit-launch-common.sh
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner
export MPLCONFIGDIR="${TMPDIR}/ct-matplotlib"
echo "Robot: Go2; task: Unitree-Go2-Rough-G1Cmd; fixed expert: $family; package 2"
protocol="$LOGS/2026-09-30-candidate-a-go2-mixed-rerun/go2.g1cmd.ablation-kd0.trudi-base-mixed-uniformnoise-s0-job7382074-3/model_144179200.pt"
expected=21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce
actual="$(sha256sum "$protocol")"
[[ "${actual%% *}" == "$expected" ]] || { echo 'protocol SHA mismatch' >&2; exit 2; }
apptainer exec --nv --env MUJOCO_GL=egl --env PYTHONFAULTHANDLER=1 \
 --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
 --bind "$REPO:/workspace" --bind "$LOGS:/workspace/logs" \
 --bind "$CACHE:${HOME}/.cache" "${KIT_TMP_BIND[@]}" \
 --pwd /workspace "$SIF" \
 python -u /workspace/scripts/eval_routed_stratified.py Unitree-Go2-Rough-G1Cmd \
 --policy experts --fixed-expert "$family" --expert-action-mode unclipped \
 --protocol-checkpoint /workspace/logs/2026-09-30-candidate-a-go2-mixed-rerun/go2.g1cmd.ablation-kd0.trudi-base-mixed-uniformnoise-s0-job7382074-3/model_144179200.pt \
 --rows 0 3 6 9 --episodes 200 \
 --output "/workspace/logs/herdr-scratch/expert-disagreement/package-2/fixed-${family}.json"
