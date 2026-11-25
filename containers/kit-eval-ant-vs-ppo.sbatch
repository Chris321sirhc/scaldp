#!/bin/bash
# Offline grid evaluation for the preregistered TruDi-vs-PPO Ant-Flat campaign
# (docs/reports/2026-09-19-ant-vs-ppo/prereg.md). One job evaluates ONE run's ten grid
# checkpoints through scripts/eval_ppo_reference.py -- the same shared protocol
# for every arm by construction. ARM=am adds the A3 action-matching student
# (hub node H-E8-A3) on the same protocol and grid.
#
#   ARM=ppo   SEED=1000 \
#   CKPT_DIR=/workspace/logs/rsl_rl/ant/<stamp>_ppo-ant-flat-nonoise-s1000-job<id> \
#   OUT_DIR=/workspace/logs/ant-vs-ppo-2026-09-19/eval \
#   sbatch -p gpu_h100_short -t 00:30:00 containers/kit-eval-ant-vs-ppo.sbatch
#
# Env contract (submit shell passthrough, NEVER --export):
#   ARM       ppo | trudi | am. ppo points 1-9 use model_<100k>.pt, point 10
#             uses model_999.pt (1000 updates = 131,072,000 exactly; rsl_rl
#             names a checkpoint by the just-finished 0-based iteration). trudi
#             and am points 1-10 use model_<13,107,200 x point>.pt. am loads
#             through configs/eval_ant_flat_action_matching.yaml.
#   SEED      the run's training seed, recorded in every JSON.
#   CKPT_DIR  container path of the run dir (under the $LOGS bind).
#   OUT_DIR   container path the JSONs are written to.
# Grid: every multiple of 13,107,200 transitions, 10 points, per the prereg.
#
# NEVER add --export to this submit (the site's user-env retrieval requeue-holds
# any job carrying one).

#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --job-name=ant-vs-ppo-eval
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --error=slurm-logs/%x-%j.out

set -euo pipefail

case "${ARM:-}" in
  ppo|trudi|am) : ;;
  *) echo "kit-eval-ant-vs-ppo: set ARM=ppo, ARM=trudi or ARM=am (got '${ARM:-}')" >&2; exit 1 ;;
esac
SEED="${SEED:?set SEED=<training seed>}"
CKPT_DIR="${CKPT_DIR:?set CKPT_DIR=<container path of the run dir>}"
OUT_DIR="${OUT_DIR:?set OUT_DIR=<container path for the JSONs>}"

. "$HOME/scaldp-ant/containers/ant-flat-submit.env"
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks src.envs trudi.runs.runner trudi.envs.mjlab trudi.runs.telemetry

# No host-side mkdir of container paths: OUT_DIR lives under the $LOGS bind and
# eval_ppo_reference.py creates the JSON's parent directory itself, after the
# rollout, before writing.

apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  --env WANDB_MODE=disabled \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
  --pwd /workspace \
  "$SIF" \
  bash -ceu 'arm="$1"; seed="$2"; ckpt_dir="$3"; out_dir="$4"
    grid_step=13107200
    failed=0
    eval_one() {
      point="$1"; ckpt="$2"; transitions="$3"
      out="$out_dir/${arm}-s${seed}-p${point}.json"
      echo "===== eval arm=$arm seed=$seed point=$point ckpt=$ckpt transitions=$transitions ====="
      if python scripts/eval_ppo_reference.py ant_flat \
          --task Ant-Flat --episodes 100 --device cuda:0 \
          --no-fix-evaluation-terrain --no-twist-metrics \
          --transitions "$transitions" --output "$out" \
          $( [ "$arm" = trudi ] && echo --arm trudi --contract configs/eval_ant_flat_vs_ppo.yaml --training-seed "$seed" ) \
          $( [ "$arm" = am ] && echo --arm am --contract configs/eval_ant_flat_action_matching.yaml --training-seed "$seed" ) \
          --checkpoint "$ckpt"; then
        echo "===== eval point=$point OK ====="
      else
        echo "===== eval point=$point FAILED =====" >&2
        failed=1
      fi
    }
    if [ "$arm" = ppo ]; then
      for point in 1 2 3 4 5 6 7 8 9; do
        it=$(( 100 * point ))
        eval_one "$point" "$ckpt_dir/model_${it}.pt" $(( grid_step * point ))
      done
      eval_one 10 "$ckpt_dir/model_999.pt" 131072000
    else
      for point in 1 2 3 4 5 6 7 8 9 10; do
        eval_one "$point" "$ckpt_dir/model_$(( grid_step * point )).pt" $(( grid_step * point ))
      done
    fi
    exit $failed
  ' wrapper "$ARM" "$SEED" "$CKPT_DIR" "$OUT_DIR"
status=$?
echo "===== ant-vs-ppo-eval arm=$ARM seed=$SEED exit=$status ====="
exit "$status"
