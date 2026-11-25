#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
worktree="$(cd -- "$script_dir/.." && pwd -P)"
mode="${1:---dry-run}"; shift || true
arm="" root="" count="" evidence=""
while (($#)); do case "$1" in
  --arm) arm="${2:?}"; shift 2;; --root) root="${2:?}"; shift 2;;
  --env-count) count="${2:?}"; shift 2;; --evidence) evidence="${2:?}"; shift 2;;
  *) echo "unknown argument: $1" >&2; exit 2;; esac; done
if [[ "$mode" == check ]]; then
  [[ "$arm" =~ ^[bcd]$ ]] || { echo "check requires --arm b|c|d" >&2; exit 2; }
  [[ "$evidence" == /* && -d "$evidence" ]] || { echo "check requires an existing absolute --evidence directory" >&2; exit 2; }
  [[ -f "$worktree/scripts/check_go2_depth_smoke.py" && -f "$worktree/src/scaldp/tooling/check_go2_depth_smoke.py" ]] || { echo "CW-38A checker is not installed" >&2; exit 2; }
  artifacts="${GO2_DEPTH_ARTIFACTS:-$(dirname -- "$worktree")/scaldp/artifacts}"
  [[ -d "$artifacts" ]] || { echo "main artifacts directory missing: $artifacts" >&2; exit 2; }
  evidence="$(cd -- "$evidence" && pwd -P)"
  exec podman run --rm -v "$worktree:/workspace:ro" -v "$evidence:/evidence:ro" \
    -v "$artifacts:/workspace/artifacts:ro" -w /tmp \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
    -e WANDB_MODE=offline localhost/unitree-rl-mjlab-cu126 python -c \
    'import json,sys; from scripts.check_go2_depth_smoke import check; arm, root = sys.argv[1:]; result=check(arm, root); print(json.dumps(result["readout"],sort_keys=True)); print(f"DEPTH ARTIFACTS {arm} OK")' "$arm" /evidence
fi
[[ "$mode" == --dry-run || "$mode" == --submit ]] || { echo "usage: $0 [--dry-run|--submit] --arm b|c|d --root ABS --env-count 4096" >&2; exit 2; }
[[ "$arm" =~ ^[bcd]$ && "$root" == /* && -d "$root" && "$(basename "$root")" == scaldp-go2-depth && "$count" == 4096 ]] || {
  echo "require --arm b|c|d, dedicated absolute scaldp-go2-depth --root, and probe-selected --env-count 4096" >&2; exit 2; }
export GO2_DEPTH_ARM="$arm" NUM_ENVS="$count" REPO="$root"
export SIF=/KIT_WORKSPACE/work9/workspace/KIT_WORKSPACE/-scaldp/unitree-rl-mjlab.sif
sbatch_cmd=(sbatch --partition=gpu_h100_short --time=00:30:00 --exclude=uc3n082,uc3n088
  --nodes=1 --gres=gpu:1 --cpus-per-task=24 --chdir="$root"
  "$root/containers/kit-go2-depth-smoke.sbatch")
if [[ "$mode" == --dry-run ]]; then
  case "$arm" in
    b) rollout=24; updates=50; transitions=4915200; run_name=go2.g1cmd.smoke.ppo-mixed-uniformnoise-s0-job999999-0; run_dir=/workspace/unitree_rl_mjlab/logs/rsl_rl/go2_depth_velocity/$run_name; checkpoint=$run_dir/model_49.pt; train=(python /workspace/unitree_rl_mjlab/scripts/train.py Unitree-Go2-Rough-G1Cmd-Depth --env.scene.num-envs=4096 --agent.num_steps_per_env=24 --agent.max_iterations=50 --agent.save_interval=49 --agent.seed=0 --agent.run_name=$run_name --agent.logger=wandb --video True --video-interval=50000000); policy=depth-ppo;;
    c) rollout=24; updates=50; transitions=4915200; run_name=go2.g1cmd.smoke.dagger-mixed-uniformnoise-s0-job999999-0; run_dir=/workspace/logs/herdr-scratch/go2-depth/smokes/c/$run_name; checkpoint=$run_dir/model_final.pt; train=(python /workspace/scripts/train_go2_depth_dagger.py --config /workspace/configs/trudi/candidate_a_go2_depth_smoke.yaml --num-envs 4096 --updates 50 --seed 0 --output $run_dir); policy=depth-dagger;;
    d) rollout=128; updates=9; transitions=4718592; run_name=go2.g1cmd.smoke.trudi-base-mixed-uniformnoise-s0-job999999-0; run_dir=/workspace/logs/herdr-scratch/go2-depth/smokes/d/$run_name; checkpoint=$run_dir/model_final.pt; train=(python /workspace/scripts/train_trudi_mjlab.py Unitree-Go2-Rough-G1Cmd-Depth --config /workspace/configs/trudi/candidate_a_go2_depth_smoke.yaml --num-envs 4096 --max-iterations 9 --seed 0 --run-dir $run_dir --run-name $run_name --wandb); policy=depth-trudi;;
  esac
  evaluation=(python /workspace/scripts/eval_routed_stratified.py Unitree-Go2-Rough-G1Cmd-Depth --policy "$policy" --checkpoint "$checkpoint" --protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt --episodes 20 --rows 0 3 6 9 --output "/workspace/logs/herdr-scratch/go2-depth/smokes/$arm/diagnostic.json")
  echo "Robot=Unitree-Go2 task=Unitree-Go2-Rough-G1Cmd-Depth diagnostic=incomplete (20 episodes/row; full protocol uses 200)"
  echo "BUDGET seed=0 envs=4096 rollout_steps=$rollout updates=$updates transitions=$transitions"
  echo "PINNED_SIF=/KIT_WORKSPACE/work9/workspace/KIT_WORKSPACE/-scaldp/unitree-rl-mjlab.sif"
  echo "WITNESS depth_smoke_flag=SCALDP_DEPTH_SMOKE_WITNESSES:1 gpu_memory_scope=training_command units=MiB interval_seconds=1 sampler=nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i \$CUDA_VISIBLE_DEVICES -l 1"
  echo "SBATCH partition=gpu_h100_short time=00:30:00 gres=gpu:1 cpus=24 exclude=uc3n082,uc3n088"
  printf 'RUN_IDENTITY name=%s run_dir=%s checkpoint=%s\n' "$run_name" "$run_dir" "$checkpoint"
  printf 'DRY RUN train:'; printf ' %q' "${train[@]}"; printf '\nDRY RUN eval:'; printf ' %q' "${evaluation[@]}"; printf '\nDRY RUN sbatch:'; printf ' %q' "${sbatch_cmd[@]}"; printf '\n'
  exit 0
fi
mkdir -p "$root/logs/herdr-scratch/go2-depth/slurm"
cd "$root"
exec "${sbatch_cmd[@]}"
