#!/usr/bin/env bash
# One Go2 depth learning smoke cell; recipe submits one arm only.
#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --exclude=uc3n082,uc3n088
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=logs/herdr-scratch/go2-depth/slurm/%x-%j.out
#SBATCH --error=logs/herdr-scratch/go2-depth/slurm/%x-%j.out
set -euo pipefail
TASK=Unitree-Go2-Rough-G1Cmd-Depth
REPO="${REPO:?pass --root}"; SIF="${SIF:?pinned SIF missing}"
ARM="${GO2_DEPTH_ARM:?pass --arm}"; N="${NUM_ENVS:?pass --env-count}"
[[ "$ARM" =~ ^[bcd]$ && "$N" == 4096 && "$REPO" == /* ]] || exit 2
export REPO SIF WANDB_MODE=offline RUN_PURPOSE=smoke RUN_TERRAIN=mixed RUN_MODE=uniformnoise RUN_PROFILE=go2-depth SEED=0
unset WANDB_TAGS RUN_GROUP RUN_KIND
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks trudi.trainers.depth_dagger trudi.runs.runner
[[ "${SCALDP_COMMIT:-}" =~ ^[0-9a-f]{40}$ ]] || { echo "missing full .scaldp-commit stamp" >&2; exit 2; }
case "$ARM" in b) ENTRY=train.py; RUN_ALGO=ppo;; c) ENTRY=train_go2_depth_dagger.py; RUN_ALGO=dagger;; d) ENTRY=train_trudi_mjlab.py; RUN_ALGO=trudi-base;; esac
export RUN_ALGO RUN_UID="job${SLURM_JOB_ID}-0" SCALDP_WORKING_COMMIT="${SCALDP_COMMIT:-unavailable}"
kit_log_args "$ENTRY"
RUN_NAME="$(kit_run_name "$TASK")"; OUT="$LOGS/herdr-scratch/go2-depth/smokes/$ARM"; mkdir -p "$OUT"
export RUN_SITE=kit
kit_export_wandb_fields "$TASK"
WANDB_TAGS+=",observation:depth,actor-scan:none,depth-pixel-noise:none"; export WANDB_TAGS
IMAGE_HASH="$(sha256sum "$SIF" | cut -d' ' -f1)"
[[ "$IMAGE_HASH" == 997ca0a6590765d316b5062fd423389a987f9fc1d4f2d40394e3edf5d9e33e7e ]] || { echo "pinned SIF hash mismatch" >&2; exit 2; }
PROTOCOL_HASH="$(sha256sum "$REPO/artifacts/kit-eval-protocol/model_144179200.pt" | cut -d' ' -f1)"
[[ "$PROTOCOL_HASH" == 21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce ]] || { echo "depth evaluation protocol hash mismatch" >&2; exit 2; }
TREE_HASH="$(find "$REPO/containers" "$REPO/configs" "$REPO/scripts" "$REPO/src" "$REPO/unitree_rl_mjlab" -type f ! -path '*/__pycache__/*' ! -path '*/.git/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
sha256sum "$SIF" "$REPO/.scaldp-commit" "$REPO/configs/trudi/candidate_a_go2_depth_smoke.yaml" "$REPO/configs/go2_teachers/artifacts.json" "$REPO/artifacts/kit-eval-protocol/model_144179200.pt" "$REPO"/artifacts/go2_teachers/*/*.pt > "$OUT/input-hashes.sha256"
CONFIG_HASH=native; [[ "$ARM" != d ]] || CONFIG_HASH="$(sha256sum "$REPO/configs/trudi/candidate_a_go2_depth_smoke.yaml" | cut -d' ' -f1)"
printf 'robot=Unitree Go2 task=%s arm=%s seed=0 envs=4096 rollout=%s updates=%s transitions=%s dtype=fp32\ncamera=1x58x87 mount=robot/base_link:[0.350,0,0.100] quat=[0.6472,0.2848,-0.2848,-0.6472] fovy=58 latency=7\nimage=%s image_sha256=%s\ncode_commit=%s code_and_diff_tree_sha256=%s\nwandb_mode=offline wandb_reason=depth run-name token pending Chris\nidentity=%s group=%s job_type=%s tags=%s\nconfig_overlay_sha256=%s protocol_sha256=%s\nrender_rate_s_per_step=0.546 projected_collection_minutes=%s\ndiagnostic=incomplete rows:0,3,6,9 episodes_per_row:20 (full protocol:200)\npartition=gpu_h100_short wall=00:30:00 exclude=uc3n082,uc3n088\n' "$TASK" "$ARM" "$([[ $ARM == d ]] && echo 128 || echo 24)" "$([[ $ARM == d ]] && echo 9 || echo 50)" "$([[ $ARM == d ]] && echo 4718592 || echo 4915200)" "$SIF" "$IMAGE_HASH" "$SCALDP_WORKING_COMMIT" "$TREE_HASH" "$RUN_NAME" "$WANDB_RUN_GROUP" "$WANDB_JOB_TYPE" "$WANDB_TAGS" "$CONFIG_HASH" "$PROTOCOL_HASH" "$([[ $ARM == d ]] && echo 10.5 || echo 11)" > "$OUT/launch.txt"
depth_env=(--env MUJOCO_GL=egl --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab --env SCALDP_DEPTH_SMOKE_WITNESSES=1 --env RUN_UID="$RUN_UID" --env SCALDP_COMMIT="$SCALDP_COMMIT" --env SCALDP_WORKING_COMMIT="$SCALDP_WORKING_COMMIT" --env RUN_ALGO="$RUN_ALGO" --env RUN_PROFILE=go2-depth --env RUN_PURPOSE=smoke)
depth_env+=(--env WANDB_RUN_GROUP="$WANDB_RUN_GROUP" --env WANDB_JOB_TYPE="$WANDB_JOB_TYPE" --env WANDB_TAGS="$WANDB_TAGS" --env RUN_SITE=kit --env SCALDP_WANDB_OFFLINE_REASON='depth run-name token pending Chris')
workdir=/workspace; [[ "$ARM" == b ]] && workdir=/workspace/unitree_rl_mjlab
wandb_env=()
for ((i=0; i<${#KIT_WANDB_ENV[@]}; i+=2)); do
  [[ "${KIT_WANDB_ENV[i+1]}" == WANDB_MODE=* ]] || wandb_env+=("${KIT_WANDB_ENV[i]}" "${KIT_WANDB_ENV[i+1]}")
done
wandb_env+=(--env WANDB_MODE=offline)
exec_args=(exec --nv "${depth_env[@]}" "${wandb_env[@]}" --bind "$REPO:/workspace" --bind "$LOGS:/workspace/logs" --bind "$LOGS:/workspace/unitree_rl_mjlab/logs" ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} --pwd "$workdir" "$SIF")
container_wandb_mode="$(apptainer "${exec_args[@]}" python -c 'import os; print(os.environ.get("WANDB_MODE", ""))')"
printf 'container_wandb_mode=%s\n' "$container_wandb_mode" >> "$OUT/launch.txt"
[[ "$container_wandb_mode" == offline ]] || { echo "container WANDB_MODE must be offline, got: $container_wandb_mode" >&2; exit 2; }
OUT_CONTAINER="/workspace/logs/herdr-scratch/go2-depth/smokes/$ARM"
case "$ARM" in
  b) native_run_host="$LOGS/rsl_rl/go2_depth_velocity/$RUN_NAME"; native_run="/workspace/unitree_rl_mjlab/logs/rsl_rl/go2_depth_velocity/$RUN_NAME"; checkpoint="/workspace/logs/herdr-scratch/go2-depth/smokes/b/run/model_49.pt"; wandb_root=/workspace/logs/wandb; train_cmd=(apptainer "${exec_args[@]}" python /workspace/unitree_rl_mjlab/scripts/train.py "$TASK" --env.scene.num-envs=4096 --agent.num_steps_per_env=24 --agent.max_iterations=50 --agent.save_interval=49 --agent.seed=0 --agent.run_name="$RUN_NAME" "${KIT_LOG_ARGS[@]}"); policy=depth-ppo;;
  c) native_run_host="$OUT/$RUN_NAME"; native_run="/workspace/logs/herdr-scratch/go2-depth/smokes/c/$RUN_NAME"; checkpoint="/workspace/logs/herdr-scratch/go2-depth/smokes/c/run/model_final.pt"; train_cmd=(apptainer "${exec_args[@]}" python /workspace/scripts/train_go2_depth_dagger.py --config /workspace/configs/trudi/candidate_a_go2_depth_smoke.yaml --num-envs 4096 --updates 50 --seed 0 --output "/workspace/logs/herdr-scratch/go2-depth/smokes/c/$RUN_NAME"); policy=depth-dagger;;
  d) native_run_host="$OUT/$RUN_NAME"; native_run="/workspace/logs/herdr-scratch/go2-depth/smokes/d/$RUN_NAME"; checkpoint="/workspace/logs/herdr-scratch/go2-depth/smokes/d/run/model_final.pt"; wandb_root=/workspace/logs/wandb; train_cmd=(apptainer "${exec_args[@]}" python /workspace/scripts/train_trudi_mjlab.py "$TASK" --config /workspace/configs/trudi/candidate_a_go2_depth_smoke.yaml --num-envs 4096 --max-iterations 9 --seed 0 --run-dir "/workspace/logs/herdr-scratch/go2-depth/smokes/d/$RUN_NAME" --run-name "$RUN_NAME" "${KIT_LOG_ARGS[@]}"); policy=depth-trudi;;
esac
printf 'original_run_host=%s\noriginal_run_container=%s\nstaged_output_host=%s\nstaged_output_container=%s\n' "$native_run_host" "$native_run" "$OUT" "$OUT_CONTAINER" >> "$OUT/launch.txt"
log_command() { { printf '%s=' "$1"; shift; printf '%q ' "$@"; printf '\n'; } >> "$OUT/launch.txt"; }
log_command train "${train_cmd[@]}"
gpu_memory_file="$OUT/gpu-memory.csv"; gpu_sampler_stderr="$OUT/gpu-memory.stderr"; gpu_selector="${CUDA_VISIBLE_DEVICES:-}"
[[ -n "$gpu_selector" && "$gpu_selector" != *,* && ! -e "$gpu_memory_file" ]] || { echo "require one visible GPU and a fresh gpu-memory.csv path" >&2; exit 2; }
: > "$gpu_sampler_stderr"
gpu_sampler=(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_selector" -l 1)
printf 'depth_smoke_witnesses=1\ngpu_memory_selector=%s\ngpu_memory_units=MiB\ngpu_memory_interval_seconds=1\ngpu_memory_scope=training_command\n' "$gpu_selector" >> "$OUT/launch.txt"
log_command gpu_memory_sampler "${gpu_sampler[@]}"
gpu_sampler_pid=""
training_pid=""
stop_gpu_sampler() {
  local running=1 sampler_status=0
  kill -0 "$gpu_sampler_pid" 2>/dev/null || running=0
  if (( running )); then kill "$gpu_sampler_pid" 2>/dev/null || true; fi
  wait "$gpu_sampler_pid" || sampler_status=$?
  gpu_sampler_pid=""
  printf 'gpu_memory_end_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/launch.txt"
  if (( !running || (sampler_status != 0 && sampler_status != 143) )) || [[ ! -s "$gpu_memory_file" ]]; then
    echo "GPU memory sampler failed: running=$running status=$sampler_status trace_bytes=$(wc -c < "$gpu_memory_file")" >&2; return 1
  fi
}
cleanup_gpu_sampler() {
  local exit_status=$?
  trap - EXIT INT TERM
  if [[ -n "$training_pid" ]]; then kill "$training_pid" 2>/dev/null || true; wait "$training_pid" 2>/dev/null || true; training_pid=""; fi
  if [[ -n "$gpu_sampler_pid" ]]; then stop_gpu_sampler || exit_status=1; fi
  exit "$exit_status"
}
trap cleanup_gpu_sampler EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'gpu_memory_start_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/launch.txt"
"${gpu_sampler[@]}" > "$gpu_memory_file" 2> "$gpu_sampler_stderr" & gpu_sampler_pid=$!
sleep 3
if ! jobs -pr | grep -Fxq "$gpu_sampler_pid" || [[ ! -s "$gpu_memory_file" ]]; then
  echo "GPU memory sampler failed startup; refusing to start training" >&2
  if [[ -s "$gpu_sampler_stderr" ]]; then cat "$gpu_sampler_stderr" >&2; else echo "sampler stderr was empty" >&2; fi
  kill "$gpu_sampler_pid" 2>/dev/null || true; wait "$gpu_sampler_pid" 2>/dev/null || true; gpu_sampler_pid=""
  printf 'gpu_memory_end_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/launch.txt"
  trap - EXIT INT TERM
  exit 2
fi
train_status=0; "${train_cmd[@]}" & training_pid=$!
if wait "$training_pid"; then train_status=0; else train_status=$?; fi
training_pid=""
stop_gpu_sampler || { trap - EXIT INT TERM; exit 1; }
trap - EXIT INT TERM
printf 'train_exit_code=%s\n' "$train_status" >> "$OUT/launch.txt"
(( train_status == 0 )) || exit "$train_status"
stage_cmd=(apptainer "${exec_args[@]}" python /workspace/scripts/go2_depth_smoke_evidence.py stage "$ARM" "$native_run" "$OUT_CONTAINER")
[[ -z "${wandb_root:-}" ]] || stage_cmd+=(--wandb-root "$wandb_root")
log_command stage "${stage_cmd[@]}"; stage_result="$("${stage_cmd[@]}")"; printf 'stage_result=%s\n' "$stage_result" >> "$OUT/launch.txt"
stage_checkpoint="$(apptainer "${exec_args[@]}" python -c 'import json,sys; print(json.load(sys.stdin)["checkpoint"])' <<< "$stage_result")"; stage_sha="$(apptainer "${exec_args[@]}" python -c 'import json,sys; print(json.load(sys.stdin)["checkpoint_sha256"])' <<< "$stage_result")"
[[ "$stage_checkpoint" == "$checkpoint" ]] || { echo "staged checkpoint path mismatch" >&2; exit 2; }
eval_cmd=(apptainer "${exec_args[@]}" python /workspace/scripts/eval_routed_stratified.py "$TASK" --policy "$policy" --checkpoint "$checkpoint" --protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt --episodes 20 --rows 0 3 6 9 --output "/workspace/logs/herdr-scratch/go2-depth/smokes/$ARM/diagnostic.json")
log_command eval "${eval_cmd[@]}"; "${eval_cmd[@]}"; printf 'diagnostic_exit_code=0\n' >> "$OUT/launch.txt"
if [[ "$ARM" == c ]]; then preview_cmd=(apptainer "${exec_args[@]}" python /workspace/scripts/go2_depth_smoke_evidence.py verify-c c "$OUT_CONTAINER/run"); else preview_cmd=(apptainer "${exec_args[@]}" python /workspace/scripts/render_go2_depth_smoke_preview.py --arm "$ARM" --checkpoint "$checkpoint" --sha256 "$stage_sha" --config /workspace/configs/trudi/candidate_a_go2_depth_smoke.yaml --protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt --output "/workspace/logs/herdr-scratch/go2-depth/smokes/$ARM/final-smoke.mp4"); fi
log_command preview "${preview_cmd[@]}"; "${preview_cmd[@]}"; printf 'preview_exit_code=0\n' >> "$OUT/launch.txt"
receipt_cmd=(apptainer "${exec_args[@]}" python /workspace/scripts/go2_depth_smoke_evidence.py receipt "$ARM" "$OUT_CONTAINER")
log_command receipt "${receipt_cmd[@]}"; "${receipt_cmd[@]}"
