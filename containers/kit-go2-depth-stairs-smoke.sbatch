#!/usr/bin/env bash
# Depth stairs PPO smoke chain: full preflight, whole-chain GPU sampler, leg 1
# (managed native PPO target 25), a provenance-reverified leg 2 (`ppo 50`, witnesses
# explicitly disabled) into the same run name/W&B id, then schema-2 staging into a fresh
# SCALDP_OUTPUT package, stage-result verification, the 20-episode depth-ppo diagnostic, the
# arm-b stairs preview, the scratch evidence handoff with a Slurm log snapshot, the producer
# online.json copy (byte-identical, no overwrite), then the seal: the sampler stops and an
# explicit evidence_sealed marker lands before the exit-gated receipt/check invocation, so the
# receipt hashes only stable evidence and launch.txt stays the unhashed acceptance audit trail.
# Only the checker's completed local `check` emits PASS; W&B server publication and KIT
# release stay root gates.
# The TERM wait has no code-side timeout; it relies on the Slurm 60 s window.
#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=logs/herdr-scratch/go2-depth/slurm/%x-%j.out
#SBATCH --error=logs/herdr-scratch/go2-depth/slurm/%x-%j.out
set -euo pipefail
if (( $# )); then
  source "$3/containers/site-profile.sh"
  scaldp_job_load "$@"
else
  REPO="$(pwd -P)"; export REPO
fi
: "${SLURM_JOB_ID:?SLURM_JOB_ID missing}"
export RUN_SITE=kit RUN_ALGO=ppo RUN_PROFILE=go2-depth RUN_PURPOSE=smoke
source "$REPO/containers/kit-naming.sh"
RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"
export RUN_NAME SCALDP_UPDATES=50 SCALDP_DTYPE=float32
kit_export_wandb_fields "$TASK"
source "$REPO/containers/kit-go2-depth-stairs-common.sh"
if [[ -n "${SCALDP_SOURCE_COMMIT:-}${SCALDP_MJLAB_COMMIT:-}${SCALDP_INPUT_SHA256:-}" ]]; then
  kit_go2_depth_stairs_verify_provenance "$REPO" "${SCALDP_SOURCE_COMMIT:-}" "${SCALDP_MJLAB_COMMIT:-}" "${SCALDP_INPUT_SHA256:-}" || exit 2
fi
pins="$(kit_go2_depth_stairs_resolve_provenance "$REPO")" || exit 2
read -r SCALDP_SOURCE_COMMIT SCALDP_MJLAB_COMMIT SCALDP_INPUT_SHA256 <<< "$pins"
export SCALDP_SOURCE_COMMIT SCALDP_MJLAB_COMMIT SCALDP_INPUT_SHA256
source "$REPO/containers/kit-launch-common.sh"
kit_launch_init mjlab.tasks src.tasks
SCALDP_OUTPUT="${SCALDP_OUTPUT:-$REPO/logs/herdr-scratch/go2-depth/smokes/ppo/stairs/$RUN_NAME}"; export SCALDP_OUTPUT
for v in RUN_NAME WANDB_MODE WANDB_RUN_GROUP WANDB_JOB_TYPE WANDB_TAGS WANDB_PROJECT WANDB_ENTITY SEED NUM_ENVS SCALDP_UPDATES SCALDP_DTYPE SCALDP_SOURCE_COMMIT SCALDP_MJLAB_COMMIT SCALDP_INPUT_SHA256 SCALDP_OUTPUT; do [[ -n "${!v:-}" ]] || { echo "missing P18 export: $v" >&2; exit 2; }; done
[[ "$SEED" == 0 && "$NUM_ENVS" == 4096 && "$SCALDP_UPDATES" == 50 && "$SCALDP_DTYPE" == float32 ]] || { echo "identity mismatch: SEED=$SEED NUM_ENVS=$NUM_ENVS SCALDP_UPDATES=$SCALDP_UPDATES SCALDP_DTYPE=$SCALDP_DTYPE" >&2; exit 2; }
source "$REPO/containers/kit-go2-depth-stairs-common.sh"
kit_go2_depth_stairs_verify_provenance "$REPO" "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256"
for f in containers/kit/train.sbatch scripts/go2_depth_smoke_evidence.py src/scaldp/tooling/go2_depth_smoke_evidence.py scripts/eval_routed_stratified.py src/scaldp/training_eval/eval_routed_stratified.py scripts/render_go2_depth_smoke_preview.py src/scaldp/tooling/render_go2_depth_smoke_preview.py scripts/check_go2_depth_stairs_smoke.py src/scaldp/tooling/check_go2_depth_stairs_smoke.py artifacts/kit-eval-protocol/model_144179200.pt configs/trudi/candidate_a_go2_depth_smoke.yaml configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml; do
  [[ -f "$REPO/$f" ]] || { echo "downstream entrypoint absent: $f" >&2; exit 2; }
done
if [[ -e "$SCALDP_OUTPUT" ]]; then echo "refusing stale output: $SCALDP_OUTPUT" >&2; exit 2; fi
scratch="$REPO/logs/herdr-scratch/go2-depth/smokes/ppo/stairs/.attempt-$SLURM_JOB_ID"; if [[ -e "$scratch" ]]; then echo "refusing stale attempt scratch: $scratch" >&2; exit 2; fi; mkdir -p "$scratch"
[[ -z "${SLURM_GPUS_ON_NODE:-}" || "$SLURM_GPUS_ON_NODE" == 1 ]] && [[ -z "${SLURM_JOB_GPUS:-}" || ( "$SLURM_JOB_GPUS" != *,* && "$SLURM_JOB_GPUS" != *' '* ) ]] || { echo "Slurm GPU allocation must name exactly one device (SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset})" >&2; exit 2; }
# Slurm cgroup-local and physical indices can differ. Sample the visible UUID.
mapfile -t visible_gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null || true)
(( ${#visible_gpus[@]} == 1 )) || { echo "require exactly one visible GPU, got ${#visible_gpus[@]}" >&2; exit 2; }
gpu_selector="${visible_gpus[0]}"
[[ "$gpu_selector" =~ ^GPU-[0-9A-Fa-f-]+$ ]] || { echo "invalid visible GPU UUID: $gpu_selector" >&2; exit 2; }
launch="$scratch/launch.txt"; gpu_memory_file="$scratch/gpu-memory.csv"; gpu_sampler_stderr="$scratch/gpu-memory.stderr"; : > "$gpu_sampler_stderr"
{ printf 'robot=Unitree Go2 task=Unitree-Go2-Stairs-G1Cmd-Depth arm=b seed=0 envs=4096 rollout=24 updates=50 leg1_target=25 leg1_final=model_24.pt leg1_transitions=2457600 dtype=fp32\n'
  printf 'identity=%s group=%s job_type=%s tags=%s\n' "$RUN_NAME" "$WANDB_RUN_GROUP" "$WANDB_JOB_TYPE" "$WANDB_TAGS"
  printf 'slurm_job_id=%s\n' "$SLURM_JOB_ID"
  printf 'native_log_root=%s/rsl_rl/go2_depth_velocity/%s\nleg1_witnesses=1\ngpu_memory_selector=%s\ngpu_memory_units=MiB\ngpu_memory_interval_seconds=1\ngpu_memory_scope=whole_chain\n' "$LOGS" "$RUN_NAME" "$gpu_selector"; } > "$launch"
sha256sum "$SIF" "$REPO/artifacts/kit-eval-protocol/model_144179200.pt" "$REPO/configs/trudi/candidate_a_go2_depth_smoke.yaml" > "$scratch/input-hashes.sha256"
exec_args=(exec --nv --bind "$REPO:/workspace" --bind "$LOGS:/workspace/unitree_rl_mjlab/logs" --bind "$CACHE:$HOME/.cache" ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} --env "PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab" --pwd /workspace)
mode_probe=(apptainer "${exec_args[@]}" --env "WANDB_MODE=$WANDB_MODE" "$SIF" python -c 'import os; print(os.environ.get("WANDB_MODE",""))'); gpu_sampler=(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_selector" -l 1)
kit_go2_depth_stairs_log_command wandb_mode_probe "${mode_probe[@]}" >> "$launch"; kit_go2_depth_stairs_log_command gpu_memory_sampler "${gpu_sampler[@]}" >> "$launch"
printf 'gpu_memory_start_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$launch"; training_pid=""; gpu_sampler_pid=""
stop_gpu_sampler() {
  local running=1 sampler_status=0
  if [[ -z "$gpu_sampler_pid" ]]; then return 0; fi
  kill -0 "$gpu_sampler_pid" 2>/dev/null || running=0
  if (( running )); then kill "$gpu_sampler_pid" 2>/dev/null || true; fi
  wait "$gpu_sampler_pid" || sampler_status=$?
  gpu_sampler_pid=""; printf 'gpu_memory_end_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$launch"
  if (( ! running )) || (( sampler_status != 0 && sampler_status != 143 )) || [[ ! -s "$gpu_memory_file" ]]; then echo "GPU memory sampler failed: alive=$running status=$sampler_status trace_bytes=$(wc -c < "$gpu_memory_file")" >&2; return 1; fi
}
sampler_gate() { kill -0 "$gpu_sampler_pid" 2>/dev/null && [[ -s "$gpu_memory_file" ]] || { echo "GPU memory sampler dead or empty trace; failing before the next stage" >&2; return 1; }; }
leg_verify() { apptainer "${exec_args[@]}" "$SIF" python -c '
import json, os, sys; from pathlib import Path
from scripts.go2_depth_smoke_evidence import _stairs_pins
run, updates, transitions, ckpt, legs, name = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]; source, mjlab, digest = sys.argv[7], sys.argv[8], sys.argv[9]
marker = json.load(open(os.path.join(run, "run_complete.json"))); identity = json.load(open(os.path.join(run, "ppo_run_identity.json")))
pins, rows = _stairs_pins(identity, Path(run)); assert (pins["source_commit"], pins["mjlab_commit"], pins["input_sha256"]) == (source, mjlab, digest), pins
assert (marker["target_iterations"], marker["end_iterations"], marker["target_transitions"], marker["end_transitions"]) == (updates, updates, transitions, transitions), marker
history = identity.get("target_history", []); fields = ("leg", "ended", "start_transitions", "start_iterations", "target_transitions", "target_iterations", "end_transitions", "end_iterations")
assert isinstance(history, list) and len(history) == len(rows) == legs and all(all(saved.get(key) == row.get(key) for key in fields) for saved, row in zip(history, rows)), history
row = rows[-1]; assert row["ended"] == "complete" and (row["target_transitions"], row["end_transitions"], row["target_iterations"], row["end_iterations"]) == (transitions, transitions, updates, updates) and identity["run_name"] == name and identity.get("wandb_run_id"), row
assert os.path.isfile(os.path.join(run, ckpt)) and os.path.getsize(os.path.join(run, ckpt)) > 0, ckpt
print(identity["wandb_run_id"])
' "/workspace/unitree_rl_mjlab/logs/rsl_rl/go2_depth_velocity/$RUN_NAME" "$1" "$2" "$3" "$4" "$RUN_NAME" "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256"; }
forward_stop() {
  local status=$1; trap - EXIT INT TERM
  if [[ -n "$training_pid" ]]; then
    kill -TERM "$training_pid" 2>/dev/null || true; wait "$training_pid" 2>/dev/null || true   # graceful native checkpoint/leg flush; bounded only by the Slurm 60 s window, not by this code
    training_pid=""
  fi
  stop_gpu_sampler || status=1; printf 'chain_exit=%s reason=signal\n' "$status" >> "$launch"; exit "$status"
}
finish_chain() { local status=$?; trap - EXIT INT TERM; stop_gpu_sampler || status=1; exit "$status"; }
trap finish_chain EXIT
trap 'forward_stop 130' INT
trap 'forward_stop 143' TERM
"${gpu_sampler[@]}" > "$gpu_memory_file" 2> "$gpu_sampler_stderr" & gpu_sampler_pid=$!; sleep 3
if ! sampler_gate; then echo "GPU memory sampler failed startup; refusing to start training" >&2; [[ ! -s "$gpu_sampler_stderr" ]] || cat "$gpu_sampler_stderr" >&2; stop_gpu_sampler || true; trap - EXIT INT TERM; exit 2; fi
export SCALDP_DEPTH_SMOKE_WITNESSES=1; leg1_cmd=(bash "$REPO/containers/kit/train.sbatch" kit 2026-10-16-go2-depth-stairs-smoke "$REPO" 25 "$RUN_NAME"); kit_go2_depth_stairs_log_command leg1 "${leg1_cmd[@]}" >> "$launch"
container_wandb_mode="$("${mode_probe[@]}")"; printf 'container_wandb_mode=%s\n' "$container_wandb_mode" >> "$launch"; [[ "$container_wandb_mode" == online ]] || { echo "container W&B mode probe returned '$container_wandb_mode'; refusing to train" >&2; exit 2; }; sampler_gate
train_status=0; "${leg1_cmd[@]}" & training_pid=$!; wait "$training_pid" || train_status=$?
training_pid=""; printf 'leg1_exit_code=%s\n' "$train_status" >> "$launch"
(( train_status == 0 )) || exit "$train_status"
sampler_gate; if ! original_id="$(leg_verify 25 2457600 model_24.pt 1)"; then echo "leg1 native guard failed: expected 25 updates, 2457600 transitions, model_24.pt" >&2; exit 2; fi
printf 'leg1_verified_wandb_run_id=%s\n' "$original_id" >> "$launch"; sampler_gate; kit_go2_depth_stairs_verify_provenance "$REPO" "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256"; printf 'leg2_gate=provenance_reverified leg2_witnesses=0\n' >> "$launch"; sampler_gate
export SCALDP_DEPTH_SMOKE_WITNESSES=0; leg2_cmd=(bash "$REPO/containers/kit/train.sbatch" kit 2026-10-16-go2-depth-stairs-smoke "$REPO" 50 "$RUN_NAME"); kit_go2_depth_stairs_log_command leg2 "${leg2_cmd[@]}" >> "$launch"
train_status=0; "${leg2_cmd[@]}" & training_pid=$!; wait "$training_pid" || train_status=$?
training_pid=""; printf 'leg2_exit_code=%s\n' "$train_status" >> "$launch"; (( train_status == 0 )) || exit "$train_status"
sampler_gate; leg2_id="$(leg_verify 50 4915200 model_49.pt 2)" || { echo "leg2 native guard failed: expected 50 updates, 4915200 transitions, model_49.pt" >&2; exit 2; }
[[ "$leg2_id" == "$original_id" ]] || { echo "native W&B id drifted across legs" >&2; exit 2; }; printf 'leg2_verified_wandb_run_id=%s\n' "$leg2_id" >> "$launch"; sampler_gate
case "$SCALDP_OUTPUT" in "$REPO"/*) ;; *) echo "SCALDP_OUTPUT must live under REPO: $SCALDP_OUTPUT" >&2; exit 2;; esac; rel_out="${SCALDP_OUTPUT#"$REPO"/}"; [[ -n "$rel_out" && "$rel_out" != ..* && "$rel_out" != *..* && "$rel_out" != /* ]] || { echo "unsafe SCALDP_OUTPUT container path: $rel_out" >&2; exit 2; }
stage_cmd=(apptainer "${exec_args[@]}" "$SIF" python scripts/go2_depth_smoke_evidence.py stage-stairs-schema2 "/workspace/unitree_rl_mjlab/logs/rsl_rl/go2_depth_velocity/$RUN_NAME" "/workspace/$rel_out" --wandb-run-id "$original_id"); kit_go2_depth_stairs_log_command stage "${stage_cmd[@]}" >> "$launch"
stage_exit=0; stage_json="$("${stage_cmd[@]}")" || stage_exit=$?; printf 'stage_exit_code=%s\n' "$stage_exit" >> "$launch"
(( stage_exit == 0 )) || { echo "staging failed; refusing diagnostic/preview/receipt work" >&2; exit 2; }
printf '%s\n' "$stage_json" > "$scratch/stage-result.json"
staged="$(python3 - "$scratch/stage-result.json" "$SCALDP_OUTPUT" "$RUN_NAME" "$original_id" "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256" <<'PY'
import hashlib, json, pathlib, sys
result, package, name, run_id, source, mjlab, digest = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), *sys.argv[3:]
stage = json.loads(result.read_text())
assert (stage.get("run_name"), stage.get("wandb_run_id")) == (name, run_id), "stage result run identity"
assert (stage.get("source_commit"), stage.get("mjlab_commit"), stage.get("input_sha256")) == (source, mjlab, digest), "stage result producer pins"
relative = stage.get("checkpoint", ""); pure = pathlib.PurePosixPath(relative)
assert relative and not pure.is_absolute() and ".." not in pure.parts, f"unsafe checkpoint path: {relative}"
checkpoint = package / pure
assert checkpoint.is_file() and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == stage.get("checkpoint_sha256"), "staged checkpoint missing or sha differs"
for item in stage.get("artifacts", []):
    item_path = pathlib.PurePosixPath(item)
    assert item and not item_path.is_absolute() and ".." not in item_path.parts and (package / item_path).is_file(), f"unsafe or missing artifact: {item}"
print(f"{relative} {stage['checkpoint_sha256']}")
PY
)" || { echo "stage result verification failed" >&2; exit 2; }
staged_ckpt="${staged% *}"; staged_sha="${staged#* }"; diag_cmd=(apptainer "${exec_args[@]}" "$SIF" python scripts/eval_routed_stratified.py Unitree-Go2-Stairs-G1Cmd-Depth --policy depth-ppo --checkpoint "/workspace/$rel_out/$staged_ckpt" --protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt --episodes 20 --rows 0 3 6 9 --output "/workspace/$rel_out/diagnostic.json"); kit_go2_depth_stairs_log_command diagnostic "${diag_cmd[@]}" >> "$launch"; sampler_gate
diag_exit=0; "${diag_cmd[@]}" || diag_exit=$?; printf 'diagnostic_exit_code=%s\n' "$diag_exit" >> "$launch"
(( diag_exit == 0 )) || { echo "diagnostic failed; refusing preview and handoff" >&2; exit 2; }
preview_cmd=(apptainer "${exec_args[@]}" "$SIF" python scripts/render_go2_depth_smoke_preview.py --arm b --task Unitree-Go2-Stairs-G1Cmd-Depth --checkpoint "/workspace/$rel_out/$staged_ckpt" --sha256 "$staged_sha" --config /workspace/configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml --protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt --output "/workspace/$rel_out/final.mp4"); kit_go2_depth_stairs_log_command preview "${preview_cmd[@]}" >> "$launch"; sampler_gate
preview_exit=0; "${preview_cmd[@]}" || preview_exit=$?; printf 'preview_exit_code=%s\n' "$preview_exit" >> "$launch"
(( preview_exit == 0 )) || { echo "preview failed; refusing evidence handoff" >&2; exit 2; }; sampler_gate
handoff=(launch.txt gpu-memory.csv gpu-memory.stderr input-hashes.sha256 stage-result.json)
for f in "${handoff[@]}"; do if [[ -e "$SCALDP_OUTPUT/$f" ]]; then echo "refusing to overwrite package artifact: $f" >&2; exit 2; fi; done; [[ "$(stat -c %d "$scratch")" == "$(stat -c %d "$SCALDP_OUTPUT")" ]] || { echo "handoff needs scratch and package on one filesystem (live sampler fds)" >&2; exit 2; }
for f in "${handoff[@]}"; do mv "$scratch/$f" "$SCALDP_OUTPUT/$f"; done; launch="$SCALDP_OUTPUT/launch.txt"; gpu_memory_file="$SCALDP_OUTPUT/gpu-memory.csv"; gpu_sampler_stderr="$SCALDP_OUTPUT/gpu-memory.stderr"
printf 'evidence_handoff=scratch_to_package artifacts=%s\n' "${handoff[*]}" >> "$launch"
slurm_src="${SLURM_JOB_OUTPUT:-}"; if [[ -z "$slurm_src" || ! -f "$slurm_src" ]]; then
  declared="$(sed -n 's/^#SBATCH --output=//p' "$REPO/containers/kit-go2-depth-stairs-smoke.sbatch" | head -1)"
  slurm_src="$REPO/${declared//%x/${SLURM_JOB_NAME:-kit-go2-depth-stairs-smoke}}"; slurm_src="${slurm_src//%j/$SLURM_JOB_ID}"
fi
case "$slurm_src" in "$REPO"/*) ;; *) echo "slurm output must live under REPO: $slurm_src" >&2; exit 2;; esac
rel_log="${slurm_src#"$REPO"/}"; [[ -n "$rel_log" && "$rel_log" != ..* && "$rel_log" != *..* && "$rel_log" != /* ]] || { echo "unsafe slurm output path: $rel_log" >&2; exit 2; }; [[ -f "$slurm_src" ]] || { echo "slurm output log absent: $slurm_src" >&2; exit 2; }
cp "$slurm_src" "$SCALDP_OUTPUT/slurm-output.log"; printf 'slurm_output_copy=snapshot source=%s\n' "$rel_log" >> "$launch"
producer_online="$LOGS/rsl_rl/go2_depth_velocity/$RUN_NAME/online.json"; [[ -f "$producer_online" ]] || { echo "producer online evidence absent: $producer_online" >&2; exit 2; }
if [[ -e "$SCALDP_OUTPUT/online.json" || -L "$SCALDP_OUTPUT/online.json" ]]; then echo "refusing to overwrite package online evidence" >&2; exit 2; fi
cp "$producer_online" "$SCALDP_OUTPUT/online.json"
cmp -s "$producer_online" "$SCALDP_OUTPUT/online.json" || { echo "online evidence copy differs from producer bytes" >&2; exit 2; }
printf 'wandb_entity=%s wandb_project=%s\n' "$WANDB_ENTITY" "$WANDB_PROJECT" >> "$launch"
printf 'online_evidence_copy=producer_to_package bytes=%s\n' "$(wc -c < "$SCALDP_OUTPUT/online.json")" >> "$launch"
# Seal: stop the sampler (gpu-memory.csv becomes immutable), stamp the end, then freeze the audit trail.
stop_gpu_sampler || { echo "sampler stop failed; refusing to seal evidence" >&2; exit 2; }
printf 'evidence_sealed=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$launch"
receipt_cmd=(apptainer "${exec_args[@]}" "$SIF" python scripts/check_go2_depth_stairs_smoke.py receipt "/workspace/$rel_out"); kit_go2_depth_stairs_log_command receipt "${receipt_cmd[@]}" >> "$launch"
receipt_exit=0; "${receipt_cmd[@]}" || receipt_exit=$?; printf 'receipt_exit_code=%s\n' "$receipt_exit" >> "$launch"
(( receipt_exit == 0 )) || { echo "receipt failed; refusing check; no smoke PASS" >&2; exit 2; }
check_cmd=(apptainer "${exec_args[@]}" "$SIF" python scripts/check_go2_depth_stairs_smoke.py check "/workspace/$rel_out"); kit_go2_depth_stairs_log_command check "${check_cmd[@]}" >> "$launch"
check_exit=0; "${check_cmd[@]}" || check_exit=$?; printf 'check_exit_code=%s\n' "$check_exit" >> "$launch"
(( check_exit == 0 )) || { echo "check failed; no smoke PASS" >&2; exit 2; }
printf 'chain_state=local_check_passed\n' >> "$launch"
echo "stairs local gates complete; W&B server publication and KIT release remain root gates" >&2
exit 0
