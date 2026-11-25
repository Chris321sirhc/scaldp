#!/usr/bin/env bash
# Postprocess-only recovery for the depth stairs PPO smoke whose original chain (job 7464617)
# completed both training legs (25→50, model_24/49, one W&B id) and the producer online
# evidence, then died at stage_stairs_schema2 on a then-broken actor-state predicate. This
# recipe reruns NO training: it stages the untouched native run into a fresh SCALDP_OUTPUT
# package, copies the preserved failed-attempt audit read-only under attempt/, runs the
# 20-episode depth-ppo diagnostic and the arm-b stairs preview fresh, copies the producer
# online.json byte-identically, then stops the postprocess GPU sampler and seals before the
# exit-gated receipt-recovery/check-recovery invocation (schema go2-depth-stairs-smoke-recovery/v1).
# The receipt names the original failed attempt explicitly (its launch audit is parsed, hashed
# and required to carry the actual nonzero stage exit code); it never pretends the original
# one-job chain passed. Training GPU evidence stays the old attempt's whole-chain trace; this
# job's own sampler covers only the postprocess stages. Only a completed local check-recovery
# emits PASS; W&B server publication and KIT release stay root gates.
#SBATCH --partition=gpu_h100_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --export=ALL
#SBATCH --no-requeue
#SBATCH --exclude=uc3n082,uc3n088
#SBATCH --output=logs/herdr-scratch/go2-depth/slurm/%x-%j.out
#SBATCH --error=logs/herdr-scratch/go2-depth/slurm/%x-%j.out
set -euo pipefail
REPO="$(pwd -P)"; export REPO; : "${SLURM_JOB_ID:?SLURM_JOB_ID missing}"
for v in SCALDP_NATIVE_RUN SCALDP_ATTEMPT_DIR SCALDP_OUTPUT SCALDP_WANDB_RUN_ID SCALDP_SOURCE_COMMIT SCALDP_MJLAB_COMMIT SCALDP_INPUT_SHA256; do [[ -n "${!v:-}" ]] || { echo "missing recovery export: $v" >&2; exit 2; }; done
[[ -d "$SCALDP_NATIVE_RUN" && ! -L "$SCALDP_NATIVE_RUN" ]] || { echo "native run must be a real directory: $SCALDP_NATIVE_RUN" >&2; exit 2; }
[[ -d "$SCALDP_ATTEMPT_DIR" && ! -L "$SCALDP_ATTEMPT_DIR" ]] || { echo "attempt evidence must be a real directory: $SCALDP_ATTEMPT_DIR" >&2; exit 2; }
for f in launch.txt gpu-memory.csv gpu-memory.stderr input-hashes.sha256 slurm-output.log; do
  [[ -f "$SCALDP_ATTEMPT_DIR/$f" ]] || { echo "attempt evidence file absent: $SCALDP_ATTEMPT_DIR/$f" >&2; exit 2; }
done
for f in containers/kit-go2-depth-stairs-common.sh scripts/go2_depth_smoke_evidence.py src/scaldp/tooling/go2_depth_smoke_evidence.py scripts/eval_routed_stratified.py src/scaldp/training_eval/eval_routed_stratified.py scripts/render_go2_depth_smoke_preview.py src/scaldp/tooling/render_go2_depth_smoke_preview.py scripts/check_go2_depth_stairs_smoke.py src/scaldp/tooling/check_go2_depth_stairs_smoke.py artifacts/kit-eval-protocol/model_144179200.pt configs/trudi/candidate_a_go2_depth_smoke.yaml configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml; do
  [[ -f "$REPO/$f" ]] || { echo "downstream entrypoint absent: $f" >&2; exit 2; }
done
if [[ -e "$SCALDP_OUTPUT" ]]; then echo "refusing stale output: $SCALDP_OUTPUT" >&2; exit 2; fi
for input in "$SCALDP_NATIVE_RUN" "$SCALDP_ATTEMPT_DIR"; do
  case "$input" in "$SCALDP_OUTPUT"|"$SCALDP_OUTPUT"/*) echo "native run and attempt evidence must live outside the output package: $input" >&2; exit 2;; esac
done
[[ -z "${SLURM_GPUS_ON_NODE:-}" || "$SLURM_GPUS_ON_NODE" == 1 ]] && [[ -z "${SLURM_JOB_GPUS:-}" || ( "$SLURM_JOB_GPUS" != *,* && "$SLURM_JOB_GPUS" != *' '* ) ]] || { echo "Slurm GPU allocation must name exactly one device (SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset})" >&2; exit 2; }
# Select the sampled GPU by UUID. Slurm device cgroups renumber the allocated GPU (GPU_DEVICE_ORDINAL=0
# while SLURM_JOB_GPUS names the physical index, as on uc3n089), so an index is ambiguous. The job must
# see exactly one GPU; its UUID is unambiguous for nvidia-smi -i.
mapfile -t visible_gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null || true)
(( ${#visible_gpus[@]} == 1 )) || { echo "require exactly one visible GPU, nvidia-smi lists ${#visible_gpus[@]} (SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset})" >&2; exit 2; }
gpu_selector="${visible_gpus[0]//[[:space:]]/}"
[[ "$gpu_selector" =~ ^GPU-[0-9A-Fa-f-]+$ ]] || { echo "require exactly one visible GPU UUID, got: '$gpu_selector'" >&2; exit 2; }
source "$REPO/containers/kit-launch-common.sh"
source "$REPO/containers/kit-env.sh"
kit_host_layout_guard || exit 2
# Postprocess carries no W&B publication, so kit_launch_init's mode probe and env forwarding
# are not used; the layout guard, TMPDIR bind and in-image preflight below are the parts the
# diagnostic and preview need.
KIT_TMP_BIND=()
if [ -n "${KIT_TMPDIR:-}" ] && [ -d "$KIT_TMPDIR" ]; then KIT_TMP_BIND=(--bind "$KIT_TMPDIR"); fi
source "$REPO/containers/kit-go2-depth-stairs-common.sh"
bash "$REPO/containers/kit-preflight.sh" mjlab.tasks src.tasks || exit 2
consumer_commit="$(tr -d '[:space:]' < "$REPO/.scaldp-commit" 2>/dev/null || true)"
[[ "$consumer_commit" =~ ^[0-9a-f]{40}$ ]] || { echo "recovery consumer freeze stamp .scaldp-commit missing or malformed" >&2; exit 2; }
consumer_manifest="$(cd "$REPO" && sha256sum containers/kit-go2-depth-stairs-smoke-recover.sbatch containers/kit-go2-depth-stairs-common.sh scripts/go2_depth_smoke_evidence.py src/scaldp/tooling/go2_depth_smoke_evidence.py scripts/eval_routed_stratified.py src/scaldp/training_eval/eval_routed_stratified.py scripts/render_go2_depth_smoke_preview.py src/scaldp/tooling/render_go2_depth_smoke_preview.py scripts/check_go2_depth_stairs_smoke.py src/scaldp/tooling/check_go2_depth_stairs_smoke.py src/scaldp/tooling/check_go2_depth_smoke.py configs/trudi/candidate_a_go2_depth_smoke.yaml configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml | sha256sum | cut -d' ' -f1)"
# The native run binds under /workspace/native/<basename>: the gate and the staging helper both
# require the source directory's basename to equal the native run_name, so the bind must preserve
# the host basename exactly (stage_stairs_schema2 refuses a symlinked or renamed source).
native_base="$(basename "$(printf '%s' "$SCALDP_NATIVE_RUN" | sed 's:/*$::')")"
[[ -n "$native_base" && "$native_base" != "/" && "$native_base" != "." && "$native_base" != ".." ]] || { echo "native run needs a usable basename: $SCALDP_NATIVE_RUN" >&2; exit 2; }
native_container="/workspace/native/$native_base"
scratch="$REPO/logs/herdr-scratch/go2-depth/smokes/ppo/stairs/.recover-$SLURM_JOB_ID"; if [[ -e "$scratch" ]]; then echo "refusing stale recovery scratch: $scratch" >&2; exit 2; fi; mkdir -p "$scratch"
launch="$scratch/recovery-launch.txt"; gpu_memory_file="$scratch/gpu-memory-postprocess.csv"; gpu_sampler_stderr="$scratch/gpu-memory-postprocess.stderr"; : > "$gpu_sampler_stderr"
{ printf 'recovery_recipe=kit-go2-depth-stairs-smoke-recover.sbatch consumer_source_commit=%s code_and_diff_tree_sha256=%s\n' "$consumer_commit" "$consumer_manifest"
  printf 'producer_pins=%s %s %s\n' "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256"
  printf 'slurm_job_id=%s\n' "$SLURM_JOB_ID"
  printf 'native_run=%s\nattempt_evidence=%s\n' "$SCALDP_NATIVE_RUN" "$SCALDP_ATTEMPT_DIR"
  printf 'gpu_memory_selector=%s\ngpu_memory_units=MiB\ngpu_memory_interval_seconds=1\ngpu_memory_scope=postprocess\n' "$gpu_selector"
  kit_go2_depth_stairs_log_command gpu_memory_sampler nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_selector" -l 1; } > "$launch"
sha256sum "$SIF" "$REPO/artifacts/kit-eval-protocol/model_144179200.pt" "$REPO/configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml" > "$scratch/input-hashes.sha256"
native_name="$(apptainer exec --bind "$REPO:/workspace" --bind "$SCALDP_NATIVE_RUN:$native_container:ro" ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} --env "PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab" --pwd /workspace "$SIF" python -c '
import json, os, re, sys
from pathlib import Path
from scripts.go2_depth_smoke_evidence import _stairs_pins
run, want_id = sys.argv[1], sys.argv[2]
ident = json.load(open(os.path.join(run, "ppo_run_identity.json")))
name = ident.get("run_name", "")
if re.fullmatch(r"go2-depth\.g1cmd\.smoke\.ppo-stairs-uniformnoise-s0-(job[0-9]+(?:-[0-9]+)?|pid[0-9]+)", name) is None: raise SystemExit("native run identity malformed")
base = os.path.basename(run.rstrip("/"))
if base != name: raise SystemExit("native run directory basename " + base + " differs from its identity " + name)
if (Path(run) / "leg_pending.json").exists(): raise SystemExit("native pending leg present")
pins, legs = _stairs_pins(ident, Path(run))
if (pins["source_commit"], pins["mjlab_commit"], pins["input_sha256"]) != (sys.argv[3], sys.argv[4], sys.argv[5]): raise SystemExit(f"native producer pins differ from the recovery producer pin stamp: {pins}")
if ident.get("wandb_run_id") != want_id or not want_id: raise SystemExit("native W&B id differs from the recovery export")
if len(legs) != 2 or any(leg.get("ended") != "complete" for leg in legs): raise SystemExit("native legs are not both complete")
marker = json.load(open(os.path.join(run, "run_complete.json")))
if [marker.get(key) for key in ("target_iterations", "end_iterations", "target_transitions", "end_transitions")] != [50, 50, 4915200, 4915200]: raise SystemExit(f"native completion clocks mismatch: {marker}")
print(ident["run_name"])
' "$native_container" "$SCALDP_WANDB_RUN_ID" "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256")" || { echo "native run identity/pin gate failed; refusing recovery" >&2; exit 2; }
gpu_sampler=(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_selector" -l 1)
printf 'gpu_memory_start_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$launch"; gpu_sampler_pid=""
stop_gpu_sampler() {
  local running=1 sampler_status=0
  if [[ -z "$gpu_sampler_pid" ]]; then return 0; fi
  kill -0 "$gpu_sampler_pid" 2>/dev/null || running=0
  if (( running )); then kill "$gpu_sampler_pid" 2>/dev/null || true; fi
  wait "$gpu_sampler_pid" || sampler_status=$?
  gpu_sampler_pid=""; printf 'gpu_memory_end_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$launch"
  if (( ! running )) || (( sampler_status != 0 && sampler_status != 143 )) || [[ ! -s "$gpu_memory_file" ]]; then echo "postprocess GPU memory sampler failed: alive=$running status=$sampler_status trace_bytes=$(wc -c < "$gpu_memory_file")" >&2; return 1; fi
}
sampler_gate() { kill -0 "$gpu_sampler_pid" 2>/dev/null && [[ -s "$gpu_memory_file" ]] || { echo "postprocess GPU sampler dead or empty trace; failing before the next stage" >&2; return 1; }; }
forward_stop() {
  local status=$1; trap - EXIT INT TERM
  stop_gpu_sampler || status=1; printf 'chain_exit=%s reason=signal\n' "$status" >> "$launch"; exit "$status"
}
finish_chain() { local status=$?; trap - EXIT INT TERM; stop_gpu_sampler || status=1; exit "$status"; }
trap finish_chain EXIT
trap 'forward_stop 130' INT
trap 'forward_stop 143' TERM
"${gpu_sampler[@]}" > "$gpu_memory_file" 2> "$gpu_sampler_stderr" & gpu_sampler_pid=$!; sleep 3
if ! sampler_gate; then echo "postprocess GPU sampler failed startup; refusing recovery" >&2; [[ ! -s "$gpu_sampler_stderr" ]] || cat "$gpu_sampler_stderr" >&2; stop_gpu_sampler || true; trap - EXIT INT TERM; exit 2; fi
case "$SCALDP_OUTPUT" in "$REPO"/*) ;; *) echo "SCALDP_OUTPUT must live under REPO: $SCALDP_OUTPUT" >&2; exit 2;; esac; rel_out="${SCALDP_OUTPUT#"$REPO"/}"; [[ -n "$rel_out" && "$rel_out" != ..* && "$rel_out" != *..* && "$rel_out" != /* ]] || { echo "unsafe SCALDP_OUTPUT container path: $rel_out" >&2; exit 2; }
# The native identity gate and the staging helper are pure-CPU consumers; the diagnostic and
# preview are actual GPU entrypoints and carry --nv (before the SIF, like the original chain).
cpu_args=(exec --bind "$REPO:/workspace" --bind "$SCALDP_NATIVE_RUN:$native_container:ro" --bind "$SCALDP_ATTEMPT_DIR:/workspace/attempt-src:ro" --bind "$CACHE:$HOME/.cache" ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} --env "PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab" --env "PYTHONDONTWRITEBYTECODE=1" --pwd /workspace)
gpu_args=("${cpu_args[@]:0:1}" --nv "${cpu_args[@]:1}")
stage_cmd=(apptainer "${cpu_args[@]}" "$SIF" python scripts/go2_depth_smoke_evidence.py stage-stairs-schema2 "$native_container" "/workspace/$rel_out" --wandb-run-id "$SCALDP_WANDB_RUN_ID"); kit_go2_depth_stairs_log_command stage "${stage_cmd[@]}" >> "$launch"
stage_exit=0; stage_json="$("${stage_cmd[@]}")" || stage_exit=$?; printf 'stage_exit_code=%s\n' "$stage_exit" >> "$launch"
(( stage_exit == 0 )) || { echo "recovery staging failed; refusing diagnostic/preview/receipt work" >&2; exit 2; }
printf '%s\n' "$stage_json" > "$scratch/stage-result.json"
staged="$(python3 - "$scratch/stage-result.json" "$SCALDP_OUTPUT" "$native_name" "$SCALDP_WANDB_RUN_ID" "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256" <<'PY'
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
staged_ckpt="${staged% *}"; staged_sha="${staged#* }"
sampler_gate; mkdir "$SCALDP_OUTPUT/attempt"
for f in launch.txt gpu-memory.csv gpu-memory.stderr input-hashes.sha256 slurm-output.log; do
  cp "$SCALDP_ATTEMPT_DIR/$f" "$SCALDP_OUTPUT/attempt/$f"
  cmp -s "$SCALDP_ATTEMPT_DIR/$f" "$SCALDP_OUTPUT/attempt/$f" || { echo "attempt evidence copy differs from the preserved bytes: $f" >&2; exit 2; }
  printf 'attempt_evidence_copy=attempt/%s bytes=%s\n' "$f" "$(wc -c < "$SCALDP_OUTPUT/attempt/$f")" >> "$launch"
done
mv "$scratch/input-hashes.sha256" "$SCALDP_OUTPUT/input-hashes.sha256"
diag_cmd=(apptainer "${gpu_args[@]}" "$SIF" python scripts/eval_routed_stratified.py Unitree-Go2-Stairs-G1Cmd-Depth --policy depth-ppo --checkpoint "/workspace/$rel_out/$staged_ckpt" --protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt --episodes 20 --rows 0 3 6 9 --output "/workspace/$rel_out/diagnostic.json"); kit_go2_depth_stairs_log_command diagnostic "${diag_cmd[@]}" >> "$launch"; sampler_gate
diag_exit=0; "${diag_cmd[@]}" || diag_exit=$?; printf 'diagnostic_exit_code=%s\n' "$diag_exit" >> "$launch"
(( diag_exit == 0 )) || { echo "diagnostic failed; refusing preview and receipt work" >&2; exit 2; }
sampler_gate; preview_cmd=(apptainer "${gpu_args[@]}" "$SIF" python scripts/render_go2_depth_smoke_preview.py --arm b --task Unitree-Go2-Stairs-G1Cmd-Depth --checkpoint "/workspace/$rel_out/$staged_ckpt" --sha256 "$staged_sha" --config /workspace/configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml --protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt --output "/workspace/$rel_out/final.mp4"); kit_go2_depth_stairs_log_command preview "${preview_cmd[@]}" >> "$launch"
preview_exit=0; "${preview_cmd[@]}" || preview_exit=$?; printf 'preview_exit_code=%s\n' "$preview_exit" >> "$launch"
(( preview_exit == 0 )) || { echo "preview failed; refusing evidence seal" >&2; exit 2; }; sampler_gate
producer_online="$SCALDP_NATIVE_RUN/online.json"; [[ -f "$producer_online" ]] || { echo "producer online evidence absent: $producer_online" >&2; exit 2; }
if [[ -e "$SCALDP_OUTPUT/online.json" || -L "$SCALDP_OUTPUT/online.json" ]]; then echo "refusing to overwrite package online evidence" >&2; exit 2; fi
cp "$producer_online" "$SCALDP_OUTPUT/online.json"
cmp -s "$producer_online" "$SCALDP_OUTPUT/online.json" || { echo "online evidence copy differs from producer bytes" >&2; exit 2; }
printf 'online_evidence_copy=producer_to_package bytes=%s\n' "$(wc -c < "$SCALDP_OUTPUT/online.json")" >> "$launch"
stop_gpu_sampler || { echo "sampler stop failed; refusing to seal recovery evidence" >&2; exit 2; }
printf 'evidence_sealed=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$launch"
# Handoff: the sampler is stopped, so the recovery audit, stage result and postprocess trace are stable.
mv "$scratch/stage-result.json" "$SCALDP_OUTPUT/stage-result.json"
for f in recovery-launch.txt gpu-memory-postprocess.csv gpu-memory-postprocess.stderr; do mv "$scratch/$f" "$SCALDP_OUTPUT/$f"; done
launch="$SCALDP_OUTPUT/recovery-launch.txt"
receipt_cmd=(apptainer "${gpu_args[@]}" "$SIF" python scripts/check_go2_depth_stairs_smoke.py receipt-recovery "/workspace/$rel_out"); kit_go2_depth_stairs_log_command receipt "${receipt_cmd[@]}" >> "$launch"
receipt_exit=0; "${receipt_cmd[@]}" || receipt_exit=$?; printf 'receipt_exit_code=%s\n' "$receipt_exit" >> "$launch"
(( receipt_exit == 0 )) || { echo "recovery receipt failed; refusing check; no recovery PASS" >&2; exit 2; }
check_cmd=(apptainer "${gpu_args[@]}" "$SIF" python scripts/check_go2_depth_stairs_smoke.py check-recovery "/workspace/$rel_out"); kit_go2_depth_stairs_log_command check "${check_cmd[@]}" >> "$launch"
check_exit=0; "${check_cmd[@]}" || check_exit=$?; printf 'check_exit_code=%s\n' "$check_exit" >> "$launch"
(( check_exit == 0 )) || { echo "recovery check failed; no recovery PASS" >&2; exit 2; }
printf 'chain_state=local_recovery_check_passed\n' >> "$launch"
echo "stairs recovery local gates complete; W&B server publication and KIT release remain root gates" >&2
exit 0
