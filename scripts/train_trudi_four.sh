#!/usr/bin/env bash
set -euo pipefail

DEVICE="${DEVICE:-cuda:0}"
CANONICAL_PROFILE="canonical_reverse_base"
FORWARD_PROFILE="forward_trajectory_kl_base"
profile_env="${PROFILE:-}"
PROFILE="${PROFILE:-$CANONICAL_PROFILE}"
profile_arg=""
dry_run="${DRY_RUN:-0}"
positional=()
while (($#)); do
  case "$1" in
    --profile)
      (($# >= 2)) || { echo "--profile requires a value" >&2; exit 2; }
      profile_arg="$2"
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    *)
      positional+=("$1")
      shift
      ;;
  esac
done
video_args=()
if [[ -n "${VIDEO:-}" ]]; then
  if [[ ! "${VIDEO}" =~ ^[0-9]+$ ]]; then
    echo "[trudi] VIDEO must be a non-negative integer (unset keeps the config default), got ${VIDEO@Q}" >&2
    exit 2
  fi
  video_args=(--video-every-n-evaluations "$VIDEO")
fi
if [[ -n "$profile_arg" && -n "$profile_env" && "$profile_env" != "$profile_arg" ]]; then
  echo "[trudi] profile mismatch: --profile=$profile_arg PROFILE=$PROFILE" >&2
  exit 2
fi
PROFILE="${profile_arg:-$PROFILE}"
case "$PROFILE" in
  "$CANONICAL_PROFILE"|"$FORWARD_PROFILE") ;;
  *) echo "[trudi] unsupported Base profile: $PROFILE" >&2; exit 2 ;;
esac
profile_slug="reverse"
[[ "$PROFILE" == "$FORWARD_PROFILE" ]] && profile_slug="forward"

# Terrains differ in contact density, so capacity is resolved per task rather than
# once for stairs: 2048 environments train stairs but exhaust the device while
# building slopes, rough, and waves. Each candidate is probed in its own process
# because a candidate that runs out of memory leaves warp allocations behind.
CANDIDATES="${CANDIDATES:-2048 1024 512}"

# NUM_ENVS forces a count for every task and skips probing entirely.
NUM_ENVS="${NUM_ENVS:-}"

# TARGET_MINIBATCH_SIZE keeps minibatch size and optimizer steps per transition equal
# across terrains that resolve to different capacities. Unset keeps the locked count.
TARGET_MINIBATCH_SIZE="${TARGET_MINIBATCH_SIZE:-}"
minibatch_args=()
if [[ -n "$TARGET_MINIBATCH_SIZE" ]]; then
  minibatch_args=(--target-minibatch-size "$TARGET_MINIBATCH_SIZE")
fi

# Optional diagnostic forwarding.  Unset defaults are deliberately inert so the
# campaign launcher retains its existing behaviour.
audit_args=()
[[ "${CURRICULUM_AUDIT:-0}" != 0 ]] && audit_args=(--curriculum-audit)
iteration_args=()
[[ -n "${MAX_ITERATIONS:-}" ]] && iteration_args=(--max-iterations "$MAX_ITERATIONS")

TASKS="${TASKS:-stairs slopes rough waves}"

# Run naming. The driver composes the name per CELL rather than letting the trainer
# derive one from its run directory, because the run directory is timestamped and
# the timestamp is the least useful thing a reader of the wandb run list can be
# given. Grammar: docs/current/run-naming-convention.md.
#
# Sourced defensively: this driver also runs from `make trudi-campaign` on the
# workstation, where containers/ is bound but kit-env.sh has no workspace to find.
# kit-naming.sh is pure string work and has no such dependency.
NAMING_SH="${NAMING_SH:-containers/kit-naming.sh}"
if [[ -r "$NAMING_SH" ]]; then
  # shellcheck source=/dev/null
  . "$NAMING_SH"
else
  echo "[trudi] $NAMING_SH not readable; falling back to the trainer's own name" >&2
fi
export RUN_ALGO="${RUN_ALGO:-ctrudi}"

# Training seeds per task. One seed reproduces the original campaign exactly; the
# PPO baseline runs three, and a one-seed C-TruDi row cannot carry an interval
# against a three-seed one. Seeds vary network init, environment and exploration --
# never the evaluation protocol, which stays pinned in configs/trudi/shared.yaml.
SEEDS="${SEEDS:-0}"

# NOISY=1 selects the v1 FFS-calibrated scan corruption for every terrain. The
# clean tasks remain the iid-Unoise condition, so the two are a suffix apart and
# the config files are shared.
NOISY="${NOISY:-}"
suffix=""
[[ -n "$NOISY" && "$NOISY" != 0 ]] && suffix="-Noisy"

task_id() {
  case "$1" in
    stairs) echo "Unitree-G1-Stairs${suffix}" ;;
    slopes) echo "Unitree-G1-Slopes${suffix}" ;;
    rough) echo "Unitree-G1-RandomRough${suffix}" ;;
    waves) echo "Unitree-G1-Waves${suffix}" ;;
    *) echo "unknown task: $1" >&2; return 1 ;;
  esac
}

if ((${#positional[@]})); then
  TASKS="${positional[*]}"
fi

if [[ "$dry_run" != 0 ]]; then
  for name in $TASKS; do
    task="$(task_id "$name")"
    config="configs/trudi/${name}.yaml"
    capacity="${NUM_ENVS:-preflight:${CANDIDATES:-2048,1024,512}}"
    echo "profile=$PROFILE task=$task config=$config seed=${SEEDS:-0} video=${VIDEO:-config-default}"
    echo "run=${RUN_ALGO}-${profile_slug}-${task}-<timestamp>_s<seed> output=logs/trudi/${profile_slug}/${task}/<timestamp>_s<seed>"
    echo "wandb=enabled project=${WANDB_PROJECT:-${TRUDI_WANDB_PROJECT:-scaldp-trudi}} capacity=$capacity checkpoint_format=$([[ "$PROFILE" == "$FORWARD_PROFILE" ]] && echo 4 || echo 3) sampler=ode"
  done
  exit 0
fi

resolve_capacity() {
  local task="$1" config="$2" candidate
  shift 2
  for candidate in $CANDIDATES; do
    echo "[trudi] probing $task at $candidate environments" >&2
    # --capacity-check never reaches wandb (no --wandb), so it needs no name. Kept
    # explicit so a future change that adds logging here inherits the `cap.` purpose
    # rather than silently minting a run that looks like a campaign cell.
    if RUN_PURPOSE=cap python -u scripts/train_trudi_mjlab.py "$task" --config "$config" --profile "$PROFILE" \
        --device "$DEVICE" --num-envs "$candidate" --capacity-check \
        "${video_args[@]}" "$@" >&2; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

failed=()
for name in $TASKS; do
  task="$(task_id "$name")"
  config="configs/trudi/${name}.yaml"
  echo "===== train $task ====="

  envs="$NUM_ENVS"
  # Resolve a cell's checkpoint before probing capacity. The probe receives
  # that cell's resume evidence and cannot classify a fresh cell as historical.
  for seed in $SEEDS; do
    echo "----- $task seed $seed -----"
    # A per-task runs.tsv is the durable identity index. Its row is locked so
    # repeated legs keep the first RUN_NAME without a RESUME switch or mtime scan.
    cell_base="logs/trudi/${profile_slug}/${task}"
    mkdir -p "$cell_base"
    registry="$cell_base/runs.tsv"
    exec 9>"$registry.lock"
    flock -x 9
    if [[ -e "$registry" ]]; then
      IFS= read -r header < "$registry" || header=""
      if [[ "$header" != $'seed\trun name\tfirst job' ]]; then
        echo "[trudi] refusing corrupt identity index $registry" >&2
        flock -u 9; exec 9>&-
        failed+=("$task-s$seed"); continue
      fi
    fi
    matching_rows=()
    if [[ -f "$registry" ]]; then
      mapfile -t matching_rows < <(awk -F '\t' -v seed="$seed" 'NR > 1 && $1 == seed { print }' "$registry")
    fi
    legacy_match=""
    identity_existing=0
    if ((${#matching_rows[@]} > 1)); then
      echo "[trudi] duplicate identity rows for $task seed $seed in $registry" >&2
      flock -u 9; exec 9>&-
      failed+=("$task-s$seed"); continue
    fi
    if ((${#matching_rows[@]} == 1)); then
      identity_existing=1
      IFS=$'\t' read -r indexed_seed indexed_name first_job <<< "${matching_rows[0]}"
      if [[ -n "${RUN_NAME:-}" && "$RUN_NAME" != "$indexed_name" ]]; then
        echo "[trudi] $task seed $seed is locked to RUN_NAME=$indexed_name, not $RUN_NAME" >&2
        flock -u 9; exec 9>&-
        failed+=("$task-s$seed"); continue
      fi
      run_name="$indexed_name"
    else
      if [[ -n "${RUN_NAME:-}" ]]; then
        run_name="$RUN_NAME"
      else
        RUN_PROFILE="$PROFILE" SEED="$seed" run_name="$(RUN_PROFILE="$PROFILE" SEED="$seed" kit_run_name "$task")"
      fi
      if [[ ! "$run_name" =~ ^[A-Za-z0-9_.-]+$ ]]; then
        echo "[trudi] invalid RUN_NAME for $task seed $seed: $run_name" >&2
        flock -u 9; exec 9>&-
        failed+=("$task-s$seed"); continue
      fi
      mapfile -t legacy_dirs < <(find "$cell_base" -mindepth 1 -maxdepth 1 -type d -name "*_s${seed}" -print)
      legacy_match=""
      if ((${#legacy_dirs[@]})); then
        if [[ -n "${RUN_NAME:-}" ]]; then
          for candidate in "${legacy_dirs[@]}"; do
            [[ "${candidate##*/}" == "$run_name" ]] && legacy_match="$candidate"
          done
        fi
        if [[ -z "$legacy_match" ]]; then
          echo "[trudi] legacy candidates for $task seed $seed are not indexed: ${legacy_dirs[*]}. Set RUN_NAME to the exact existing directory basename; no directory was renamed." >&2
          flock -u 9; exec 9>&-
          failed+=("$task-s$seed"); continue
        fi
      fi
      first_job="$(kit_run_uid)"
    fi
    cell_dir="$cell_base/$run_name"
    if [[ -n "${legacy_match:-}" ]]; then
      cell_dir="$legacy_match"
      identity_existing=1
    fi
    if [[ -e "$cell_dir" && ! -d "$cell_dir" ]]; then
      echo "[trudi] indexed run path is not a directory: $cell_dir" >&2
      flock -u 9; exec 9>&-
      failed+=("$task-s$seed"); continue
    fi
    # Keep the identity lock until admission/capacity succeeds. No cell directory
    # or registry row is created for a refused launch.

    # Resume from the highest numeric checkpoint automatically. A finished cell
    # is skipped; an existing identity with no checkpoint is never restarted fresh.
    checkpoints=()
    if [[ -d "$cell_dir" ]]; then
      mapfile -t checkpoints < <(find "$cell_dir" -maxdepth 1 -type f -name 'model_*.pt' -printf '%f\n' \
        | sed -n 's/^model_\([0-9][0-9]*\)\.pt$/\1/p' | sort -n)
    fi
    resume_args=(--run-dir "$cell_dir")
    if ((${#checkpoints[@]})); then
      ckpt="${checkpoints[-1]}"
      resume_args+=(--resume "$cell_dir/model_${ckpt}.pt" --legacy-eval-resume)
    elif [[ -f "$cell_dir/model_final.pt" ]]; then
      echo "[trudi] $task seed $seed already complete; skipping"
      flock -u 9; exec 9>&-
      continue
    elif [[ "$identity_existing" == 1 ]]; then
      echo "[trudi] existing indexed run $cell_dir has no numeric checkpoint; refusing a fresh leg" >&2
      flock -u 9; exec 9>&-
      failed+=("$task-s$seed"); continue
    fi
    if ! python -u scripts/train_trudi_mjlab.py "$task" --config "$config" --profile "$PROFILE" \
        --device "$DEVICE" --seed "$seed" --eval-preflight-only "${resume_args[@]}"; then
      echo "[trudi] eval admission refused for $task seed $seed; identity was not registered" >&2
      flock -u 9; exec 9>&-
      failed+=("$task-s$seed"); continue
    fi
    if [[ -z "$envs" ]]; then
      if ! envs="$(resolve_capacity "$task" "$config" "${resume_args[@]}" --seed "$seed")"; then
        echo "[trudi] no feasible capacity for $task seed $seed" >&2
        flock -u 9; exec 9>&-
        failed+=("$task-s$seed")
        continue
      fi
    fi
    mkdir -p "$cell_dir"
    if ((${#matching_rows[@]} == 0)); then
      if [[ ! -f "$registry" ]]; then
        printf 'seed\trun name\tfirst job\n' > "$registry"
      fi
      printf '%s\t%s\t%s\n' "$seed" "$run_name" "$first_job" >> "$registry"
    fi
    flock -u 9
    exec 9>&-
    echo "[trudi] $task capacity: $envs environments"
    # One task failing must not cost the remaining tasks in an unattended campaign.
    # Per-cell, so the seed and the terrain are both in the name and in the group.
    # The profile is §4.5 metadata, not a name token: it rides the group's profile
    # slot (via RUN_PROFILE) and the profile: tag, not a suffix glued outside the
    # grammar (H-E31).
    name_args=(--run-name "$run_name")
    if declare -F kit_run_name >/dev/null; then
      RUN_PROFILE="$PROFILE" SEED="$seed" kit_export_wandb_fields "$task"
      export WANDB_RUN_GROUP WANDB_TAGS
    fi
    if ! python -u scripts/train_trudi_mjlab.py "$task" --config "$config" --profile "$PROFILE" \
        --device "$DEVICE" --num-envs "$envs" --seed "$seed" \
        "${video_args[@]}" \
        "${name_args[@]}" "${minibatch_args[@]}" "${audit_args[@]}" \
        "${iteration_args[@]}" "${resume_args[@]}" --wandb; then
      echo "[trudi] task failed: $task seed $seed" >&2
      failed+=("$task-s$seed")
    fi
  done
done

if ((${#failed[@]})); then
  echo "[trudi] failed tasks: ${failed[*]}" >&2
  exit 1
fi
echo "[trudi] campaign complete: $TASKS"
