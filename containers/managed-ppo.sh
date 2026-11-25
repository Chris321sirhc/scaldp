#!/usr/bin/env bash
# Native PPO admission adapter; the producer owns its run directory and resume.
scaldp_managed_ppo() {
  [[ "${RUN_ALGO:-}" == ppo ]] || { echo 'managed native PPO requires RUN_ALGO=ppo' >&2; return 2; }
  [[ -f "$REPO/$CONFIG" ]] || { echo "missing camera PPO evaluation intent: $CONFIG" >&2; return 2; }
  source "$REPO/containers/kit-naming.sh"
  [[ "$RUN_PURPOSE" != none ]] || RUN_PURPOSE=""
  RUN_NAME="${RUN_NAME:-$(kit_run_name "$TASK")}"
  local -a native_args=(--eval-preflight "/workspace/configs/${CONFIG#configs/}")
  if [[ -n "${TARGET_UPDATES:-}" ]]; then
    [[ "$TARGET_UPDATES" =~ ^[1-9][0-9]{0,3}$ ]] && (( TARGET_UPDATES <= 5087 )) || {
      echo 'native PPO target must be 1..5087 cumulative updates' >&2; return 2;
    }
    native_args+=(--agent.max-iterations="$TARGET_UPDATES")
  fi
  [[ -z "${ROLLOUT_STEPS:-}" ]] || native_args+=(--agent.num-steps-per-env="$ROLLOUT_STEPS")
  if [[ "${DEPTH_STAIRS_PROVENANCE:-0}" == 1 ]]; then
    [[ "$TASK" == Unitree-Go2-Stairs-G1Cmd-Depth && "$SEED" == 0 && "${NUM_ENVS:-}" == 4096 && "${ROLLOUT_STEPS:-}" == 24 ]] || {
      echo 'depth stairs producer identity requires camera task, seed 0, 4096 envs and rollout 24' >&2; return 2;
    }
    case "${SCALDP_DEPTH_SMOKE_WITNESSES:-0}" in
      1) export SCALDP_DEPTH_SMOKE_WITNESSES=1 ;;
      0) export SCALDP_DEPTH_SMOKE_WITNESSES= ;;
      *) echo 'invalid SCALDP_DEPTH_SMOKE_WITNESSES, must be unset, 0, or 1' >&2; return 2 ;;
    esac
    source "$REPO/containers/kit-go2-depth-stairs-common.sh"
    local pins source_pin mjlab_pin input_pin var value
    pins="$(kit_go2_depth_stairs_resolve_provenance "$REPO")" || return 2
    read -r source_pin mjlab_pin input_pin <<< "$pins"
    for var in SCALDP_SOURCE_COMMIT SCALDP_COMMIT SCALDP_WORKING_COMMIT; do
      value="${!var:-}"
      [[ -z "$value" || "$value" == "$source_pin" ]] || { echo "mismatched $var" >&2; return 2; }
    done
    [[ -z "${SCALDP_MJLAB_COMMIT:-}" || "$SCALDP_MJLAB_COMMIT" == "$mjlab_pin" ]] &&
    [[ -z "${SCALDP_INPUT_SHA256:-}" || "$SCALDP_INPUT_SHA256" == "$input_pin" ]] || { echo 'mismatched native producer pins' >&2; return 2; }
    export SCALDP_SOURCE_COMMIT="$source_pin" SCALDP_COMMIT="$source_pin" SCALDP_WORKING_COMMIT="$source_pin"
    export SCALDP_MJLAB_COMMIT="$mjlab_pin" SCALDP_INPUT_SHA256="$input_pin"
  fi
  export RUN_ALGO SEED NUM_ENVS RUN_PURPOSE RUN_PROFILE RUN_NAME RUN_CAMPAIGN="$CAMPAIGN"
  # ARGS retains the existing campaign word-splitting convention.
  exec bash "$REPO/containers/kit-run.sh" "$TASK" "${native_args[@]}" $ARGS
}
