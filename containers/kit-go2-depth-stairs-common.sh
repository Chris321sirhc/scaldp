#!/usr/bin/env bash
# Shared online identity for new Go2 depth stairs recipes. Source this helper,
# then call kit_go2_depth_stairs_init TASK ENTRYPOINT MODULE... before launch.

kit_go2_depth_stairs_input_sha256() (
  local root="$1"
  cd -- "$root" || exit 2
  local -a inputs=(
    containers/kit/train.sbatch containers/kit/submit.sh containers/managed-ppo.sh containers/kit-run.sh
    containers/site-profile.sh containers/kit-launch-common.sh containers/kit-preflight.sh
    containers/kit-env.sh containers/kisski-env.sh containers/kit-naming.sh
    containers/kit-go2-depth-stairs-common.sh
    containers/kit/campaigns/2026-10-16-go2-depth-stairs-smoke.env
    containers/kit/campaigns/2026-10-16-launch-route-smoke.env
    configs/trudi/managed_go2_depth_ppo_intent.yaml
    eval/configs/suites/go2-native-stairs-v1.yaml
    unitree_rl_mjlab/src/tasks/velocity/config/go2/__init__.py
  )
  local input
  for input in "${inputs[@]}"; do
    [[ -f "$input" ]] || { echo "depth provenance: fixed input is missing: $input" >&2; exit 2; }
  done
  sha256sum -- "${inputs[@]}" | sha256sum | cut -d' ' -f1
)

# A deploy stamp records the reviewed freeze boundary; it is not a source manifest.
kit_go2_depth_stairs_resolve_provenance() {
  local root="$1" top mode type source mjlab gitlink
  if top="$(git -C "$root" rev-parse --show-toplevel 2>/dev/null)" &&
     [[ "$(cd -- "$top" && pwd -P)" == "$(cd -- "$root" && pwd -P)" ]]; then
    source="$(git -C "$root" rev-parse HEAD)" || return 2
    read -r mode type gitlink _ < <(git -C "$root" ls-tree HEAD -- unitree_rl_mjlab)
    [[ "$mode" == 160000 && "$type" == commit && "$gitlink" =~ ^[0-9a-f]{40}$ ]] || {
      echo 'depth provenance: source HEAD has no valid MJLab gitlink' >&2; return 2;
    }
    mjlab="$(git -C "$root/unitree_rl_mjlab" rev-parse HEAD 2>/dev/null)" || {
      echo 'depth provenance: MJLab checkout is unavailable' >&2; return 2;
    }
    [[ "$mjlab" == "$gitlink" ]] || {
      echo 'depth provenance: MJLab HEAD differs from source gitlink' >&2; return 2;
    }
    [[ -z "$(git -C "$root/unitree_rl_mjlab" status --porcelain --untracked-files=all)" ]] || {
      echo 'depth provenance: MJLab checkout is dirty' >&2; return 2;
    }
    [[ -z "$(git -C "$root" status --porcelain --untracked-files=all -- . ':!.venv')" ]] || {
      echo 'depth provenance: source checkout is dirty' >&2; return 2;
    }
  else
    IFS= read -r source < "$root/.scaldp-commit" || {
      echo 'depth provenance: missing .scaldp-commit freeze stamp' >&2; return 2;
    }
    IFS= read -r mjlab < "$root/.scaldp-mjlab-commit" || {
      echo 'depth provenance: missing .scaldp-mjlab-commit freeze stamp' >&2; return 2;
    }
    [[ "$source" =~ ^[0-9a-f]{40}$ && "$mjlab" =~ ^[0-9a-f]{40}$ ]] || {
      echo 'depth provenance: malformed freeze stamp' >&2; return 2;
    }
  fi
  printf '%s %s %s\n' "$source" "$mjlab" "$(kit_go2_depth_stairs_input_sha256 "$root")"
}

# Public consumer API: root followed by expected source, MJLab, and input pins.
kit_go2_depth_stairs_verify_provenance() {
  local actual
  [[ $# -eq 4 ]] || { echo 'depth provenance: root and three expected pins are required' >&2; return 2; }
  actual="$(kit_go2_depth_stairs_resolve_provenance "$1")" || return 2
  [[ "$2 $3 $4" =~ ^[0-9a-f]{40}[[:space:]][0-9a-f]{40}[[:space:]][0-9a-f]{64}$ ]] || {
    echo 'depth provenance: malformed expected pins' >&2; return 2;
  }
  [[ "$actual" == "$2 $3 $4" ]] || {
    echo 'depth provenance: deployed pins do not match expected values' >&2; return 2;
  }
}

kit_go2_depth_stairs_init() {
  local task="${1:-}" entrypoint="${2:-}" expected_group
  shift 2 2>/dev/null || { echo "depth stairs init: task and entry point are required" >&2; return 2; }
  [[ "$task" == Unitree-Go2-Stairs-G1Cmd-Depth ]] || {
    echo "depth stairs init: unsupported task '$task'" >&2; return 2;
  }
  [[ "${RUN_ALGO:-}" == ppo || "${RUN_ALGO:-}" == trudi-base ]] || {
    echo "depth stairs init: RUN_ALGO must be ppo or trudi-base" >&2; return 2;
  }
  [[ -n "$entrypoint" && $# -gt 0 && -n "${REPO:-}" ]] || {
    echo "depth stairs init: entry point, preflight modules, and REPO are required" >&2; return 2;
  }

  if [[ "${SITE:-kit}" == kisski ]]; then
    export RUN_PROFILE=go2-depth RUN_SITE=kisski
    # In-job site defaults; KISSKI does not propagate the submit environment.
    source "$REPO/containers/kisski-env.sh"
  else
    export RUN_PROFILE=go2-depth RUN_SITE=kit WANDB_MODE=online
  fi
  # shellcheck source=/dev/null
  source "$REPO/containers/kit-launch-common.sh"
  kit_launch_init "$@" || return $?
  [[ ( "$WANDB_MODE" == online && -n "${WANDB_API_KEY:-}" ||
        "${SITE:-kit}" == kisski && "$WANDB_MODE" == offline ) &&
     -n "${WANDB_PROJECT:-}" && -n "${WANDB_ENTITY:-}" ]] || {
    echo "depth stairs init: online W&B credentials and account settings are required" >&2
    return 2
  }
  kit_log_args "$entrypoint" || return $?
  kit_export_wandb_fields "$task" || return $?
  expected_group="$(
    export RUN_PROFILE=go2-depth RUN_TERRAIN=stairs RUN_MODE=uniformnoise
    kit_export_wandb_fields "$task" || exit $?
    printf '%s' "$WANDB_RUN_GROUP"
  )" || return $?
  [[ "$WANDB_RUN_GROUP" == "$expected_group" && ",${WANDB_TAGS}," == *,robot:go2-depth,* && \
     ",${WANDB_TAGS}," == *,profile:go2-depth,* && ",${WANDB_TAGS}," == *,task:${task},* ]] || {
    echo "depth stairs init: generated W&B group or tags do not match the depth identity" >&2
    return 2
  }
  kit_go2_depth_stairs_require_env WANDB_MODE "$WANDB_MODE" &&
    kit_go2_depth_stairs_require_env WANDB_PROJECT "$WANDB_PROJECT" &&
    kit_go2_depth_stairs_require_env WANDB_ENTITY "$WANDB_ENTITY" || return $?
  if [[ "$WANDB_MODE" == online ]]; then
    kit_go2_depth_stairs_require_env WANDB_API_KEY "$WANDB_API_KEY"
  fi
}

kit_go2_depth_stairs_require_env() {
  local name="$1" value="$2" i
  for ((i = 0; i + 1 < ${#KIT_WANDB_ENV[@]}; i++)); do
    [[ "${KIT_WANDB_ENV[i]}" == --env && \
       "${KIT_WANDB_ENV[i+1]}" == "$name=$value" ]] && return 0
  done
  echo "depth stairs init: launch-common did not forward $name" >&2
  return 2
}

# Print a shell-quoted command for logs. Execution must use the original array.
# Only Apptainer's two-argument --env form is supported for this secret.
kit_go2_depth_stairs_log_command() {
  local i=0 arg part output=
  local -a argv=("$@")
  local -a safe=()
  while ((i < ${#argv[@]})); do
    arg="${argv[i]}"
    if [[ "$arg" == --env && $((i + 1)) -lt ${#argv[@]} ]]; then
      local value="${argv[i+1]}"
      if [[ "$value" == WANDB_API_KEY=* ]]; then
        safe+=(--env WANDB_API_KEY=REDACTED)
        ((i += 2)); continue
      fi
      if [[ "$value" == *WANDB_API_KEY* ]]; then
        echo 'depth stairs logging: unsupported WANDB_API_KEY argument form' >&2
        return 2
      fi
      safe+=("$arg" "$value")
      ((i += 2)); continue
    fi
    if [[ "$arg" == *WANDB_API_KEY* ]]; then
      echo 'depth stairs logging: unsupported WANDB_API_KEY argument form' >&2
      return 2
    fi
    safe+=("$arg")
    ((i += 1))
  done
  for arg in "${safe[@]}"; do
    printf -v part '%q' "$arg"
    output+="${output:+ }$part"
  done
  printf '%s\n' "$output"
}
