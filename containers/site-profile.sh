#!/usr/bin/env bash
# Shared site selection. Scheduler resolution needs no runtime or cluster access.
scaldp_grid_receipt_paths() {
  local host="${LOGS:?grid requires LOGS}/receipts" container=/workspace/logs/receipts
  if [[ -r "${REPO:?grid requires REPO}/.scaldp-receipts/runtime-evidence.json" ]]; then
    host="$REPO/.scaldp-receipts" container=/workspace/.scaldp-receipts
  fi
  printf '%s\t%s\n' "$host" "$container"
}

scaldp_site_resources() {
  SITE="${SITE:-kit}"
  case "$SITE" in
    kit)
      SITE_GRES="${KIT_GRES:-${GRES:-gpu:1}}" SITE_CPUS="${KIT_CPUS:-${CPUS:-24}}"
      SITE_ACCOUNT="${KIT_ACCOUNT:-${ACCOUNT:-}}" SITE_EXCLUDE="${EXCLUDE:-uc3n082,uc3n088}"
      ;;
    kisski)
      SITE_GRES="${KISSKI_GRES:-gpu:1}" SITE_CPUS="${KISSKI_CPUS:-16}"
      SITE_ACCOUNT="${KISSKI_ACCOUNT:-kisski-agxcave}" SITE_EXCLUDE=""
      ;;
    external)
      # An outside Slurm + Apptainer cluster. Every value comes from the one
      # operator-edited file, site.env at the repository root.
      scaldp_external_site_file || return $?
      SITE_GRES="${SITE_GRES:-gpu:1}" SITE_CPUS="${SITE_CPUS:-24}"
      SITE_ACCOUNT="${SITE_ACCOUNT:-}" SITE_EXCLUDE="${SITE_EXCLUDE:-}"
      PARTITION="${PARTITION:-${SITE_PARTITION:-}}"
      export PARTITION SITE_MEM="${SITE_MEM:-}" SITE_SBATCH_EXTRA="${SITE_SBATCH_EXTRA:-}"
      ;;
    *) echo "unknown launch site: $SITE (expected kit, kisski or external)" >&2; return 2 ;;
  esac
  export SITE SITE_GRES SITE_CPUS SITE_ACCOUNT SITE_EXCLUDE
}

# Load REPO/site.env once per shell. It is plain shell assignments; the job
# re-reads it on the compute node, so a site that drops submit-time exports
# still sees the same values.
scaldp_external_site_file() {
  local file="${SCALDP_SITE_FILE:-${REPO:?external site needs REPO}/site.env}"
  [[ -f "$file" ]] || { echo "external site: missing site file $file" >&2; return 2; }
  set -a
  # shellcheck source=/dev/null
  source "$file" || { local status=$?; set +a; return "$status"; }
  set +a
}

scaldp_site_init() {
  scaldp_site_resources || return $?
  local root="${REPO:?site profile requires REPO}"
  if [[ "$SITE" == kisski ]]; then
    # Reconstruct in the job: this site need not preserve submit-shell exports.
    source "$root/containers/kisski-env.sh" || return $?
    WANDB_KEY_FILE="${WANDB_KEY_FILE:-/dev/null}"
  elif [[ "$SITE" == external ]]; then
    # site.env names the scratch root; kit-env.sh then needs no ws_find. The
    # W&B key comes only from WANDB_API_KEY, never from a file.
    BASE="${SITE_SCRATCH:?site.env must set SITE_SCRATCH}"
    SIF="${SIF:-$BASE/scaldp.sif}" LOGS="${LOGS:-$BASE/scaldp-logs}" CACHE="${CACHE:-$BASE/cache}"
    # One Warp kernel cache per array cell: cells that start together on a cold
    # shared cache race on its precompiled headers (proof smoke 7788481, cells 0/2).
    [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || CACHE="$CACHE/cell-$SLURM_ARRAY_TASK_ID"
    WANDB_KEY_FILE=/dev/null
    [[ -z "${SITE_TMPDIR:-}" ]] || TMPDIR="$SITE_TMPDIR"
    if [[ -n "${SITE_RUNTIME_SETUP:-}" ]]; then
      eval "$SITE_RUNTIME_SETUP" || { echo "external site: SITE_RUNTIME_SETUP failed" >&2; return 2; }
    fi
    export BASE SIF LOGS CACHE
  fi
  # Also defines shared W&B mode functions. KISSKI paths/mode are already set.
  source "$root/containers/kit-env.sh" || return $?
  export RUN_SITE="$SITE"
}

# Refuse site-specific shell recipes before they can execute KIT workspace calls.
scaldp_campaign_source() {
  local file="$1"
  if [[ "${SITE:-kit}" != kit ]] && grep -q 'ws_find' "$file"; then
    echo "${SITE^^} refuses KIT-only ws_find campaign: $file; use a site-neutral campaign" >&2
    return 2
  fi
  set -a
  source "$file" || { local status=$?; set +a; return "$status"; }
  set +a
}

# Match the declared physical robot before runtime setup or trainer defaults.
scaldp_validate_tasks() {
  (( $# )) || { echo 'campaign must declare a task before runtime' >&2; return 2; }
  local declared="${ROBOT:-}" task actual
  if [[ "${SITE:-kit}" == kisski && -z "$declared" ]]; then
    echo 'KISSKI campaign must declare ROBOT (g1, go2 or ant)' >&2; return 2
  fi
  for task in "$@"; do
    case "$task" in
      Unitree-Go2-*) actual=go2 ;;
      Unitree-G1-*) actual=g1 ;;
      Ant-Flat) actual=ant ;;
      *) echo "unknown robot/task before runtime: $task" >&2; return 2 ;;
    esac
    declared="${declared:-$actual}"
    [[ "$actual" == "$declared" ]] || { echo "robot/task mismatch: ROBOT=$declared task=$task" >&2; return 2; }
  done
  export ROBOT="$declared"
  printf '[managed-admission] site=%s robot=%s tasks=%s\n' "${SITE:-kit}" "$ROBOT" "$*"
}

# Replays a checked-in campaign even when Slurm strips submission exports.
# Optional target/name arguments are the bounded native continuation interface.
scaldp_job_load() {
  local -a job_args=("$@")
  local snapshot_at=-1 site_at=-1 prefix index snapshot_sif_set=0 snapshot_sif=""
  for index in 3 4 5 6 7 8; do
    if [[ "${job_args[index]:-}" == --scaldp-route-snapshot ]]; then
      snapshot_at="$index"
      break
    fi
    if [[ "${job_args[index]:-}" == --scaldp-site-snapshot ]]; then
      site_at="$index"
      break
    fi
  done
  # Every other managed campaign carries only its scheduler pair, so a site
  # that strips submit exports still sees the PARTITION and TIME it ran with.
  if (( site_at >= 0 )); then
    case "$site_at" in 3|4|5|8) ;; *) echo 'managed job: site snapshot follows an unsupported argument form' >&2; return 2 ;; esac
    (( ${#job_args[@]} == site_at + 3 )) || { echo 'managed job: malformed site snapshot argument count' >&2; return 2; }
    [[ "${job_args[site_at+1]}" =~ ^[A-Za-z0-9_:,-]+$ ]] || { echo 'managed job: site snapshot PARTITION is malformed' >&2; return 2; }
    [[ "${job_args[site_at+2]}" =~ ^([0-9]+-)?[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]$ ]] || { echo 'managed job: site snapshot TIME is malformed' >&2; return 2; }
    export PARTITION="${job_args[site_at+1]}" TIME="${job_args[site_at+2]}"
    set -- "${job_args[@]:0:site_at}"
  fi
  if (( snapshot_at >= 0 )); then
    case "$snapshot_at" in 3|4|5|8) ;; *) echo 'managed job: route snapshot follows an unsupported argument form' >&2; return 2 ;; esac
    (( ${#job_args[@]} == snapshot_at + 9 || ${#job_args[@]} == snapshot_at + 10 )) || { echo 'managed job: malformed route snapshot argument count' >&2; return 2; }
    local snapshot_num_envs="${job_args[snapshot_at+1]}"
    local snapshot_array="${job_args[snapshot_at+2]}"
    local snapshot_partition="${job_args[snapshot_at+3]}"
    local snapshot_time="${job_args[snapshot_at+4]}"
    local snapshot_trudi_kd="${job_args[snapshot_at+5]}"
    local snapshot_trudi_am="${job_args[snapshot_at+6]}"
    local snapshot_gaussian_kd="${job_args[snapshot_at+7]}"
    local snapshot_gaussian_am="${job_args[snapshot_at+8]}"
    if (( ${#job_args[@]} == snapshot_at + 10 )); then
      snapshot_sif_set=1
      snapshot_sif="${job_args[snapshot_at+9]}"
      [[ -z "$snapshot_sif" || "$snapshot_sif" == /* ]] || { echo 'managed job: route snapshot SIF must be an absolute path' >&2; return 2; }
    fi
    [[ "$snapshot_num_envs" == 2048 || "$snapshot_num_envs" == 4096 ]] || { echo 'managed job: route snapshot NUM_ENVS must be 2048 or 4096' >&2; return 2; }
    [[ "$snapshot_array" =~ ^[0-9]+(-[0-9]+(:[1-9][0-9]*)?)?(,[0-9]+(-[0-9]+(:[1-9][0-9]*)?)?)*(%[1-9][0-9]*)?$ ]] || { echo 'managed job: route snapshot ARRAY is malformed' >&2; return 2; }
    [[ "$snapshot_partition" =~ ^[A-Za-z0-9_:-]+$ ]] || { echo 'managed job: route snapshot PARTITION is malformed' >&2; return 2; }
    [[ "$snapshot_time" =~ ^([0-9]+-)?[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]$ ]] || { echo 'managed job: route snapshot TIME is malformed' >&2; return 2; }
    if [[ -n "$snapshot_trudi_kd$snapshot_trudi_am$snapshot_gaussian_kd$snapshot_gaussian_am" ]]; then
      case "$snapshot_trudi_kd" in 0.005|0.01|0.02) ;; *) echo 'managed job: route snapshot has invalid TruDi KD lambda' >&2; return 2 ;; esac
      case "$snapshot_trudi_am" in 0.1|1.0|10.0) ;; *) echo 'managed job: route snapshot has invalid TruDi AM lambda' >&2; return 2 ;; esac
      case "$snapshot_gaussian_kd" in 0.005|0.01|0.02) ;; *) echo 'managed job: route snapshot has invalid Gaussian KD lambda' >&2; return 2 ;; esac
      case "$snapshot_gaussian_am" in 0.1|1.0|10.0) ;; *) echo 'managed job: route snapshot has invalid Gaussian AM lambda' >&2; return 2 ;; esac
    fi
    export NUM_ENVS="$snapshot_num_envs" ARRAY="$snapshot_array"
    export PARTITION="$snapshot_partition" TIME="$snapshot_time"
    if [[ -n "$snapshot_trudi_kd$snapshot_trudi_am$snapshot_gaussian_kd$snapshot_gaussian_am" ]]; then
      export H1A_TRUDI_KD_LAMBDA="$snapshot_trudi_kd" H1A_TRUDI_AM_LAMBDA="$snapshot_trudi_am"
      export H1A_GAUSSIAN_KD_LAMBDA="$snapshot_gaussian_kd" H1A_GAUSSIAN_AM_LAMBDA="$snapshot_gaussian_am"
    fi
    prefix="$snapshot_at"
    set -- "${job_args[@]:0:prefix}"
  fi
  [[ $# -eq 3 || $# -eq 4 || $# -eq 5 || $# -eq 8 ]] || { echo 'managed job: expected SITE SLUG REPO [TARGET [RUN_NAME [SOURCE MJLAB INPUT]]] [--scaldp-route-snapshot NUM_ENVS ARRAY PARTITION TIME [four H1A lambdas [SIF]] | --scaldp-site-snapshot PARTITION TIME]' >&2; return 2; }
  local requested_site="$1" slug="$2" root="$3" target="${4:-}" name="${5:-}"
  [[ "$requested_site" != external ]] || REPO="$root"
  SITE="$requested_site"; scaldp_site_resources || return $?
  [[ "$slug" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$ ]] || { echo 'managed job: invalid campaign slug' >&2; return 2; }
  [[ "$root" == /* && -f "$root/containers/kit/campaigns/$slug.env" ]] || { echo "managed job: missing campaign in absolute repo: $root/$slug" >&2; return 2; }
  REPO="$root"; export REPO SITE
  # Never let an unrelated submission environment provide a missing task axis.
  unset TASK TERRAINS SEEDS ENTRY_POINT ROBOT RUN_SITE
  scaldp_campaign_source "$root/containers/kit/campaigns/$slug.env" || return $?
  if (( snapshot_sif_set )); then
    SIF="$snapshot_sif"
    export SIF
  fi
  [[ "$REPO" == "$root" && "$SITE" == "$requested_site" && "${CAMPAIGN:-}" == "$slug" && "${RUN_SITE:-$SITE}" == "$SITE" ]] || {
    echo 'managed job: campaign disagrees with explicit site/repo/slug' >&2; return 2;
  }
  if [[ -n "${TASK:-}" ]]; then
    scaldp_validate_tasks "$TASK" || return $?
  elif [[ -n "${TERRAINS:-}" ]]; then
    local -a tasks
    read -r -a tasks <<< "$TERRAINS"
    scaldp_validate_tasks "${tasks[@]}" || return $?
  elif [[ "${ENTRY_POINT:-}" == train* ]]; then
    echo 'managed training campaign has no TASK or TERRAINS; refusing defaults' >&2; return 2
  fi
  [[ -z "$target" ]] || TARGET_UPDATES="$target"
  [[ -z "$name" ]] || RUN_NAME="$name"
  export TARGET_UPDATES RUN_NAME
  if (( $# == 8 )); then
    [[ "$6" =~ ^[0-9a-f]{40}$ && "$7" =~ ^[0-9a-f]{40}$ && "$8" =~ ^[0-9a-f]{64}$ ]] || {
      echo 'managed job: malformed submission provenance pins' >&2; return 2;
    }
    export SCALDP_SOURCE_COMMIT="$6" SCALDP_MJLAB_COMMIT="$7" SCALDP_INPUT_SHA256="$8"
  fi
}
