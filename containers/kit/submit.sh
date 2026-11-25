#!/usr/bin/env bash
# The one command a human types:
#
#   containers/kit/submit.sh <slug> train|ppo|eval|verify
# `ppo` uses the existing mjlab PPO launcher and the campaign's TERRAINS/SEEDS.
#
# It refuses a missing campaigns/<slug>.env, sources that .env into THIS
# shell, and runs sbatch plain. It prints the job id (sbatch's own line).
#
# SITE=external reads every scheduler and path value from REPO/site.env (the
# supervisor's cluster; deploy.sh drives it). SITE=kisski targets the KISSKI
# site instead (see kisski-env.sh); on KISSKI
# it also accepts kind `smoke` for containers/kisski/smoke.sbatch:
#
#   SITE=kisski containers/kit/submit.sh <slug> train|eval|verify|smoke
#
# NEVER pass sbatch's export list. The site's user-env retrieval
# requeue-holds any job submitted with one, in every form (four held jobs plus
# four probes, 2026-09-17/18; containers/ant-flat-submit.env header). The
# sourced values also reach KIT through the plain submission environment.
# Site/slug/repo script arguments replay the campaign in the job, including
# on KISSKI where submit exports may be stripped. Campaign hyperparameters
# never go on the sbatch command line. PARTITION and TIME leave the .env as plain CLI
# options, which the site accepts. Off KIT they also ride the script arguments
# (--scaldp-site-snapshot PARTITION TIME), because the job re-sources the .env
# and the submit shell's values are gone there (H-E198).

set -euo pipefail

usage() {
  echo "usage: $(basename "$0") <slug> train|ppo|eval|verify [--dry-run|--test-only]" >&2
  exit 1
}

[[ $# -eq 2 || $# -eq 3 ]] || usage
mode="${3:-submit}"
case "$mode" in submit|--dry-run|--test-only) ;; *) usage ;; esac
slug="$1"
kind="$2"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$here/../.." && pwd)}"; export REPO

source "$here/../site-profile.sh"
SITE="${SITE:-kit}"
scaldp_site_resources
if [[ "$SITE" == kisski ]]; then
  set -a
  source "$here/../kisski-env.sh"
  set +a
fi

campaign_re='^[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+$'
if ! [[ "$slug" =~ $campaign_re ]]; then
  echo "submit.sh: slug '$slug' must match $campaign_re (date-first, lowercase)" >&2
  exit 1
fi

case "$kind" in
  train)  script="$here/train.sbatch"  ;;
  ppo)    script="$here/../kit-train.sbatch" ;;
  eval)   script="$here/eval.sbatch"   ;;
  verify) script="$here/verify.sbatch" ;;
  smoke)
    # Site smoke only: the self-contained containers/kisski/smoke.sbatch,
    # which needs no campaign .env. It exists only on KISSKI; anywhere else
    # this falls through to the same usage error `smoke` always produced.
    if [ "$SITE" = kisski ] && [ -f "$here/../kisski/smoke.sbatch" ]; then
      script="$here/../kisski/smoke.sbatch"
    else
      usage
    fi
    ;;
  *) usage ;;
esac
[ -f "$script" ] || { echo "submit.sh: missing launcher: $script" >&2; exit 1; }

if [ "$kind" != smoke ]; then
  env_file="$here/campaigns/$slug.env"
  if [ ! -f "$env_file" ]; then
    echo "submit.sh: no campaign env: $env_file" >&2
    echo "Available campaigns:" >&2
    if compgen -G "$here/campaigns/*.env" >/dev/null; then
      for f in "$here/campaigns/"*.env; do
        echo "  $(basename "$f" .env)" >&2
      done
    else
      echo "  (none yet - create containers/kit/campaigns/$slug.env, see campaigns/README.md)" >&2
    fi
    exit 1
  fi

  # set -a so a plain KEY=value line in the .env is exported too. The README
  # asks for explicit export; this makes both spellings reach the job.
  scaldp_campaign_source "$env_file"

  if [[ "$SITE" == kisski ]]; then
    PARTITION="${PARTITION:-${KISSKI_PARTITION:-}}"
    TIME="${TIME:-${KISSKI_TIME:-}}"
    export PARTITION TIME
  fi

  missing=()
  for var in PARTITION TIME; do
    [ -n "${!var:-}" ] || missing+=("$var")
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    echo "submit.sh: $env_file must export PARTITION and TIME (the site default is 10 wallclock minutes):" >&2
    printf '  %s\n' "${missing[@]}" >&2
    exit 1
  fi
fi

scaldp_site_resources
# The acceptance chain is an orchestration consumer of managed native legs.
if [[ "$kind" == train && "${SCALDP_SMOKE_CHAIN:-0}" == 1 && "$SITE" == kit ]]; then
  script="$here/../kit-go2-depth-stairs-smoke.sbatch"
fi
sbatch_args=(--job-name="$kind-$slug" --chdir="${REPO:-$(cd "$here/../.." && pwd)}"
             --gres="$SITE_GRES" --cpus-per-task="$SITE_CPUS")
if [[ -n "$SITE_ACCOUNT" ]]; then sbatch_args+=(--account="$SITE_ACCOUNT"); fi
if [ "$kind" = smoke ]; then
  # The smoke carries its own values: partition from kisski-env.sh, and the
  # 20-minute wall the brief allows for one site-validation job. Extra plain
  # sbatch options ride KISSKI_SMOKE_EXTRA, word-split like the campaign ARGS
  # convention — e.g. a MIG --gres=gpu:3g.40gb for grete:interactive, or a
  # --qos probe.
  sbatch_args+=(--partition="${KISSKI_PARTITION:?SITE=kisski must resolve KISSKI_PARTITION (source kisski-env.sh)}"
                --time="${KISSKI_SMOKE_TIME:-00:20:00}")
  # shellcheck disable=SC2086
  sbatch_args+=(${KISSKI_SMOKE_EXTRA:-})
else
  sbatch_args+=(--partition="$PARTITION" --time="$TIME")
fi
if [ "$kind" != verify ] && [ "$kind" != smoke ]; then
  # Every train/eval job is an array of at least one cell, so per-cell
  # overrides and the %A_%a output names behave the same in every campaign.
  sbatch_args+=(--array="${ARRAY:-0-0}")
fi

# KIT only: train and eval jobs record MuJoCo clips over EGL, and EGL fails on
# uc3n082 and uc3n088 (H-E44; hub .agent/references/kit-cluster.md, "Known bad
# node"; the check job 7371687_0 on uc3n104 wrote its clip). The exclusion
# rides the command line, not an #SBATCH line in the launcher, because the
# same launchers serve KISSKI, which has no such nodes. dev_gpu_h100 is uc3n082
# alone, so a render smoke there cannot schedule; use gpu_h100_short.
if [[ -n "$SITE_EXCLUDE" ]] && { [[ "$kind" == train || "$kind" == eval || "$kind" == ppo ]]; }; then
  sbatch_args+=(--exclude="$SITE_EXCLUDE")
fi

# KISSKI only: -A is optional there (kisski-agxcave is the default
# association), but passing it keeps a job's billing explicit, and compute
# egress needs the inet feature until a probe says otherwise.
if [ "$SITE" = kisski ]; then
  if [ "${KISSKI_INET:-0}" = 1 ]; then
    sbatch_args+=(-C inet)
  fi
fi

# external only: site.env may ask for host memory and raw scheduler options
# (e.g. a --qos or a -C feature). Word-split like the campaign ARGS convention.
if [ "$SITE" = external ]; then
  # A TruDi update takes ~100 s on an H100 and the trainer stops only after the
  # current one, so TERM must come well before the limit (header default: 60 s).
  [[ "$kind" != train ]] || sbatch_args+=(--signal=B:TERM@"${SITE_TERM_SECONDS:-300}")
  [ -z "${SITE_MEM:-}" ] || sbatch_args+=(--mem="$SITE_MEM")
  # shellcheck disable=SC2206
  sbatch_args+=(${SITE_SBATCH_EXTRA:-})
fi

# No export flag, ever - see the header.
job_args=()
if [[ "$kind" != smoke ]]; then
  job_args=("$SITE" "$slug" "${REPO:-$(cd "$here/../.." && pwd)}")
fi
if [[ "$kind" == train && "${DEPTH_STAIRS_PROVENANCE:-0}" == 1 ]]; then
  source "$REPO/containers/kit-go2-depth-stairs-common.sh"
  pins="$(kit_go2_depth_stairs_resolve_provenance "$REPO")" || exit 2
  read -r source_pin mjlab_pin input_pin <<< "$pins"
  job_args+=("" "" "$source_pin" "$mjlab_pin" "$input_pin")
fi
# The shared Go2 depth campaigns accept operator choices at submit time. Their
# job scripts replay the checked-in campaign, but a site may not preserve the
# submit shell's environment. Pass a small, validated snapshot as script args;
# pass no scheduler environment-transfer option (which KIT requeue-holds).
if [[ "$SITE" == kit || "$SITE" == kisski || "$SITE" == external ]]; then
  case "$slug" in
    2026-10-17-go2-depth-final-mixed|2026-10-17-go2-depth-final-smoke|2026-10-18-go2-depth-h1a)
      [[ "$NUM_ENVS" == 2048 || "$NUM_ENVS" == 4096 ]] || {
        echo "submit.sh: NUM_ENVS must be 2048 or 4096 for $slug (got ${NUM_ENVS:-unset})" >&2
        exit 2
      }
      [[ "$ARRAY" =~ ^[0-9]+(-[0-9]+(:[1-9][0-9]*)?)?(,[0-9]+(-[0-9]+(:[1-9][0-9]*)?)?)*(%[1-9][0-9]*)?$ ]] || {
        echo "submit.sh: ARRAY is malformed for $slug (got ${ARRAY:-unset})" >&2
        exit 2
      }
      snapshot_lambdas=("" "" "" "")
      if [[ "$slug" == 2026-10-18-go2-depth-h1a ]]; then
        snapshot_lambdas=(
          "$H1A_TRUDI_KD_LAMBDA" "$H1A_TRUDI_AM_LAMBDA"
          "$H1A_GAUSSIAN_KD_LAMBDA" "$H1A_GAUSSIAN_AM_LAMBDA"
        )
      fi
      if [[ -n "${SIF:-}" && "$SIF" != /* ]]; then
        echo "submit.sh: SIF must be an absolute path when set (got $SIF)" >&2
        exit 2
      fi
      job_args+=(
        --scaldp-route-snapshot
        "$NUM_ENVS" "$ARRAY" "$PARTITION" "$TIME"
        "${snapshot_lambdas[@]}"
        "${SIF:-}"
      )
      ;;
    *)
      # KIT keeps the submit shell's exports (probe 7036809); KISSKI and an
      # external site may not, and the job re-sources a .env whose PARTITION
      # and TIME default to empty (16933678, 16954050). Snapshot the pair.
      if [[ "$SITE" != kit && "$kind" != smoke ]]; then
        job_args+=(--scaldp-site-snapshot "$PARTITION" "$TIME")
      fi
      ;;
  esac
fi
# --chdir makes the launchers' relative --output paths land under REPO, and
# Slurm drops a job whose output directory is missing. Create them only on a
# host that holds REPO: a campaign's REPO is a cluster path, and a dry-run or
# stubbed submit elsewhere must not touch (or partially create) it.
if [[ "$mode" != --dry-run && -d "$REPO" ]]; then
  mkdir -p "$REPO/slurm-logs"
  if [[ "$script" == *kit-go2-depth-stairs-smoke.sbatch ]]; then
    mkdir -p "$REPO/logs/herdr-scratch/go2-depth/slurm"
  fi
fi
if [[ "$mode" == --dry-run ]]; then
  printf 'ROBOT_TASK=%s INTENT=%s SITE=%s\n' "${TASK:-${TERRAINS:-unspecified}}" "${CONFIG:-campaign-args}" "$SITE"
  printf '%q ' sbatch "${sbatch_args[@]}" "$script" "${job_args[@]}"; printf '\n'
elif [[ "$mode" == --test-only ]]; then
  sbatch --test-only "${sbatch_args[@]}" "$script" "${job_args[@]}"
else
  sbatch "${sbatch_args[@]}" "$script" "${job_args[@]}"
fi
