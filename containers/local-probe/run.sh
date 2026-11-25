#!/usr/bin/env bash
# Workstation construction probe. Production batch scripts never source this file.
set -euo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo 'usage: run.sh kit|kisski IMAGE [ENV_COUNT:1..64, default16]' >&2; exit 2; }
[[ -z "${SLURM_JOB_ID:-}${SLURM_ARRAY_JOB_ID:-}${SLURM_JOBID:-}" ]] || { echo 'local construction probe refuses Slurm jobs' >&2; exit 2; }
site="$1"; image="$2"; count="${3:-16}"
[[ "$site" == kit || "$site" == kisski ]] || { echo 'unknown probe site' >&2; exit 2; }
[[ "$count" =~ ^[1-9][0-9]?$ ]] && (( count <= 64 )) || { echo 'probe env count must be 1..64' >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; export REPO
export LOCAL_PROBE_ROOT="$REPO/containers/local-probe" LOCAL_PROBE_ACTIVE=1
export LOCAL_PROBE_NUM_ENVS="$count" LOCAL_PROBE_SITE="$site" LAUNCH_LOCAL_IMAGE="$image"
export LOCAL_PROBE_PODMAN="$(command -v podman)"
LOCAL_PROBE_IMAGE_ID="$("$LOCAL_PROBE_PODMAN" image inspect --format '{{.Id}}' "$image")"; export LOCAL_PROBE_IMAGE_ID
export PATH="$LOCAL_PROBE_ROOT:$PATH"
source "$REPO/containers/site-profile.sh"
scaldp_job_load "$site" 2026-10-16-go2-depth-stairs-smoke "$REPO"
# Keep source/native/input identity while recording separate local probe settings.
source "$REPO/containers/kit-go2-depth-stairs-common.sh"
pins="$(kit_go2_depth_stairs_resolve_provenance "$REPO")"
read -r SCALDP_SOURCE_COMMIT SCALDP_MJLAB_COMMIT SCALDP_INPUT_SHA256 <<< "$pins"
export SCALDP_SOURCE_COMMIT SCALDP_MJLAB_COMMIT SCALDP_INPUT_SHA256
export SCALDP_COMMIT="$SCALDP_SOURCE_COMMIT" SCALDP_WORKING_COMMIT="$SCALDP_SOURCE_COMMIT"
# Overrides exist only in this workstation entrypoint, AFTER recipe admission.
# Standard train.sbatch reloads 4096/provenance=1 and never reads probe arguments.
export NUM_ENVS="$count" WANDB_MODE=offline WANDB_KEY_FILE=/dev/null
export DEPTH_STAIRS_PROVENANCE=0 TARGET_UPDATES=1 SCALDP_DEPTH_SMOKE_WITNESSES=
export BASE="$REPO/logs/herdr-scratch/launch/probe-$site"
export LOGS="$BASE/logs" CACHE="$BASE/cache" SIF="$BASE/local-image.sif"
export RUN_NAME="go2-depth.g1cmd.probe.ppo-stairs-uniformnoise-s0-local-${site}-$$"
export LOCAL_PROBE_EVIDENCE="$BASE/evidence-$RUN_NAME"
mkdir -p "$LOGS" "$CACHE" "$LOCAL_PROBE_EVIDENCE"
printf 'LOCAL_PROBE site=%s task=%s num_envs=%s wandb=offline image=%s image_id=%s source=%s evidence=%s\n' "$site" "$TASK" "$count" "$image" "$LOCAL_PROBE_IMAGE_ID" "$SCALDP_SOURCE_COMMIT" "$LOCAL_PROBE_EVIDENCE"
source "$REPO/containers/managed-ppo.sh"
scaldp_managed_ppo
