#!/bin/bash
# Site profile for KISSKI (GWDG) — the twin of kit-env.sh, sourced before every
# KISSKI launch. Chris, 2026-09-24: "We have a new cluster to first experiment
# on under SSH host kisski (same rules apply as for kit-cluster)".
#
#   source "$(dirname "$0")/kisski-env.sh"       # KISSKI login node / submit shell
#
# SITE-PROFILE CONTRACT. The managed job body selects this profile explicitly.
# It reloads its checked-in campaign from batch-script arguments, so it does
# not depend on submission-shell export propagation.
# The shared environment contract remains: The KIT launchers read the names this file exports
# (BASE REPO SIF LOGS CACHE KIT_TMPDIR WANDB_* VIDEO_INTERVAL RUN_*), and every
# site value kit-env.sh resolves is `${VAR:-default}`-guarded. A launcher chain
# that sources THIS file first and kit-env.sh second therefore keeps the
# KISSKI values and never calls ws_find — containers/kit/*.sbatch can run on
# either site unedited. containers/kit/submit.sh does exactly that when
# submitted with SITE=kisski.
#
# Site facts: hub `.agent/references/kisski-cluster.md` and
# `planning/research/2026-09-24-kisski-site-survey.md`. The deltas from KIT:
#   - no workspace file system: runs live under $PROJECT (VAST, 3 TiB soft /
#     5 TiB hard); ws_find does not exist on this site.
#   - apptainer is not on PATH: `module load apptainer/1.4.3` (KIT has 1.5.3
#     on PATH without a module).
#   - compute-node egress only with `-C inet` (GWDG proxy, unmeasured):
#     WANDB_MODE defaults to offline; offline runs sync from the login node
#     later. KISSKI_INET=1 makes the submit path add `-C inet`.
#   - partitions kisski (4x A100 80 GB, 22 nodes) and kisski-h100 (4x H100
#     94 GB, 8 nodes), 48 h max each, 12 h site default. Queue estimates from
#     2026-09-24: kisski ~9 h, kisski-h100 ~4.2 days for 1 GPU.
#
# Same Slurm caveat as kit-env.sh: #SBATCH headers are parsed BEFORE the script
# body runs, so nothing here may be duplicated into an #SBATCH line — the
# submit path carries partition/time as plain sbatch CLI options.

# --- run naming ---------------------------------------------------------------
# Same helpers and identity fields as kit-env.sh; grammar and vocabularies:
# docs/reference/run-naming-convention.md.
. "$(dirname "${BASH_SOURCE[0]}")/kit-naming.sh"

RUN_CONTRACT="${RUN_CONTRACT:-cmdv1}"
RUN_ALGO="${RUN_ALGO:-}"        # set by each launcher; no sensible site default
RUN_PURPOSE="${RUN_PURPOSE:-}"  # smoke | probe | cap | repair | resume | warm | abl-<slug>
RUN_KIND="${RUN_KIND:-}"        # ev for an evaluation run; empty for training

# --- account / scheduler -----------------------------------------------------
# -A is optional on KISSKI (kisski-agxcave is the default association), but the
# submit path passes it so a job's billing is explicit. Verify with
# `sacctmgr show user $USER withassoc`.
KISSKI_ACCOUNT="${KISSKI_ACCOUNT:-kisski-agxcave}"
KISSKI_PARTITION="${KISSKI_PARTITION:-kisski}"               # 4x A100 80 GB
KISSKI_ALT_PARTITION="${KISSKI_ALT_PARTITION:-kisski-h100}"  # 4x H100 94 GB; KIT gpu_h100 stays the faster H100 route
KISSKI_TIME="${KISSKI_TIME:-24:00:00}"    # ALWAYS explicit: site default is 12 h, the maximum is 48 h.
KISSKI_GRES="${KISSKI_GRES:-gpu:1}"       # the repo has no multi-GPU path
KISSKI_CPUS="${KISSKI_CPUS:-16}"          # DefCpuPerGPU on the kisski A100 nodes (24 on kisski-h100)
KISSKI_INET="${KISSKI_INET:-0}"           # 1 = the submit path adds `-C inet` (proxy egress, unmeasured)
KISSKI_SMOKE_TIME="${KISSKI_SMOKE_TIME:-00:20:00}"  # wall clock for `submit.sh <slug> smoke`
KISSKI_SMOKE_EXTRA="${KISSKI_SMOKE_EXTRA:-}"  # extra plain sbatch options for the smoke, word-split
                                              # (e.g. --gres=gpu:3g.40gb for a grete:interactive MIG slice)
# CUDA forward compatibility, opt-in (Chris, 2026-09-24): the image's torch is
# cu130 while the site driver is 570.211.01 (CUDA 12.8). Set this to a directory
# holding NVIDIA's forward-compat libcuda.so (cuda-compat-13-0, unpacked under
# $PROJECT/scaldp/cuda-compat-13-0/…/compat) and the smoke binds it at the
# native install path and prepends it to the container's LD_LIBRARY_PATH.
# Empty (the default) changes nothing.
KISSKI_CUDA_COMPAT="${KISSKI_CUDA_COMPAT:-}"

# --- container runtime -------------------------------------------------------
# The login node and the GPU nodes provide apptainer only through the module
# system. This block is best effort ON PURPOSE: a workstation has neither
# apptainer nor module, and this file must stay sourceable there (tests, and
# containers/kit/submit.sh on the submitting shell). A launcher that needs the
# container fails on its own `command -v apptainer` check before the first
# exec, so a silent miss here cannot reach a compute node.
if ! command -v apptainer >/dev/null 2>&1; then
  # Lmod's shell code is not set -u clean and this file gets sourced under
  # `set -euo pipefail`; drop -u for this block only.
  case $- in *u*) __kisski_u_on=1 ;; *) __kisski_u_on=0 ;; esac
  set +u
  if ! type module >/dev/null 2>&1; then
    # A Slurm batch step may not have sourced the profile snippets that define
    # the module function; do what a login shell would have done.
    for __lmod_init in /usr/share/lmod/lmod/init/bash /usr/share/modules/init/bash; do
      if [ -r "$__lmod_init" ]; then
        # shellcheck disable=SC1090
        . "$__lmod_init"
        break
      fi
    done
  fi
  if type module >/dev/null 2>&1; then
    module load apptainer/1.4.3 || true
  fi
  if [ "$__kisski_u_on" = 1 ]; then
    set -u
  fi
  unset __kisski_u_on __lmod_init
fi
if ! command -v apptainer >/dev/null 2>&1; then
  echo "kisski-env: apptainer is not on PATH and 'module load apptainer/1.4.3' did not provide it." >&2
fi

# --- storage -----------------------------------------------------------------
# NO workspace file system: ws_list offers only DONT_USE and ws_find does not
# exist. Runs live under $PROJECT; $HOME is 60 GiB soft and must never hold
# checkpoints.
if [ -z "${BASE:-}" ]; then
  if [ -z "${PROJECT:-}" ]; then
    echo "kisski-env: neither BASE nor \$PROJECT is set." >&2
    echo "kisski-env: KISSKI has no workspace file system; source this on a" >&2
    echo "kisski-env: KISSKI login node, or set BASE=<storage root> explicitly." >&2
    return 1 2>/dev/null || exit 1
  fi
  BASE="$PROJECT/scaldp"
fi

REPO="${REPO:-$BASE}"                     # the run tree; a lane tree overrides REPO at submit
SIF="${SIF:-$BASE/unitree-rl-mjlab-cu126.sif}"  # the KISSKI cu126 image (brief AQ pin:
                                          # torch 2.12.0+cu126, driver 12.8-safe), built per
                                          # docs/current/deploy.md. Overridable; the shared
                                          # KIT image stays at $BASE/unitree-rl-mjlab.sif.
LOGS="${LOGS:-$BASE/scaldp-logs}"         # checkpoints/onnx/tb -> $PROJECT, never $HOME
CACHE="${CACHE:-$BASE/.cache}"            # warp JIT kernel cache -> $PROJECT, never $HOME

# --- provenance --------------------------------------------------------------
# Same contract as kit-env.sh: the cluster tree has no .git, so SCALDP_COMMIT
# comes from the environment first, then from the stamp file the sync step
# writes. Left unset if neither exists (trudi/runner.py::_git_commit then
# records "unavailable" rather than costing a queue slot).
COMMIT_FILE="${COMMIT_FILE:-$REPO/.scaldp-commit}"
if [ -z "${SCALDP_COMMIT:-}" ] && [ -r "$COMMIT_FILE" ]; then
  SCALDP_COMMIT="$(tr -d '[:space:]' < "$COMMIT_FILE")"
  export SCALDP_COMMIT
fi

# Slurm's node-local TMPDIR is not mounted by Apptainer and the env var
# propagates without the directory — the trap that killed KIT job 6292412.
# The name stays KIT_TMPDIR because kit-launch-common.sh binds exactly that
# variable through.
KIT_TMPDIR="${TMPDIR:-}"

# --- logging -----------------------------------------------------------------
# Compute-node egress goes through a GWDG proxy and is only available with
# `-C inet` — unmeasured as of 2026-09-24. Offline capture cannot fail, still
# records metrics, and the login node (which reaches pypi.org) syncs offline
# runs later. An online run needs BOTH KISSKI_INET=1 at submit and an explicit
# WANDB_API_KEY in the environment: this site consults NO key file — never
# cluster_key.key, never wandb.key, nothing in $HOME. (The kit-env.sh
# re-source re-derives its own KIT key-file default — `${VAR:-d}` substitutes
# on empty — but with WANDB_MODE=offline nothing ever consults it.)
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_KEY_FILE="${WANDB_KEY_FILE:-}"

# Same entity/project reasoning as kit-env.sh: offline runs must land beside
# the KIT runs when they are synced, so the defaults stay identical.
WANDB_ENTITY="${WANDB_ENTITY:-chrismitschmiss}"
WANDB_PROJECT="${WANDB_PROJECT:-mjlab}"
TRUDI_WANDB_PROJECT="${TRUDI_WANDB_PROJECT:-$WANDB_PROJECT}"

# Console capture and rollout video density: same numbers and the same full
# derivations as kit-env.sh.
WANDB_CONSOLE="${WANDB_CONSOLE:-off}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-50000000}"

export KISSKI_ACCOUNT KISSKI_PARTITION KISSKI_ALT_PARTITION KISSKI_TIME KISSKI_GRES
export KISSKI_CPUS KISSKI_INET KISSKI_SMOKE_TIME KISSKI_SMOKE_EXTRA KISSKI_CUDA_COMPAT
export BASE REPO SIF LOGS CACHE KIT_TMPDIR
export WANDB_MODE WANDB_KEY_FILE WANDB_PROJECT TRUDI_WANDB_PROJECT
export WANDB_ENTITY WANDB_CONSOLE
export VIDEO_INTERVAL
export RUN_CONTRACT RUN_ALGO RUN_PURPOSE RUN_KIND
