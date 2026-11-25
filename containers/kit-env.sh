#!/bin/bash
# Site profile for bwUniCluster 3.0 (KIT) — sourced by every kit-* script.
# This is the ONE place site constants live. Nothing below is JUWELS-portable:
# that site is retired (data retrieval only), see docs/current/deploy.md.
#
#   source "$(dirname "$0")/kit-env.sh"
#
# Everything is overridable from the environment, so a changed workspace or a
# second image never needs an edit here.
#
# Slurm caveat: #SBATCH headers are parsed BEFORE the script body runs, so an
# .sbatch cannot read these values. The kit-*.sbatch files therefore keep their
# resource directives self-contained and use paths RELATIVE to the submit
# directory — which is why nothing here is duplicated into an #SBATCH line.

# --- run naming ---------------------------------------------------------------
# Pure string helpers, no site state, so they are also usable from an .sbatch body
# and from a workstation. Grammar and vocabularies:
# docs/current/run-naming-convention.md.
. "$(dirname "${BASH_SOURCE[0]}")/kit-naming.sh"

# Identity fields that go into every run name. Overridable per launch, like
# VIDEO_INTERVAL and WANDB_ENTITY below.
#
# RUN_CONTRACT is the COMMAND-contract version, not the observation mode. cmdv1 is
# the corrected contract of 2026-08-14 (lin_vel_y pinned to (0,0), lin_vel_x
# (-1.0, 2.0)); cmdv0 is everything before it, which is T3 and T4 and is exploratory
# prior work under the 2026-08-17 reset line. Diagnosis and the exact deltas:
# docs/continuous/trudi-observation-contract-audit.md.
RUN_CONTRACT="${RUN_CONTRACT:-cmdv1}"
RUN_ALGO="${RUN_ALGO:-}"        # set by each launcher; no sensible site default
RUN_PURPOSE="${RUN_PURPOSE:-}"  # smoke | probe | cap | repair | resume | warm | abl-<slug>
RUN_KIND="${RUN_KIND:-}"        # ev for an evaluation run; empty for training

# --- account / scheduler -----------------------------------------------------
KIT_ACCOUNT="${KIT_ACCOUNT:-ka}"          # Slurm account (the institute's),
                                          # NOT the login name. Verify with
                                          # `sacctmgr show user $USER withassoc`.
KIT_PARTITION="${KIT_PARTITION:-gpu_h100}"   # 72 h wall, H100 94 GB. dev_gpu_h100 = 30 min.
KIT_TIME="${KIT_TIME:-24:00:00}"          # ALWAYS explicit: the site default is 10 MINUTES.
KIT_GRES="${KIT_GRES:-gpu:1}"             # the repo has no multi-GPU path
KIT_CPUS="${KIT_CPUS:-24}"                # matches DefCpuPerGPU on the H100 nodes

# --- storage -----------------------------------------------------------------
# Workspaces EXPIRE (10 d default, 60 d max, 3 extensions) and are NOT backed up.
# Resolved at runtime rather than hardcoded, because re-allocating after an expiry
# hands back a different path.
WS_NAME="${WS_NAME:-scaldp}"
if [ -z "${BASE:-}" ]; then
  if ! BASE="$(ws_find "$WS_NAME" 2>/dev/null)" || [ -z "$BASE" ]; then
    echo "kit-env: no workspace named '$WS_NAME'." >&2
    echo "kit-env: allocate one first, e.g." >&2
    echo "    ws_allocate -r 3 -m <your-mail> $WS_NAME 60" >&2
    echo "kit-env: or set BASE=... explicitly." >&2
    return 1 2>/dev/null || exit 1
  fi
fi

REPO="${REPO:-$HOME/scaldp}"              # rsync'd working tree (the HPC has no git)
SIF="${SIF:-$BASE/unitree-rl-mjlab.sif}"  # built per docs/current/deploy.md (Method A)
LOGS="${LOGS:-$BASE/scaldp-logs}"         # checkpoints/onnx/tb -> workspace, never $HOME
CACHE="${CACHE:-$BASE/.cache}"            # warp JIT kernel cache -> workspace, never $HOME

# $HOME is 500 GB / 5 M inodes and backed up; the workspace is 40 TB and is not.
# Checkpoints are ~1 GB each, so they must never land in $HOME.

# --- provenance --------------------------------------------------------------
# The tree here is an rsync of the working copy with no `.git`, and the site has
# no git binary, so `git rev-parse` cannot answer and every checkpoint records
# `parent_commit: "unavailable"` (trudi/runner.py::_git_commit). That degrades
# provenance silently: a checkpoint that cannot name the code that produced it is
# not reproducible evidence.
#
# SCALDP_COMMIT supplies out-of-band what git cannot. Resolution order is
# environment first (an explicit export always wins), then a stamp file written
# by the rsync step on the workstation — see docs/current/deploy.md. Left unset
# if neither exists: an unrecorded commit degrades provenance, but a launcher
# that dies over it costs a queue slot.
COMMIT_FILE="${COMMIT_FILE:-$REPO/.scaldp-commit}"
if [ -z "${SCALDP_COMMIT:-}" ] && [ -r "$COMMIT_FILE" ]; then
  SCALDP_COMMIT="$(tr -d '[:space:]' < "$COMMIT_FILE")"
  export SCALDP_COMMIT
fi

# Slurm points TMPDIR at node-local scratch (a per-job directory).
# Apptainer does NOT mount that path: the env var propagates into the container
# but the directory behind it does not, so Warp's NVRTC call dies with
# "catastrophic error: cannot open temporary file" the first time it compiles a
# kernel. Every kit-* script must bind it through. Job 6292412 died here.
# Empty off-job, where TMPDIR is /tmp and Apptainer mounts that by default.
KIT_TMPDIR="${TMPDIR:-}"

# --- logging -----------------------------------------------------------------
# Compute nodes DO have direct outbound internet — verified 2026-08-13 by job
# 6288617 on uc3n082 (api.wandb.ai, pypi.org, github.com reachable, no proxy)
# and 2026-09-01 by probe 6762713 on uc2n902 / dev_gpu_a100_il, the uc2 Ice
# Lake generation (same three hosts reachable, no proxy). So training logs to
# wandb live and kit-wandb-sync.sh is only a fallback for runs deliberately
# captured offline. The identity-family launchers dropped their forced-offline
# pins on 2026-09-07 (Chris: online first, offline only when the probe fails).
# The 500M smoke launcher still pins offline: its cells reattach the real
# campaign run ids, so online capture would stream smoke metrics into them.
WANDB_MODE="${WANDB_MODE:-online}"

# A batch job inherits no interactive shell, so an online run needs the key from
# disk. Read it from a file OUTSIDE the repo — never commit a key, and never
# bake one into the image. Only consulted when WANDB_API_KEY is not already set,
# so an exported key still wins (that is how the login-node sync scripts run).
WANDB_KEY_FILE="${WANDB_KEY_FILE:-$HOME/wandb-api-key.key}"
if [ -z "${WANDB_API_KEY:-}" ] && [ -r "$WANDB_KEY_FILE" ]; then
  WANDB_API_KEY="$(tr -d '[:space:]' < "$WANDB_KEY_FILE")"
  export WANDB_API_KEY
fi
# --- where runs land: entity AND project -------------------------------------
# Both algorithms log to ONE place on this site. Supervisor item 1 (2026-08-13)
# asks for the C-TruDi-vs-PPO difference to be visible rather than inferred, and
# wandb overlays runs only within a single entity+project PAIR. The project half
# of that was the only half this block used to name, which was incomplete: the
# entity was whatever the API key defaulted to, and it is now a knob, so both
# halves have to be stated or the comparison silently splits.
#
# ENTITY. `chrismitschmiss` is the team inside the academic org, which carries a
# 200 GB quota against the personal entity's 5 GB. New runs go there.
#
# *** The comparison baselines are NOT there. *** The twelve T5 PPO runs and
# C-TruDi seed 0 (job 6362903) are on the old personal entity's `mjlab`, and nothing
# logged under a different entity can ever be charted against them. Any run that
# has to overlay with those baselines must pin the old entity explicitly:
#
#     WANDB_ENTITY=<old personal entity> sbatch containers/kit-trudi-train.sbatch
#
# RESOLVED 2026-08-21 — the rsync freeze below is lifted and is kept only as the
# reason the rule exists. It applied to C-TruDi seeds 1-2 (job 6369146), which was
# scancel'd before starting on 2026-08-20 (cluster-run-ledger session 18) and is
# terminal. containers/ has since been rsynced freely.
#
# The underlying hazard is permanent and still applies to any future job:
# kit-env.sh resolves at JOB START, not at submit, so rsyncing a changed entity
# while a submitted job is still PENDING splits that campaign across two entities
# and costs the comparison chart. Freeze the rsync, or pin the entity at submit.
#
# rsl_rl reads `WANDB_USERNAME`, not `WANDB_ENTITY`, and passes the result to
# wandb.init explicitly (rsl_rl/utils/wandb_utils.py). That looks like the same
# trap as WANDB_PROJECT below, but it is not: when WANDB_USERNAME is unset it
# passes `entity=None`, and wandb.init ignores an explicit None
# (wandb/sdk/wandb_init.py: `if entity is not None`), so WANDB_ENTITY still wins
# through the normal settings path. Setting WANDB_USERNAME as well would work and
# is not needed. C-TruDi passes no entity at all (trudi/telemetry.py), so the env
# var governs there directly.
WANDB_ENTITY="${WANDB_ENTITY:-chrismitschmiss}"
#
# PROJECT. The name is `mjlab` because that is where the PPO runs actually land,
# and it is NOT negotiable from here: rsl_rl's wandb logger reads
# `cfg["wandb_project"]` and passes it to wandb.init explicitly, so the
# WANDB_PROJECT env var is genuinely ignored on the PPO path. The value comes
# from mjlab's own default (`mjlab/rl/config.py`: `wandb_project: str = "mjlab"`)
# and would have to be overridden per run with `ARGS="--agent.wandb_project=..."`.
# Twelve baseline runs were already logged to `mjlab` before this was noticed, so
# C-TruDi joins them there rather than the reverse. Override per launch for runs
# outside the comparison.
WANDB_PROJECT="${WANDB_PROJECT:-mjlab}"
TRUDI_WANDB_PROJECT="${TRUDI_WANDB_PROJECT:-$WANDB_PROJECT}"

# --- console capture ---------------------------------------------------------
# wandb captures stdout/stderr and uploads it as the run file `output.log`. On a
# 20k-iteration PPO run that file is 41.4 MiB, which is 87% of everything the run
# lists in wandb -- the five rollout clips are 5.9 MiB and the config and metadata
# are 0.1 MiB. It scales at ~2.07 MiB per 1000 iterations (41.4 MiB at 20k,
# 20.1 MiB at 10k), so it is the largest single thing a run uploads and it grows
# with the budget.
#
# It is also duplicated. The same text is already in slurm-logs/<job>.out on the
# cluster and in the run directory on scratch, and it has never been read through
# the wandb UI -- comparing runs is done on the metric panel and the video, which
# is what the evidence rule is about. `off` disables the capture rather than
# deleting the file afterwards, so nothing is uploaded and nothing is written
# into an offline run directory for kit-wandb-sync.sh to push later.
#
# Set WANDB_CONSOLE=auto for a run you need the wandb-side console for; the
# stdout itself is unaffected either way.
WANDB_CONSOLE="${WANDB_CONSOLE:-off}"

# --- rollout video cadence ----------------------------------------------------
# The v2 training-video path triggers on TRANSITIONS, not on the recorder's own
# step counter: unitree_rl_mjlab/src/envs/training_video.py:43-45 fires when
# (step * stride) // interval crosses a boundary (stride = num_envs *
# world_size), and the registered PPO default is one clip per 50,000,000
# transitions at 200 frames (unitree_rl_mjlab/scripts/train.py:386-387) — the
# logging authority's one-training-clip-per-50M rule.
#
# The old default 119950 was computed for a step-based counter on the retired
# 20,000-iteration budget (480,000 steps; git history holds that arithmetic).
# On the transition clock it fires orders of magnitude too early, and it is
# what the 2026-10-02 G1 mixed campaign ran with: vid_interval=119950 produced
# a clip every ~205 recorder steps (~0.84M transitions, 235 clips, 260 MB per
# run). The Go2 smoke of 2026-10-03 reproduced the mismatch on this repo
# (asked 98304, got one clip every 3 iterations). The default now matches the
# registered 50M clock; a campaign that wants another density overrides
# VIDEO_INTERVAL explicitly, as the smoke cells do.
VIDEO_INTERVAL="${VIDEO_INTERVAL:-50000000}"

# Effective wandb mode, decided at JOB time rather than submit time — echoed on
# stdout, diagnostics on stderr. Online is kept only if a key exists AND it
# authenticates right now.
#
# Why probe at all: the wandb account has intermittent trouble, and these jobs
# start HOURS after submission with nobody watching. A failing `wandb.init()`
# takes the whole allocation down at hour zero, so a credential problem would
# cost a day of queue. Offline capture cannot fail — it never touches the
# network — and still records metrics and videos; kit-wandb-sync.sh uploads them
# from a login node afterwards. Degrading is always better than dying here.
#
# The probe costs one HTTPS round trip. Note that a bad key still returns
# HTTP 200 with {"data":{"viewer":null}}, so the STATUS CODE is not a usable
# signal — the body must be inspected. The key goes to curl on stdin, never in
# argv, because /proc is world-readable on shared nodes.
kit_wandb_effective_mode() {
  local mode="${WANDB_MODE:-online}" body
  if [ "$mode" != online ]; then printf '%s' "$mode"; return 0; fi

  if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "kit-env: WANDB_MODE=online but no key (no readable $WANDB_KEY_FILE)." >&2
    echo "kit-env: capturing OFFLINE; upload with containers/kit-wandb-sync.sh" >&2
    printf offline; return 0
  fi

  if ! command -v curl >/dev/null 2>&1; then
    echo "kit-env: no curl to probe wandb auth; trusting the key and staying online." >&2
    printf online; return 0
  fi

  body="$(curl -s --max-time "${WANDB_PROBE_TIMEOUT:-20}" --config - <<EOF || true
url = "https://api.wandb.ai/graphql"
user = "api:$WANDB_API_KEY"
header = "Content-Type: application/json"
data = "{\"query\":\"{viewer{username}}\"}"
EOF
)"

  case "$body" in
    *'"username"'*) printf online ;;
    *)
      echo "kit-env: wandb auth probe failed (key rejected or api.wandb.ai unreachable)." >&2
      echo "kit-env: capturing OFFLINE; upload with containers/kit-wandb-sync.sh" >&2
      printf offline ;;
  esac
}

export KIT_ACCOUNT KIT_PARTITION KIT_TIME KIT_GRES KIT_CPUS
export BASE REPO SIF LOGS CACHE KIT_TMPDIR
export WANDB_MODE WANDB_KEY_FILE WANDB_PROJECT TRUDI_WANDB_PROJECT
export WANDB_ENTITY WANDB_CONSOLE
export VIDEO_INTERVAL
export RUN_CONTRACT RUN_ALGO RUN_PURPOSE RUN_KIND
