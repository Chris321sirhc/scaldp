#!/bin/bash
# Shared launch invariants for every KIT compute launcher that calls `apptainer exec` directly.
#
#   source "${REPO:-$HOME/scaldp}/containers/kit-launch-common.sh"
#   kit_launch_init mjlab.tasks src.tasks safe_rl.envs
#   kit_log_args train_ppo_safe_rl_mjlab.py
#
# WHY THIS FILE EXISTS. The rule "a run logs metrics and video to wandb" was encoded in
# exactly one place, containers/kit-run.sh:48-52, and only kit-train.sbatch and
# kit-eval.sbatch route through it. Every launcher written for W-0d (d1, c1, c2, b1)
# open-codes its own `apptainer exec` block and therefore inherited none of it:
#
#   - 6587412 / 6587413 / 6587414 (C1, C2 A/B) ran to COMPLETED and produced NO wandb run
#     and no video, because scripts/train_ppo_safe_rl_mjlab.py defaults --logger to
#     tensorboard and no launcher overrode it. TensorBoard event files only.
#   - 6589443 (B1) died at 23 s on `TRUDI_WANDB_PROJECT: unbound variable`, because
#     kit-trudi-b1-slopes.sbatch was the one launcher that never sourced kit-env.sh at all.
#
# Neither is a degraded default. Both are a new launcher re-typing the exec block and
# dropping whatever it did not happen to think about. So the invariants live here, in one
# function, and a new launcher gets them by calling it instead of by remembering them.

# --- host-side repository layout ----------------------------------------------
# kit_host_layout_guard is deliberately read-only. The KIT workspace has no git,
# and rsync without --delete leaves stale entries in place, so launchers stop before
# spending an allocation rather than trying to repair the tree.
kit_host_layout_guard() {
  local repo="${REPO:-$HOME/scaldp}"
  local entry name
  local -a bad=()

  if [ ! -d "$repo" ]; then
    echo "KIT repository-layout guard failed: repository directory is missing: $repo" >&2
    return 2
  fi

  # These directories are intentionally visible at /workspace. Any other
  # identifier-named directory could become a namespace package and shadow an
  # image package. Every root-level Python module/archive is rejected, regardless
  # of name.
  for entry in "$repo"/*; do
    [ -e "$entry" ] || [ -L "$entry" ] || continue
    name="${entry##*/}"
    case "$name" in
      src)
        if [ -d "$entry" ] && [ ! -L "$entry" ] &&
           [ ! -e "$entry/__init__.py" ] && [ ! -L "$entry/__init__.py" ] &&
           [ ! -e "$entry/tasks" ] && [ ! -L "$entry/tasks" ]; then
          continue
        fi
        ;;
      eval)
        if [ -d "$entry" ] && [ ! -L "$entry" ] &&
           [ ! -e "$entry/__init__.py" ] && [ ! -L "$entry/__init__.py" ]; then
          continue
        fi
        bad+=("$name/")
        continue
        ;;
      archive|artifacts|analysis|configs|containers|datasets|docs|karam_mjlab|logs|outputs|paper-repro|patches|safe_rl|scripts|slurm-logs|tests|trudi|unitree_rl_mjlab|__pycache__)
        continue
        ;;
      reports)
        # Tracked since d61697c (H-E148 thesis-figure plan): documents only. It stays
        # admitted only while it cannot import as a package.
        if [ -d "$entry" ] && [ ! -L "$entry" ] &&
           [ ! -e "$entry/__init__.py" ] && [ ! -L "$entry/__init__.py" ] &&
           [ -z "$(find "$entry" -name '*.py' -print -quit)" ]; then
          continue
        fi
        bad+=("$name/")
        continue
        ;;
      notebooks)
        # Retained documents and notebooks are admitted only without Python
        # sources or symlinks that could hide an importable package.
        if [ -d "$entry" ] && [ ! -L "$entry" ] &&
           [ ! -e "$entry/__init__.py" ] && [ ! -L "$entry/__init__.py" ] &&
           [ -z "$(find "$entry" \( -type l -o -name '*.py' -o -name '*.pyc' -o -name '*.so' -o -name '*.pyd' -o -name '*.zip' \) -print -quit)" ]; then
          continue
        fi
        bad+=("$name/")
        continue
        ;;
    esac
    if [[ "$name" == *.py || "$name" == *.pyc || "$name" == *.so || "$name" == *.pyd || "$name" == *.zip ]] && { [ -f "$entry" ] || [ -L "$entry" ]; }; then
      bad+=("$name")
    elif [ -d "$entry" ] && [[ "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      bad+=("$name/")
    fi
  done

  if [ "${#bad[@]}" -gt 0 ]; then
    echo "KIT repository-layout guard failed: unexpected import-risk root entries in $repo:" >&2
    printf '  %s\n' "${bad[@]}" >&2
    cat >&2 <<'EOF'
No Apptainer or GPU launch was attempted. This check is read-only.
Do not delete remote files and do not use rsync --delete.
Safe sync from the local repository root, using one source -> matching destination per line:
  rsync -a --exclude='.git' --exclude='__pycache__' containers/ kit-cluster:~/scaldp/containers/
  rsync -a --exclude='.git' --exclude='__pycache__' scripts/ kit-cluster:~/scaldp/scripts/
  rsync -a --exclude='.git' --exclude='__pycache__' configs/ kit-cluster:~/scaldp/configs/
  rsync -a --exclude='.git' --exclude='__pycache__' src/ kit-cluster:~/scaldp/src/
  rsync -a --exclude='.git' --exclude='__pycache__' eval/ kit-cluster:~/scaldp/eval/
  rsync -a --exclude='.git' --exclude='__pycache__' unitree_rl_mjlab/ kit-cluster:~/scaldp/unitree_rl_mjlab/
Then have the parent inspect the reported root entries against their canonical local paths;
this guard will not move or remove them. Re-run the guard before submitting any job:
  ssh kit-cluster 'cd "$HOME/scaldp" && source containers/kit-launch-common.sh && kit_host_layout_guard'
EOF
    return 2
  fi

  echo "[kit-layout] PASS — no unexpected import-risk root entries in $repo"
  return 0
}

# --- the invariants -----------------------------------------------------------
# kit_launch_init <module>...
#   1. resolves REPO and sources kit-env.sh   (fixes the B1 class of failure)
#   2. runs the host-side repository-layout guard
#   3. creates LOGS and CACHE
#   4. runs the in-image pre-compute preflight on the modules this job imports, exit 2 on failure
#   5. resolves the effective wandb mode and builds KIT_WANDB_ENV / KIT_TMP_BIND
kit_launch_init() {
  REPO="${REPO:-$HOME/scaldp}"
  # shellcheck source=/dev/null
  source "$REPO/containers/site-profile.sh"
  scaldp_site_init || exit 2
  kit_host_layout_guard || exit 2
  mkdir -p "$LOGS" "$CACHE"

  bash "$REPO/containers/kit-preflight.sh" "$@" || exit 2

  # kit_wandb_effective_mode drops to offline when the key is missing or api.wandb.ai is
  # unreachable, so a wandb problem can never kill a job that already waited hours to start.
  WANDB_MODE="$(kit_wandb_effective_mode)"

  KIT_WANDB_ENV=(
    --env WANDB_MODE="$WANDB_MODE"
    --env WANDB_PROJECT="$WANDB_PROJECT"
    --env WANDB_ENTITY="$WANDB_ENTITY"
    --env WANDB_CONSOLE="$WANDB_CONSOLE"
  )
  if [ "$WANDB_MODE" = online ]; then
    KIT_WANDB_ENV+=(--env WANDB_API_KEY="$WANDB_API_KEY")
  fi

  # Slurm's node-local TMPDIR is not mounted by Apptainer -- see kit-env.sh.
  KIT_TMP_BIND=()
  if [ -n "${KIT_TMPDIR:-}" ] && [ -d "$KIT_TMPDIR" ]; then
    KIT_TMP_BIND=(--bind "$KIT_TMPDIR")
  fi
  return 0
}

# --- logger flags, per entry point --------------------------------------------
# kit_log_args <entry-point-basename>   ->  sets KIT_LOG_ARGS
#
# The three training entry points spell the same request differently, which is precisely
# why open-coding it kept going wrong. Add a case here when a fourth appears; an unknown
# entry point is an error, not a silent no-op.
#
# VIDEO COVERAGE, stated plainly rather than implied:
#   scripts/train.py                    metrics + video
#   scripts/train_trudi_mjlab.py        metrics + video (--video-seconds, default 10)
#   scripts/train_trudi_action_matching.py metrics + video (--video-seconds, default 10)
#   scripts/train_go2_depth_dagger.py   owns its RunLogger; mode arrives through environment
#   scripts/train_ppo_safe_rl_mjlab.py  metrics by default; a launcher may opt into the
#                                       parent-owned recorder with --video.
kit_log_args() {
  KIT_LOG_ARGS=()
  if [ "${WANDB_MODE:-offline}" = disabled ]; then
    return 0
  fi
  case "$1" in
    train.py)
      KIT_LOG_ARGS=(--agent.logger=wandb --video "${VIDEO:-True}"
                    --video-interval="$VIDEO_INTERVAL")
      ;;
    train_ppo_safe_rl_mjlab.py)
      # This script reads --wandb_project/--wandb_entity as flags; the env vars alone are
      # not enough, because it passes them to wandb.init explicitly.
      KIT_LOG_ARGS=(--logger wandb
                    --wandb_project "$WANDB_PROJECT"
                    --wandb_entity "$WANDB_ENTITY")
      ;;
    train_trudi_mjlab.py)
      KIT_LOG_ARGS=(--wandb --wandb-project "${TRUDI_WANDB_PROJECT:-$WANDB_PROJECT}")
      ;;
    train_trudi_action_matching.py)
      # The action-matching entry point accepts --wandb and --wandb-project; entity and
      # online/offline mode arrive through KIT_WANDB_ENV from kit_launch_init.
      KIT_LOG_ARGS=(--wandb --wandb-project "${TRUDI_WANDB_PROJECT:-$WANDB_PROJECT}")
      ;;
    train_go2_depth_dagger.py)
      # The depth DAgger entry point constructs its RunLogger directly. It accepts no
      # logger flags; kit_launch_init's environment carries the selected W&B mode.
      ;;
    run_arm.py)
      # paper-repro's two-arm comparison. Named run_arm.py rather than train.py
      # precisely because this dispatch is on basename and mjlab's scripts/train.py
      # already owns that key; a second train.py would inherit --agent.logger=wandb
      # and --video, which this CLI does not accept.
      # Entity and project are set inside the arms, so only the mode is passed here.
      # VIDEO is a count of rollout videos over the run, not a boolean.
      KIT_LOG_ARGS=(--wandb "$WANDB_MODE" --videos "${VIDEO:-0}")
      ;;
    depth_render_throughput.py)
      # Capacity probes emit a local JSON report, not learner/W&B metrics.
      ;;
    *)
      echo "kit_log_args: unknown entry point '$1' -- add a case to kit-launch-common.sh" >&2
      return 1
      ;;
  esac
  return 0
}
