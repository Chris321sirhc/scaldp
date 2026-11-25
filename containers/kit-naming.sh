#!/bin/bash
# Run-name construction, shared by every launcher that creates a wandb run.
#
# Sourced by containers/kit-env.sh, containers/kit-train.sbatch and the C-TruDi
# driver. Deliberately SEPARATE from kit-env.sh: that file resolves site state
# (ws_find, the workspace, the API key) and exits when the workspace is missing,
# so it cannot be sourced from a workstation or from an #SBATCH body that only
# wants to compose a string. Nothing here touches the network, the filesystem, or
# any site constant.
#
# The grammar and the token vocabularies live in
# docs/reference/run-naming-convention.md. That document is the owner; this file is
# the implementation. Keep them in step.
#
#   [<robot>.][<recipe>.][<env>.][<kind>.][<purpose>.]<algo>-<terrain>-<noise>-s<seed>-<uid>
#
# Every field is overridable from the environment, the way VIDEO_INTERVAL and
# WANDB_ENTITY already are, and an explicit RUN_NAME still wins over all of it.

# --- robot prefix ---------------------------------------------------------------
# The robot axis (H-E27 Phase C), following the same mark-only-the-exception rule
# as `brokenenv` (run-naming-convention.md §4.3): the prefix is present for every
# robot EXCEPT G1, whose names stay byte-identical to the pre-axis convention. An
# `ant.` prefix is what separates an Ant run from a G1 run of the same cell, which
# collide today. Additive, not retroactive: historical names stay as recorded.
#
# `go2` follows the same rule as `ant`. The recipe prefix (kit_recipe_prefix below)
# rides in the grammar slot right after it: `g1cmd` marks our G1 command and
# curriculum settings on another robot.
#
# The shell cannot import Python, so the robot is derived from the task id with one
# case, mirroring trudi.tasks.RobotSpec.name_prefix. A task id this file has no
# robot rule for fails LOUDLY rather than producing a name that could collide with
# a different robot's run: an unknown id used to fall through to a lowercased
# terrain slug and silently look like an ordinary PPO run.
kit_robot_prefix() {
  case "${1:-}" in
    Unitree-Go2-Rough-G1Cmd-Depth|Unitree-Go2-Rough-G1Cmd-Depth-*) printf 'go2-depth' ;;
    Unitree-Go2-Stairs-G1Cmd-Depth|Unitree-Go2-Stairs-G1Cmd-Depth-*) printf 'go2-depth' ;;
    Unitree-G1-*) printf '' ;;
    Unitree-Go2-*) printf 'go2' ;;
    Ant-Flat)     printf 'ant' ;;
    *)
      printf 'kit-naming: no robot prefix rule for task %q; add one to kit_robot_prefix (docs/reference/run-naming-convention.md §4.1)\n' "${1:-}" >&2
      return 1
    ;;
  esac
}

# --- recipe prefix ---------------------------------------------------------------
# Task id -> optional recipe token, the same mark-only-the-exception rule as the
# robot prefix above: only a robot that runs more than one recipe needs the field,
# and only its NON-default recipe is marked. On Go2, recipe A (the `-G1Cmd` task
# ids) carries our G1 command and curriculum settings, so those ids get `g1cmd`;
# the upstream recipe C is the robot's own recipe and stays unmarked, like G1.
kit_recipe_prefix() {
  case "${1:-}" in
    # -G1Cmd anywhere in the id marks recipe A: as a suffix (plain and -Clean
    # ids) or as an infix when an action-variant follows (…-G1Cmd-TeacherBox).
    # The recipe prefix must come out the same way for every variant of one
    # recipe, or the token jumps between the prefix and the terrain slug.
    *-G1Cmd | *-G1Cmd-Clean | *-G1Cmd-*) printf 'g1cmd' ;;
    *)                       printf '' ;;
  esac
}

# --- uid: what makes two same-second array tasks different --------------------
# mjlab's run directory is timestamped to the SECOND (scripts/train.py:151), so
# two array tasks that start in the same second get ONE directory and interleave
# checkpoints into it for hours. That is not hypothetical: on 2026-08-13 arrays 5
# and 6 both landed in 2026-08-13_19-03-40 and roughonly-s0's model_10000.pt was
# overwritten by slopes-s2's (docs/continuous/run-details.md#T3).
#
# Deriving the uid from the SCHEDULER rather than from the clock is what makes the
# collision impossible: Slurm guarantees the pair (array job, array task) is
# unique, and unlike a random token it also maps the run straight back to its job,
# which is the lookup docs/continuous/run-overview.md maintains by hand today.
#
# This is the launcher-side mask, not a fix. The defect is in mjlab's run-dir
# construction and closing it properly needs the submodule change proposed in
# docs/plans/W3-mechanism.md §4.1 (decision A). Until that lands, any launcher
# that forgets to set a run name can still collide.
kit_run_uid() {
  if [ -n "${SLURM_ARRAY_JOB_ID:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    printf 'job%s-%s' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
  elif [ -n "${SLURM_JOB_ID:-}" ]; then
    printf 'job%s' "$SLURM_JOB_ID"
  else
    printf 'pid%s' "$$"
  fi
}

# --- terrain family slug ------------------------------------------------------
# Task id -> family token. The families are the four of docs/reference/task-mode-axis.md
# plus the legacy single-terrain tasks and the unfiltered mixed grid the unified
# student trains on. RoughOnly is the pre-rename spelling of RandomRough
# (submodule d9e1f11..f3979fb was a pure rename) and maps to the same token, so a
# T3 run and a T5 run of the same cell carry the same terrain.
kit_terrain_slug() {
  local task="${1:-}" bare
  # Any robot's prefix, not only G1's: `Unitree-G1-Stairs` and a future
  # `Unitree-Go2-Stairs` both land on `stairs` (H-E27 Phase C). Shortest-strip,
  # so `Unitree-G1-RoughOnly-Noisy` keeps working.
  bare="${task#Unitree-*-}"
  bare="${bare%-Clean}"; bare="${bare%-Noisy2}"; bare="${bare%-Noisy}"
  # The recipe infix is prefix material, not terrain: once kit_recipe_prefix
  # has taken -G1Cmd out (including when a variant suffix follows it), the
  # terrain slug carries only the family and the variant, exactly like G1's
  # Stairs-TeacherBox.
  bare="${bare//-G1Cmd/}"
  case "$bare" in
    Stairs|Stairs-G1Cmd|Stairs-Depth) printf stairs ;;
    Slopes)                 printf slopes ;;
    RandomRough|RoughOnly)  printf rough ;;
    Waves)                  printf waves ;;
    Rough|Rough-Depth)      printf mixed ;;   # unfiltered/depth mixed grids; see task-mode-axis §1
    Flat)                   printf flat ;;
    Pyramid)                printf pyramid ;;
    Inverted-Pyramid)       printf invpyr ;;
    # The privileged-teacher route variants (docs/reference/
    # run-naming-convention.md §4.1/§4.2): the terrain slug carries the family
    # word and the variant, the Stairs-TeacherBox treatment. Pinned here, not
    # left to the lowercase fallback below, so the 500M teacher run's terrain
    # token cannot drift with a future map edit. Unitree-*-G1Cmd-Depth-*
    # already routes the robot prefix to go2-depth.
    Stairs-Depth-Privileged) printf stairs-depth-privileged ;;
    Rough-Depth-Privileged)  printf rough-depth-privileged ;;
    *)                      printf '%s' "$(printf '%s' "$bare" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9-' '-')" ;;
  esac
}

# --- scan noise condition -----------------------------------------------------
# The suffix on the task id, per docs/reference/task-mode-axis.md §1, rendered as a
# word rather than a version number. `noisy` / `noisy2` would have differed by one
# character in the middle of a name while meaning two different noise models --
# the same at-a-glance failure as `v0` against `v1`.
#
# The bare id maps to `uniformnoise` and NOT to an empty token, on purpose: the
# bare id is not noise-free. It carries Unoise(+-0.1) on all 187 actor scan rays,
# and every document written before 2026-08-18 that says "clean" means THIS mode,
# not the `-Clean` one. A convention that left the common case unnamed would
# rebuild exactly that trap.
#
# `reconnoise` and `stickynoise` are the two tokens on this axis that a reader
# cannot decode cold; they are in the legend for that reason. `nonoise` and
# `uniformnoise` need no legend.
kit_mode_slug() {
  case "${1:-}" in
    *-Clean)  printf nonoise ;;
    *-Noisy2) printf stickynoise ;;
    *-Noisy)  printf reconnoise ;;
    *)        printf uniformnoise ;;
  esac
}

# --- the name -----------------------------------------------------------------
# kit_run_name <task-id>
#
# Reads, all optional:
#   RUN_ALGO      algorithm token (default ppo; the closed set is in the doc)
#   RUN_MODE      override the scan-noise token derived from the task id
#   RUN_TERRAIN   override the terrain derived from the task id
#   RUN_PURPOSE   smoke | probe | capacity | repair | resume | warmstart | final | ablation-<slug>
#                 (`final` marks the final campaign's runs; Chris, 2026-10-17)
#   RUN_KIND      eval for an evaluation run; empty for training
#   RUN_ENV       EMPTY for every new run. The only value is `brokenenv`, and it
#                 exists solely to mark the pre-2026-08-14 T3/T4 runs during the
#                 retroactive rename. A new run can never earn it: the environment
#                 defect was repaired once and the repair is terminal, so there is
#                 no second value for this axis to take and nothing to spell out on
#                 the runs that are fine. Marking only the exception keeps the
#                 common name short and needs no legend.
#   RUN_UID       override the scheduler-derived uid
#   SEED          training seed; `none` when the run has no seed dimension
#   RUN_TAG       BACKWARD COMPATIBILITY. The old free-text campaign tag. When set
#                 it is carried as the purpose token, so RUN_TAG=corrected-v1 keeps
#                 working and keeps producing a distinguishable name.
kit_run_name() {
  local task="${1:-}" algo mode terrain env seed purpose kind uid body robot recipe
  algo="${RUN_ALGO:-ppo}"
  env="${RUN_ENV:-}"
  terrain="${RUN_TERRAIN:-$(kit_terrain_slug "$task")}"
  mode="${RUN_MODE:-$(kit_mode_slug "$task")}"
  seed="${SEED:-none}"
  purpose="${RUN_PURPOSE:-${RUN_TAG:-}}"
  if [[ "${RUN_ACTOR_READS_CAMERA:-}" == 0 ]]; then purpose=ablation-blind; fi
  kind="${RUN_KIND:-}"
  uid="${RUN_UID:-$(kit_run_uid)}"
  robot="$(kit_robot_prefix "$task")" || return 1
  recipe="$(kit_recipe_prefix "$task")"

  body="${algo}-${terrain}-${mode}-s${seed}-${uid}"
  printf '%s%s%s%s%s%s' "${robot:+${robot}.}" "${recipe:+${recipe}.}" "${env:+${env}.}" "${kind:+${kind}.}" "${purpose:+${purpose}.}" "$body"
}

# --- the structured fields ----------------------------------------------------
# The name is truncated in the wandb run list; these are not. wandb reads all three
# from the environment (wandb/sdk/wandb_settings.py::update_from_env_vars), and on
# the PPO path rsl_rl's WandbSummaryWriter passes none of them to wandb.init, so
# the environment governs -- which is how the PPO half gets grouping and filtering
# without touching the byte-for-byte submodule.
#
# The GROUP is the name with the seed and the uid stripped, so the three seeds of
# one cell collapse to one row and a rerun joins the cell it repeats.
#
# `class:` is a launch-time hint for the reader, NOT the record class. The
# authoritative label is A4's `class` column in docs/continuous/run-inventory.csv
# (docs/plans/W3-mechanism.md §9.1). Two owners for one fact is what this
# repository forbids; the tag is a convenience copy and loses to the column.
#
# ONE GROUP RULE (H-E31). The group answers "which runs share a chart row and
# collapse seeds": §4.5's `[<profile>-]<algo>-<terrain>-<noise>`. The profile
# slot is emitted when RUN_PROFILE is set (the §4.5 form), and without it the
# string is byte-identical to what every already-conforming run emits, so
# existing groups stay alive. The campaign is a different question ("which
# launch batch does a run belong to") and rides the campaign: tag, not the
# group: a campaign-slug group would mix terrains into one pane set and strand
# any rerun outside its campaign. The historical fallbacks -- bare task id,
# free-form slugs, `other` -- are replaced by this one rule; a producer that
# sets no group gets it from here, never from its own dialect.
#
# TAGS carry the axes the name and group do not spell out: robot (always --
# a tag is a filter, and an absent value cannot be filtered on, so G1 is
# explicit here even though §4.1 marks only the exception in the name),
# recipe, campaign, site, purpose, env. Comma-split by wandb.
#
# Reads, all optional: RUN_PROFILE, RUN_CAMPAIGN, RUN_SITE (kit | kisski |
# local), RUN_TAG (legacy purpose), plus everything kit_run_name reads.
kit_export_wandb_fields() {
  local task="${1:-}" algo mode terrain seed profile robot recipe group
  algo="${RUN_ALGO:-ppo}"
  terrain="${RUN_TERRAIN:-$(kit_terrain_slug "$task")}"
  mode="${RUN_MODE:-$(kit_mode_slug "$task")}"
  seed="${SEED:-none}"
  profile="${RUN_PROFILE:-}"
  robot="$(kit_robot_prefix "$task")" && robot="${robot:-g1}" || return 1
  recipe="$(kit_recipe_prefix "$task")"
  group="${RUN_GROUP:-${algo}-${terrain}-${mode}}"
  if [ -n "$profile" ]; then
    group="${profile}-${algo}-${terrain}-${mode}"
  fi

  WANDB_RUN_GROUP="$group"
  WANDB_JOB_TYPE="${RUN_KIND:-${algo}}"
  WANDB_TAGS="${WANDB_TAGS:-algo:${algo},terrain:${terrain},noise:${mode},seed:${seed},task:${task},robot:${robot}${recipe:+,recipe:${recipe}}${RUN_CAMPAIGN:+,campaign:${RUN_CAMPAIGN}}${RUN_SITE:+,site:${RUN_SITE}}${RUN_PROFILE:+,profile:${profile}}${RUN_PURPOSE:+,purpose:${RUN_PURPOSE}}${RUN_ENV:+,env:${RUN_ENV}}}"
  export WANDB_RUN_GROUP WANDB_JOB_TYPE WANDB_TAGS
}
