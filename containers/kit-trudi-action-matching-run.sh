#!/bin/bash
# In-job runner for the dedicated action-matching KIT smoke and overnight surfaces.
# This file does not submit, poll, or watch anything remotely; Slurm owns the allocation
# and the training process prints its status while W&B receives live metrics.

set -euo pipefail

MODE="${1:-}"
case "$MODE" in
  smoke|monitor-smoke|overnight|stairs-overnight|w0g-smoke|stairs-box-smoke|stairs-extend-500m|stairs-extend-500m-smoke) ;;
  *) echo "usage: $0 smoke|monitor-smoke|overnight|stairs-overnight|w0g-smoke|stairs-box-smoke|stairs-extend-500m|stairs-extend-500m-smoke" >&2; exit 2 ;;
esac

REPO="${REPO:-$HOME/scaldp}"
# The resume smoke must never reach W&B: it would reattach the leg-1 run id from the copied
# checkpoint and write three smoke iterations into the real history. Exported before the
# shared init so kit_wandb_effective_mode keeps it and kit_log_args passes no --wandb.
if [ "$MODE" = stairs-extend-500m-smoke ]; then
  export WANDB_MODE=disabled
fi
# The shared guard must run before this lane's artifact/config preflight.
# shellcheck source=/dev/null
source "$REPO/containers/kit-launch-common.sh"
kit_host_layout_guard
bash "$REPO/containers/kit-trudi-action-matching-preflight.sh" "$REPO"

kit_launch_init mjlab.tasks src.tasks src.envs trudi.supervision.action_matching_config trudi.runs.action_matching_runner trudi.envs.oracle trudi.supervision.ppo trudi.runs.telemetry
kit_log_args train_trudi_action_matching.py

export SCALDP_WORKING_COMMIT="${SCALDP_WORKING_COMMIT:-${SCALDP_COMMIT:-unrecorded}}"
export RUN_ALGO="trudi-action-matching"
export RUN_PURPOSE="exploratory-projected-ppo-reward-shaping"
export RUN_TERRAIN="mixed"

CONFIG="configs/trudi/action_matching_student.yaml"
# NUM_ENVS used to be hard-set here, so a submitted NUM_ENVS=2048 silently ran 4096 (the
# W3d smokes). It is now read from the environment with 4096 as the default, and every
# mode prints it in the banner below. stairs-extend-500m refuses anything but 4096,
# because its seed files record exactly 4096 environments.
NUM_ENVS="${NUM_ENVS:-4096}"
case "$NUM_ENVS" in
  ''|*[!0-9]*|0*) echo "NUM_ENVS must be a positive integer, got '$NUM_ENVS'" >&2; exit 2 ;;
esac
SEED=0
RESUME="${RESUME:-}"
RUN_DIR="${RUN_DIR:-}"
CURRICULUM_SEED=""
INITIAL_EPISODE_CLOCKS=""
VIDEO_SECONDS="${VIDEO_SECONDS:-}"
job="${SLURM_JOB_ID:-manual-$$}"

case "$MODE" in
  smoke)
    ITERATIONS=2
    TOTAL_TRANSITIONS=""
    # 4096 * 128 * 2: evaluate and checkpoint exactly at the end of the two
    # production-shaped iterations. The canonical config still supplies 100 seeded-ODE
    # task-only episodes; this only moves the cadence onto the bounded smoke.
    CHECKPOINT_INTERVAL=1048576
    EVALUATION_INTERVAL=1048576
    VIDEO_EVERY=1
    VIDEO_SECONDS="${VIDEO_SECONDS:-5}"
    ;;
  monitor-smoke)
    ITERATIONS=20
    TOTAL_TRANSITIONS=""
    # Match the production cadence: the twentieth standard 128-step iteration crosses
    # the fixed 10M monitor boundary after checkpoint, evaluation, and its second clip.
    CHECKPOINT_INTERVAL=5000000
    EVALUATION_INTERVAL=5000000
    VIDEO_EVERY=2
    VIDEO_SECONDS="${VIDEO_SECONDS:-10}"
    ;;
  w0g-smoke)
    # W-0g gate C1. 4096 * 128 * 24 = 12,582,912 transitions, matched on TRANSITIONS to
    # the Base arm of this gate and to every earlier preflight. Evaluate and checkpoint
    # once, at the end of the budget, so the smoke produces exactly one comparison point
    # and one clip. The stairs slice has no interval of its own, so it follows this
    # cadence and lands on the same transition count as the mixed evaluation.
    ITERATIONS=24
    TOTAL_TRANSITIONS=""
    CHECKPOINT_INTERVAL=12582912
    EVALUATION_INTERVAL=12582912
    VIDEO_EVERY=1
    VIDEO_SECONDS="${VIDEO_SECONDS:-10}"
    ;;
  overnight)
    ITERATIONS=""
    TOTAL_TRANSITIONS=250000000
    CHECKPOINT_INTERVAL=5000000
    EVALUATION_INTERVAL=5000000
    VIDEO_EVERY=2
    VIDEO_SECONDS="${VIDEO_SECONDS:-10}"
    ;;
  stairs-overnight)
    CONFIG="configs/trudi/action_matching_stairs.yaml"
    RUN_TERRAIN="stairs"
    ITERATIONS=""
    TOTAL_TRANSITIONS=250000000
    CHECKPOINT_INTERVAL=5000000
    EVALUATION_INTERVAL=5000000
    VIDEO_EVERY=2
    VIDEO_SECONDS="${VIDEO_SECONDS:-10}"
    ;;
  stairs-box-smoke)
    # W3d boxed stairs gate. The matched-transition cadence of w0g-smoke (4096 * 128 *
    # 24), on the stairs-restricted student. The box lives in the config overlay, so the
    # launcher's only knob is the log-det pin, which the gate below makes non-optional.
    # BOX_CONFIG picks the arm; the default is the knee-and-ankle overlay.
    CONFIG="${BOX_CONFIG:-configs/trudi/action_matching_stairs_kneeankle_box250m.yaml}"
    RUN_TERRAIN="stairs"
    ITERATIONS=24
    TOTAL_TRANSITIONS=""
    CHECKPOINT_INTERVAL=12582912
    EVALUATION_INTERVAL=12582912
    VIDEO_EVERY=1
    VIDEO_SECONDS="${VIDEO_SECONDS:-10}"
    ;;
  stairs-extend-500m|stairs-extend-500m-smoke)
    # W3d 250M -> 500M resume leg (spine S-T-AM-RESUME-PORT). Closed like
    # kit-trudi-box-arms-extend-500m.sbatch: ARM picks one of the two leg-1 runs, and the
    # config, pin, checkpoint, run dir, run name, seed file and budget are contract, not
    # knobs. Each arm resumes its own model_final.pt in its own run dir, so artifacts
    # append in phase on the transition grid. The trainer reattaches the W&B run whose id
    # travels in the checkpoint, relocates every robot onto the tile it held at 250M
    # (the seed file comes from the terminal monitor_current source occupancy), and
    # staggers the episode clocks before the first action.
    #
    # stairs-extend-500m-smoke gates that resume path on the cluster with the same pins,
    # seed, clocks and startup diagnostics. It copies the leg-1 model_final.pt into its own
    # smoke run dir, never writes to the leg-1 dir, stops at iteration 480 (three past
    # 477) and runs with W&B disabled. Those three iterations end at 251,658,240
    # transitions, short of the next checkpoint, evaluation, stairs slice and clip slot
    # (255M) and monitor slot (260M), so none of them runs. Nothing needs switching off:
    # the action-matching trainer asserts no artifact count at the end of a run (it saves
    # model_final.pt), and this script runs no completion verifier.
    case "${ARM:-}" in
      kneeankle)
        CONFIG="configs/trudi/action_matching_stairs_kneeankle_box250m.yaml"
        PINNED_LOG_DET="4.507085541303505"
        RESUME_JOB_ID=6948951
        ;;
      hiproll)
        CONFIG="configs/trudi/action_matching_stairs_hiproll_box250m.yaml"
        PINNED_LOG_DET="6.0590307564472035"
        RESUME_JOB_ID=6948952
        ;;
      *) echo "$MODE requires ARM=kneeankle or ARM=hiproll, got '${ARM:-}'" >&2; exit 2 ;;
    esac
    for knob in RESUME RUN_DIR RUN_NAME BOX_CONFIG ACTION_BOUNDS; do
      if [ -n "${!knob:-}" ]; then
        echo "$MODE pins $knob; refusing the override '${!knob}'" >&2
        exit 2
      fi
    done
    if [ -n "${EXPECT_LOG_DET:-}" ] && [ "$EXPECT_LOG_DET" != "$PINNED_LOG_DET" ]; then
      echo "$MODE pins EXPECT_LOG_DET=$PINNED_LOG_DET for ARM=$ARM; got '$EXPECT_LOG_DET'" >&2
      exit 2
    fi
    if [ "$NUM_ENVS" != 4096 ]; then
      echo "$MODE pins NUM_ENVS=4096 (the seed files record 4096 environments); got '$NUM_ENVS'" >&2
      exit 2
    fi
    EXPECT_LOG_DET="$PINNED_LOG_DET"
    RUN_TERRAIN="stairs"
    ITERATIONS=""
    TOTAL_TRANSITIONS=500000000
    CHECKPOINT_INTERVAL=5000000
    EVALUATION_INTERVAL=5000000
    VIDEO_EVERY=2
    VIDEO_SECONDS="${VIDEO_SECONDS:-10}"
    LEG1_RUN_DIR="/workspace/logs/trudi/action_matching/stairs-overnight-w3d-kd-${ARM}-250m-job${RESUME_JOB_ID}"
    if [ "$MODE" = stairs-extend-500m-smoke ]; then
      ITERATIONS=480
      RUN_NAME="w3d-kd-${ARM}-extend-500m-smoke-job${job}"
      RUN_DIR="/workspace/logs/trudi/action_matching/stairs-extend-500m-smoke-w3d-kd-${ARM}-job${job}"
    else
      RUN_NAME="w3d-kd-${ARM}-250m"
      RUN_DIR="$LEG1_RUN_DIR"
    fi
    RESUME="$RUN_DIR/model_final.pt"
    CURRICULUM_SEED="configs/trudi/curriculum-seed/action_matching_stairs_${ARM}_box500m_seed.json"
    INITIAL_EPISODE_CLOCKS=randomized
    ;;
esac

# W3d. BOX_CONFIG repoints a stairs path at a boxed overlay (the hip-roll arm on the same
# mode). On any other mode it is a mistake and refuses.
if [ -n "${BOX_CONFIG:-}" ]; then
  case "$MODE" in
    stairs-overnight|stairs-box-smoke) ;;
    *) echo "BOX_CONFIG is only meaningful for the stairs-overnight and stairs-box-smoke modes" >&2; exit 2 ;;
  esac
  CONFIG="$BOX_CONFIG"
fi

# W-0g. The student config is canonical and task-agnostic, so the box arrives from the
# launcher rather than from a duplicate config that would drift from it. EXPECT_LOG_DET is
# not optional for a W-0g arm: a rule is re-derived at launch from the live action scale,
# and an unpinned box can resolve to something other than what the evidence was
# pre-registered against.
if [ "$MODE" = w0g-smoke ]; then
  if [ -z "${ACTION_BOUNDS:-}" ] || [ -z "${EXPECT_LOG_DET:-}" ]; then
    echo "w0g-smoke requires ACTION_BOUNDS and EXPECT_LOG_DET" >&2
    exit 2
  fi
elif [ "$MODE" = stairs-extend-500m ] || [ "$MODE" = stairs-extend-500m-smoke ]; then
  # Pinned in the mode block above; nothing to add.
  :
elif [ "$MODE" = stairs-box-smoke ] || [ -n "${BOX_CONFIG:-}" ]; then
  # W3d. The box lives in the config overlay, so the launcher's job is the pin: a boxed
  # run states the log-det it was pre-registered against or it does not start.
  # stairs-box-smoke's own default config is boxed, so its pin is unconditional.
  if [ -z "${EXPECT_LOG_DET:-}" ]; then
    echo "a boxed stairs run requires EXPECT_LOG_DET; refusing to start unpinned" >&2
    exit 2
  fi
elif [ -n "${ACTION_BOUNDS:-}" ] || [ -n "${EXPECT_LOG_DET:-}" ]; then
  echo "ACTION_BOUNDS/EXPECT_LOG_DET are only meaningful for the w0g-smoke mode" >&2
  exit 2
fi

if [ "$WANDB_MODE" = disabled ] && [ "$MODE" = smoke ]; then
  echo "action-matching smoke requires W&B enabled or offline so its required clip is recorded" >&2
  exit 2
fi

# §4.1 name from the config's own task id (H-E31). The old default hardcoded
# Unitree-G1-Rough and glued the mode outside the grammar; the mode now maps
# into the purpose slot -- smoke modes to smoke, the overnight student leg is
# ordinary training and takes no token, anything else is ablation-<mode>. The
# legacy w3d-kd names set inside the mode case above stay: they are the LEG1
# resume evidence identities, and past names are immutable. The mode rides a
# mode: tag for every launch, so filtering by it survives any name shape.
am_task="$(sed -n 's/^task_id:[[:space:]]*//p' "$CONFIG" | tail -n 1 \
  | sed -e 's/[[:space:]]*#.*$//' -e 's/[[:space:]]*$//' -e "s/^[\"']//" -e "s/[\"']\$//")"
if [ -z "$am_task" ]; then
  echo "action-matching run.sh: CONFIG '$CONFIG' has no readable top-level task_id; cannot compose the §4.1 run name" >&2
  exit 2
fi
case "$MODE" in
  *smoke*)          RUN_PURPOSE="${RUN_PURPOSE:-smoke}" ;;
  stairs-overnight) : ;;
  *)                RUN_PURPOSE="${RUN_PURPOSE:-ablation-${MODE}}" ;;
esac
export RUN_PURPOSE
RUN_NAME="${RUN_NAME:-$(kit_run_name "$am_task")}"
kit_export_wandb_fields "$am_task"
export WANDB_TAGS="${WANDB_TAGS:+${WANDB_TAGS},}mode:${MODE}"
run_slug="${RUN_NAME//[^a-zA-Z0-9_.-]/_}"
output_slug="$run_slug"
if [ -n "$RESUME" ] && [ -z "$RUN_DIR" ]; then
  run_dir="$(dirname "$RESUME")"
else
  run_dir="${RUN_DIR:-/workspace/logs/trudi/action_matching/${output_slug}}"
fi
if [[ "$run_dir" == /workspace/logs/* ]]; then
  host_run_dir="$LOGS/${run_dir#/workspace/logs/}"
else
  host_run_dir="$run_dir"
fi
if [ -z "$RESUME" ]; then
  resume_checkpoint=""
  resume_iteration=-1
  for checkpoint in "$host_run_dir"/model_*.pt; do
    [ -f "$checkpoint" ] || continue
    iteration="${checkpoint##*/model_}"
    iteration="${iteration%.pt}"
    [[ "$iteration" =~ ^[0-9]+$ ]] || continue
    if (( 10#$iteration > resume_iteration )); then
      resume_checkpoint="$checkpoint"
      resume_iteration=$((10#$iteration))
    fi
  done
  if [ -n "$resume_checkpoint" ]; then
    RESUME="/workspace/logs/${resume_checkpoint#"$LOGS"/}"
  fi
fi

if [ "$MODE" = stairs-extend-500m ] || [ "$MODE" = stairs-extend-500m-smoke ]; then
  host_leg1_dir="$LOGS/${LEG1_RUN_DIR#/workspace/logs/}"
  if [ ! -f "$host_leg1_dir/model_final.pt" ]; then
    echo "$MODE: missing $host_leg1_dir/model_final.pt" >&2
    exit 1
  fi
  if [ ! -f "$REPO/$CURRICULUM_SEED" ]; then
    echo "$MODE: missing seed file $REPO/$CURRICULUM_SEED" >&2
    exit 1
  fi
fi
if [ "$MODE" = stairs-extend-500m-smoke ]; then
  if [ "$host_run_dir" = "$host_leg1_dir" ]; then
    echo "$MODE: the smoke run dir resolves to the leg-1 run dir; refusing" >&2
    exit 1
  fi
  if [ -e "$host_run_dir/model_final.pt" ]; then
    echo "$MODE: $host_run_dir/model_final.pt already exists; refusing to overwrite it" >&2
    exit 1
  fi
  mkdir -p "$host_run_dir"
  cp "$host_leg1_dir/model_final.pt" "$host_run_dir/model_final.pt"
fi

echo "===== action-matching $MODE | exploratory projected-PPO reward shaping (not faithful teacher imitation) | action_bounds=${ACTION_BOUNDS:-config} expect_log_det=${EXPECT_LOG_DET:-none} config=$CONFIG seed=$SEED num_envs=$NUM_ENVS total_transitions=${TOTAL_TRANSITIONS:-canonical} iterations=${ITERATIONS:-budget} checkpoint_interval=$CHECKPOINT_INTERVAL evaluation_interval=$EVALUATION_INTERVAL video_every=$VIDEO_EVERY run=$RUN_NAME run_dir=$run_dir resume=${RESUME:-none} curriculum_seed=${CURRICULUM_SEED:-none} initial_episode_clocks=${INITIAL_EPISODE_CLOCKS:-off} disable_monitor=${ACTION_MATCHING_DISABLE_MONITOR:-0} wandb_mode=$WANDB_MODE parent_working=$SCALDP_WORKING_COMMIT ====="
echo "===== expected artifacts | resolved_config=${host_run_dir}/resolved_config.yaml checkpoint=${host_run_dir}/model_final.pt evaluation=${host_run_dir}/evaluation_*.json clip=${host_run_dir}/videos/*.mp4 ====="

forward_term() {
  if [ -n "${train_pid:-}" ]; then
    kill -TERM "$train_pid" 2>/dev/null || true
  else
    term_pending=1
  fi
}
train_pid=""
term_pending=0
trap forward_term TERM

args=(
  --config "$CONFIG"
  --device cuda:0
  --num-envs "$NUM_ENVS"
  --seed "$SEED"
  --run-dir "$run_dir"
  --run-name "$RUN_NAME"
  --video-seconds "$VIDEO_SECONDS"
  --stop-on-signal
  --checkpoint-interval-transitions "$CHECKPOINT_INTERVAL"
  --evaluation-interval-transitions "$EVALUATION_INTERVAL"
  --video-every-n-evaluations "$VIDEO_EVERY"
)
if [ -n "${ACTION_BOUNDS:-}" ]; then
  args+=(--action-bounds "$ACTION_BOUNDS" --expect-action-bounds-log-det "$EXPECT_LOG_DET")
elif [ -n "${EXPECT_LOG_DET:-}" ]; then
  # W3d boxed stairs paths: the box comes from the config, the pin from the launcher.
  args+=(--expect-action-bounds-log-det "$EXPECT_LOG_DET")
fi
if [ -n "$ITERATIONS" ]; then args+=(--max-iterations "$ITERATIONS"); fi
if [ -n "$TOTAL_TRANSITIONS" ]; then args+=(--total-transitions "$TOTAL_TRANSITIONS"); fi
if [ -n "$RESUME" ]; then args+=(--resume "$RESUME"); fi
if [ -n "$INITIAL_EPISODE_CLOCKS" ]; then args+=(--initial-episode-clocks "$INITIAL_EPISODE_CLOCKS"); fi
# The seed file and the startup record travel only on the resume leg. The trainer refuses
# TRUDI_CURRICULUM_SEED without --resume, so a stray host variable cannot seed a fresh run.
SEED_ENV=()
if [ -n "$CURRICULUM_SEED" ]; then
  SEED_ENV=(
    --env TRUDI_CURRICULUM_SEED="/workspace/${CURRICULUM_SEED}"
    --env TRUDI_STARTUP_DIAGNOSTICS="${run_dir}/training_start.json"
  )
fi
if [ "${ACTION_MATCHING_DISABLE_MONITOR:-0}" = 1 ]; then args+=(--disable-monitor-current); fi

apptainer exec --nv \
  --env MUJOCO_GL=egl \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  "${KIT_WANDB_ENV[@]}" \
  --env SCALDP_COMMIT="${SCALDP_COMMIT:-}" \
  --env SCALDP_WORKING_COMMIT="$SCALDP_WORKING_COMMIT" \
  --env RUN_ALGO="$RUN_ALGO" \
  --env RUN_PURPOSE="$RUN_PURPOSE" \
  --env RUN_TERRAIN="$RUN_TERRAIN" \
  --env WANDB_RUN_GROUP="$WANDB_RUN_GROUP" \
  --env WANDB_JOB_TYPE="$WANDB_JOB_TYPE" \
  --env WANDB_TAGS="$WANDB_TAGS" \
  ${SEED_ENV[@]+"${SEED_ENV[@]}"} \
  --bind "$REPO:/workspace" \
  --bind "$LOGS:/workspace/logs" \
  --bind "$CACHE:${HOME}/.cache" \
  ${KIT_TMP_BIND[@]+"${KIT_TMP_BIND[@]}"} \
  --pwd /workspace \
  "$SIF" \
  python -u scripts/train_trudi_action_matching.py "${args[@]}" \
    ${KIT_LOG_ARGS[@]+"${KIT_LOG_ARGS[@]}"} &
train_pid=$!
if [ "$term_pending" -eq 1 ]; then
  kill -TERM "$train_pid" 2>/dev/null || true
fi

set +e
wait "$train_pid"
status=$?
while kill -0 "$train_pid" 2>/dev/null; do
  wait "$train_pid"
  status=$?
done
set -e
trap - TERM
echo "===== action-matching $MODE | exit=$status resolved_config=${host_run_dir}/resolved_config.yaml checkpoint=${host_run_dir}/model_final.pt ====="
exit "$status"
