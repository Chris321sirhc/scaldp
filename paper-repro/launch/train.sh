#!/usr/bin/env bash
# Run one arm on one task for one seed.
#
#   ./launch/train.sh                                   # smoke, reference arm, CartpoleBalance
#   TASK=WalkerWalk SEED=1 ./launch/train.sh            # smoke on another task
#   MODE=campaign SEED=0 ./launch/train.sh              # the real 50M run
#   VIDEO=4 ./launch/train.sh                           # plus 4 rollout videos in wandb
#   DRY_RUN=1 ./launch/train.sh                         # print the command, run nothing
#
# Every knob is an environment variable so a Slurm array can set them per task,
# the same contract containers/kit-train.sbatch uses.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

TASK="${TASK:-CartpoleBalance}"
ARM="${ARM:-reference}"
SEED="${SEED:-0}"
MODE="${MODE:-smoke}"          # smoke | campaign
WANDB="${WANDB:-online}"       # online | offline | disabled
VIDEO="${VIDEO:-0}"            # rollout videos logged to wandb over the run; 0 = off

DRY_RUN="${DRY_RUN:-0}"

args=(--task "$TASK" --arm "$ARM" --seed "$SEED" --wandb "$WANDB" --videos "$VIDEO")

case "$MODE" in
  smoke)    args+=(--smoke) ;;
  campaign) args+=(--evals 20) ;;   # 50M and 1024 envs come from the task table
  *) echo "MODE must be 'smoke' or 'campaign', got '$MODE'" >&2; exit 2 ;;
esac

[ "$DRY_RUN" = "1" ] && args+=(--dry-run)

# Anything after `--` is passed through to scripts/run_arm.py, which is the escape
# hatch before this grows a config file: `./launch/train.sh -- --envs 256`.
if [ "$#" -gt 0 ]; then
  [ "$1" = "--" ] && shift
  args+=("$@")
fi

echo "== paper-repro: $ARM / $TASK / seed $SEED / $MODE =="
# -u so progress reaches the log as it happens; a redirected run buffers otherwise.
exec uv run python -u scripts/run_arm.py "${args[@]}"
