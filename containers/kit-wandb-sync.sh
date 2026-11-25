#!/bin/bash
# Upload offline-captured wandb runs (metrics + rollout videos) to wandb.ai.
# Run on a bwUniCluster *login* node: those have verified direct outbound
# internet with no proxy. Compute-node egress is a separate question — see
# `kit-probe.sh egress`; until it is answered, training captures offline and this
# script is how runs reach wandb.
#
# Syncing is network-bound, not compute-bound, so it is within what a login node
# is for. Keep it to a sync; do not run training or conversion here.
#
# Prereqs:
#   export WANDB_API_KEY=...            # your key; never commit it
#
# Usage:   containers/kit-wandb-sync.sh
#          containers/kit-wandb-sync.sh append <offline-run-dir>...
#          containers/kit-wandb-sync.sh tensorboard <run-dir>...
#
# The `append` mode is how a RESUME LEG reaches wandb. A resumed run captured offline
# cannot perform the resume handshake -- `wandb.init(id=..., resume="must")` in
# trudi/telemetry.py never reaches the server under WANDB_MODE=offline, so the leg is
# written locally as a fresh run (`resumed=False`, `starting_step=0`) that merely carries
# the right id. A plain sync of that directory into the already-populated run then
# overwrites the summary, the name and the files while the backend KEEPS the old history:
# the run looks finished at the new budget and every chart stops at the old one. That is
# exactly what happened to all four 200M cells on 2026-09-04 (`72e7b9p3`, `bdmyi8ba`,
# `xh3s8bzp`, `178ph8s7` -- summary 200,278,016, lastHistoryStep 100,139,008), and the
# evidence check of the day passed on summary keys and clip counts without seeing it.
# `wandb sync --append` ingests the rows at their own absolute steps and joins the curve.
#
# The `tensorboard` mode backfills a run that wrote TensorBoard event files and no wandb
# run at all. It exists because jobs 6587412 / 6587413 / 6587414 (W-0d C1 and C2) ran to
# COMPLETED with --logger at its `tensorboard` default, so their metrics live only in
# events.out.tfevents.* on scratch. It recovers the scalar history. It cannot recover
# video: the safe_rl PPO path has no video recorder, so nothing was ever rendered.
#
# Override paths/project via env: BASE SIF WANDB_ROOT WANDB_PROJECT
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/kit-env.sh"

WANDB_ROOT="${WANDB_ROOT:-$LOGS}"
: "${WANDB_API_KEY:?set WANDB_API_KEY in your env (export it; never commit it)}"

# The run id is read from the datastore filename (`run-<id>.wandb`), never parsed out of
# the directory name: the directory is `offline-run-<timestamp>-<id>` and a split on "-"
# is one id containing a dash away from silently targeting the wrong run.
run_id_of_dir() {
  local dir="$1" datastore
  datastore="$(find "$dir" -maxdepth 1 -name 'run-*.wandb' -print -quit)"
  [ -n "$datastore" ] || return 1
  datastore="$(basename "$datastore")"
  datastore="${datastore#run-}"
  printf '%s' "${datastore%.wandb}"
}

# Does this run already carry history on the server? Anything but a clean "no" is treated
# as yes: an unreachable API here means the plain sync that follows would be unreachable
# too, and guessing is how the history was lost in the first place.
server_history_step() {
  apptainer exec \
    --env WANDB_API_KEY="$WANDB_API_KEY" \
    ${http_proxy:+--env http_proxy="$http_proxy"} \
    ${https_proxy:+--env https_proxy="$https_proxy"} \
    "$SIF" python -c '
import sys, wandb
try:
    run = wandb.Api().run(f"{sys.argv[1]}/{sys.argv[2]}/{sys.argv[3]}")
except Exception as error:
    message = str(error).lower()
    print("absent" if "could not find" in message or "not found" in message else "unknown")
else:
    print(getattr(run, "lastHistoryStep", None) or 0)
' "$WANDB_ENTITY" "$WANDB_PROJECT" "$1" 2>/dev/null | tail -1
}

if [ "${1:-}" = append ]; then
  shift
  [ "$#" -gt 0 ] || { echo "usage: kit-wandb-sync.sh append <offline-run-dir>..." >&2; exit 1; }
  for run_dir in "$@"; do
    [ -d "$run_dir" ] || { echo "kit-wandb-sync: no such offline run dir: $run_dir" >&2; exit 1; }
    run_id="$(run_id_of_dir "$run_dir")" || {
      echo "kit-wandb-sync: no run-<id>.wandb datastore in $run_dir" >&2; exit 1; }
    before="$(server_history_step "$run_id")"
    echo "===== append | $(basename "$run_dir") -> $WANDB_ENTITY/$WANDB_PROJECT/$run_id (history at $before) ====="
    apptainer exec \
      --env WANDB_MODE=online \
      --env WANDB_API_KEY="$WANDB_API_KEY" \
      --env WANDB_CONSOLE=off \
      ${http_proxy:+--env http_proxy="$http_proxy"} \
      ${https_proxy:+--env https_proxy="$https_proxy"} \
      --bind "$WANDB_ROOT:$WANDB_ROOT" \
      --pwd "$WANDB_ROOT" \
      "$SIF" wandb sync --append --id "$run_id" \
        --project "$WANDB_PROJECT" --entity "$WANDB_ENTITY" "$run_dir"
    after="$(server_history_step "$run_id")"
    echo "      history $before -> $after"
    # An append that moved nothing has not failed loudly on its own: wandb prints "done"
    # either way. Say so here rather than let the operator read success into it.
    if [ "$before" = "$after" ]; then
      echo "kit-wandb-sync: append left the history at $after for $run_id -- nothing was ingested." >&2
      exit 1
    fi
  done
  exit 0
fi

if [ "${1:-}" = tensorboard ]; then
  shift
  [ "$#" -gt 0 ] || { echo "usage: kit-wandb-sync.sh tensorboard <run-dir>..." >&2; exit 1; }
  for run_dir in "$@"; do
    [ -d "$run_dir" ] || { echo "kit-wandb-sync: no such run dir: $run_dir" >&2; exit 1; }
    run_name="$(basename "$run_dir")"
    echo "===== tensorboard backfill | $run_name -> $WANDB_ENTITY/$WANDB_PROJECT ====="
    sync_log="$(mktemp)"
    apptainer exec \
      --env WANDB_MODE=online \
      --env WANDB_API_KEY="$WANDB_API_KEY" \
      --env WANDB_CONSOLE=off \
      ${http_proxy:+--env http_proxy="$http_proxy"} \
      ${https_proxy:+--env https_proxy="$https_proxy"} \
      --bind "$run_dir:/workspace/tb-run" \
      --pwd /workspace \
      "$SIF" wandb sync --sync-tensorboard \
        --project "$WANDB_PROJECT" --entity "$WANDB_ENTITY" \
        /workspace/tb-run 2>&1 | tee "$sync_log"

    # `wandb sync` ignores WANDB_NAME and assigns a random name like `apricot-shadow-7`,
    # which makes the backfilled run unfindable next to the runs it has to be compared
    # with. Recover the id it printed and rename through the API.
    run_id="$(grep -oE 'runs/[A-Za-z0-9]+' "$sync_log" | tail -1 | cut -d/ -f2)"
    rm -f "$sync_log"
    if [ -z "$run_id" ]; then
      echo "kit-wandb-sync: synced but could not parse a run id; rename $run_name by hand" >&2
      continue
    fi
    apptainer exec --env WANDB_API_KEY="$WANDB_API_KEY" "$SIF" \
      python -c "
import sys, wandb
run = wandb.Api().run(f'{sys.argv[1]}/{sys.argv[2]}/{sys.argv[3]}')
run.name = sys.argv[4]
run.tags = sorted(set(run.tags) | {'tb-backfill', 'no-video'})
run.update()
print(f'renamed {sys.argv[3]} -> {run.name}')
" "$WANDB_ENTITY" "$WANDB_PROJECT" "$run_id" "$run_name" 2>&1 | grep -v '^wandb:'
  done
  exit 0
fi

# Refuse to plain-sync an offline directory whose run already carries history on the
# server. That upload is silently lossy -- it keeps the server's history and overwrites
# everything else -- and it is the only way this script has ever destroyed evidence.
# `--sync-all` picks up exactly the directories with no `.synced` marker, so check those.
unsynced=()
while IFS= read -r candidate; do
  [ -n "$candidate" ] || continue
  datastore="$(find "$candidate" -maxdepth 1 -name 'run-*.wandb' -print -quit)"
  [ -n "$datastore" ] || continue
  [ -e "${datastore}.synced" ] && continue
  unsynced+=("$candidate")
done < <(find "$WANDB_ROOT/wandb" -maxdepth 1 -type d -name 'offline-run-*' 2>/dev/null | sort)

blocked=()
for candidate in "${unsynced[@]:-}"; do
  [ -n "$candidate" ] || continue
  run_id="$(run_id_of_dir "$candidate")" || continue
  step="$(server_history_step "$run_id")"
  case "$step" in
    absent|0) ;;
    unknown)
      echo "kit-wandb-sync: cannot reach the W&B API to check run $run_id. Refusing rather" >&2
      echo "                than risk a lossy plain sync. Retry when the API answers." >&2
      exit 1
      ;;
    *) blocked+=("$(basename "$candidate") -> $run_id (history at $step)") ;;
  esac
done

if [ "${#blocked[@]}" -gt 0 ]; then
  echo "kit-wandb-sync: these offline runs already have history on the server:" >&2
  printf '                %s\n' "${blocked[@]}" >&2
  echo "" >&2
  echo "A plain sync would keep that history and overwrite the summary, name and files," >&2
  echo "leaving the charts frozen at the old budget. This is a resume leg. Use:" >&2
  echo "" >&2
  echo "    kit-wandb-sync.sh append <offline-run-dir>..." >&2
  echo "" >&2
  echo "If you genuinely mean to overwrite, call \`wandb sync\` directly and say why in the" >&2
  echo "cluster ledger. This script will not do it for you." >&2
  exit 1
fi

# No --nv: syncing needs the network, not the GPU.
apptainer exec \
  --env WANDB_MODE=online \
  --env WANDB_API_KEY="$WANDB_API_KEY" \
  --env WANDB_PROJECT="$WANDB_PROJECT" \
  ${http_proxy:+--env http_proxy="$http_proxy"} \
  ${https_proxy:+--env https_proxy="$https_proxy"} \
  --bind "$WANDB_ROOT:/workspace/wandb-root" \
  --pwd /workspace/wandb-root \
  "$SIF" wandb sync --sync-all wandb
