#!/bin/bash
# Probe bwUniCluster 3.0 before committing to a run. Two modes:
#
#   kit-probe.sh wait [-p PARTITION] [-t TIME] [-g GRES]
#       Ask the scheduler for a start-time estimate WITHOUT submitting anything
#       (`sbatch --test-only`). Free, safe, and the only reliable way to measure
#       contention here: this site denies `sinfo` and `scontrol show node`, and
#       `squeue` returns only your own jobs, so queue depth is not observable.
#
#       Wait times drift hard. The identical gpu_h100 probe returned ~5 h and
#       ~7.4 h 48 minutes apart during site measurement. Re-probe immediately
#       before a long submit; never plan against a recorded figure.
#
#   kit-probe.sh egress [-p PARTITION]
#       Submit a real ~5-minute compute job (default partition: dev_gpu_h100)
#       that tests whether COMPUTE nodes can reach the internet. Login nodes
#       have direct outbound access; compute nodes are undocumented, and the
#       answer decides whether training logs to wandb live (WANDB_MODE=online)
#       or is captured offline and synced after. Pass -p to target the partition
#       whose nodes the question is about, e.g. `-p gpu_h100_il` answers for the
#       uc2 _il hardware. This SUBMITS A JOB — the one mode here that writes to
#       the cluster.
set -euo pipefail

MODE="${1:?usage: kit-probe.sh <wait|egress> [options]}"; shift || true

case "$MODE" in
  wait)
    PARTITION="gpu_h100"
    TIME="24:00:00"
    GRES="gpu:1"
    while getopts "p:t:g:" opt; do
      case "$opt" in
        p) PARTITION="$OPTARG" ;;
        t) TIME="$OPTARG" ;;
        g) GRES="$OPTARG" ;;
        *) echo "usage: kit-probe.sh wait [-p PARTITION] [-t TIME] [-g GRES]" >&2; exit 2 ;;
      esac
    done

    echo "===== idle nodes per partition (sinfo_t_idle) ====="
    sinfo_t_idle 2>/dev/null || echo "(sinfo_t_idle unavailable)"

    echo
    echo "===== start-time estimate: $PARTITION, $TIME, $GRES (nothing submitted) ====="
    date '+probed at %F %T %Z'
    sbatch --test-only \
      --partition="$PARTITION" --time="$TIME" --gres="$GRES" \
      --nodes=1 --cpus-per-task=24 \
      --wrap="hostname" 2>&1
    ;;

  egress)
    # Kept inline rather than in an .sbatch file: it is a one-off question, and
    # once answered the answer belongs in kit-env.sh's WANDB_MODE default.
    PARTITION="dev_gpu_h100"
    while getopts "p:" opt; do
      case "$opt" in
        p) PARTITION="$OPTARG" ;;
        *) echo "usage: kit-probe.sh egress [-p PARTITION]" >&2; exit 2 ;;
      esac
    done
    echo "===== compute-node egress test: 5 min on $PARTITION ====="
    echo "This SUBMITS a job. Results land in slurm-logs/kit-egress-<jobid>.out."
    mkdir -p slurm-logs
    sbatch --partition="$PARTITION" --time=00:05:00 --gres=gpu:1 \
      --nodes=1 --cpus-per-task=8 \
      --job-name=kit-egress \
      --output="slurm-logs/kit-egress-%j.out" \
      --error="slurm-logs/kit-egress-%j.out" \
      --wrap='
        echo "host: $(hostname)"
        for url in https://api.wandb.ai https://pypi.org https://github.com; do
          if curl -sS --max-time 20 -o /dev/null -w "%{http_code}" "$url" > /tmp/code 2>/tmp/err; then
            echo "REACHABLE   $url  (HTTP $(cat /tmp/code))"
          else
            echo "UNREACHABLE $url  ($(head -1 /tmp/err))"
          fi
        done
        echo "proxy env: http_proxy=${http_proxy:-<unset>} https_proxy=${https_proxy:-<unset>}"
      '
    echo
    echo "Check with: containers/kit-status.sh   (or tail the slurm-logs file)"
    ;;

  *)
    echo "unknown mode: $MODE (expected 'wait' or 'egress')" >&2
    exit 2
    ;;
esac
