#!/usr/bin/env bash
# Refuse to sync onto a sick filesystem.
#
# 2026-08-29: pfs7dat6-OST0005 went down while $HOME/scaldp lived on it. rsync
# reported "Cannot send after transport endpoint shutdown" on 13 % of files and
# exited 23. A sync that half-lands is worse than no sync: the job reads the tree
# at start, so some cells would run new code and some old, silently. This script
# is the gate that stops that. It reads and it counts; it changes nothing.
#
#   bash containers/kit-sync-preflight.sh          # gate only
set -uo pipefail
REMOTE=${REMOTE:-kit-cluster}
ROOT=${ROOT:-scaldp}
SSH="ssh -o BatchMode=yes $REMOTE"

fail=0

echo "== ssh master"
if ! ssh -O check "$REMOTE" >/dev/null 2>&1; then
  echo "FAIL  no ControlMaster for $REMOTE. Chris must authenticate once."
  exit 1
fi
echo "PASS  master is up"

echo "== lustre targets"
bad_osts=$($SSH "lfs check servers 2>&1 | grep -iv ' active' | head -20" || true)
if [ -n "$bad_osts" ]; then
  echo "FAIL  one or more targets are not active:"
  printf '  %s\n' "$bad_osts"
  fail=1
else
  echo "PASS  all targets active"
fi

echo "== readability of the tree we sync into"
# NUL-delimited. An earlier version word-split find's output, so the two files on
# the cluster with spaces in their names ("... P (1).pdf", "plot_collected_data
# copy.py") each became two nonexistent paths and reported as four unreadable
# files. That looked exactly like a storage fault and was not one.
read -r ok bad < <($SSH "ok=0; bad=0
  while IFS= read -r -d '' f; do
    if stat -c %s \"\$f\" >/dev/null 2>&1; then ok=\$((ok+1)); else bad=\$((bad+1)); fi
  done < <(find ~/$ROOT -maxdepth 4 -type f -print0 2>/dev/null)
  echo \$ok \$bad")
echo "      stat ok=$ok unreadable=$bad"
if [ "${bad:-1}" -ne 0 ]; then
  echo "FAIL  $bad files under ~/$ROOT cannot be stat'd. Do not sync."
  fail=1
else
  echo "PASS  every file readable"
fi

echo "== queue is empty of PENDING cells"
pending=$($SSH "squeue --me -h -t PENDING | wc -l" || echo 999)
echo "      pending=$pending"
if [ "$pending" -ne 0 ]; then
  echo "FAIL  $pending cells are PENDING. They resolve code at job start, so a sync now"
  echo "      would give siblings different code. Wait for zero."
  fail=1
else
  echo "PASS  nothing pending"
fi

if [ "$fail" -ne 0 ]; then
  echo
  echo "PREFLIGHT FAILED. Do not sync and do not submit."
  exit 2
fi
echo
echo "PREFLIGHT PASSED."
