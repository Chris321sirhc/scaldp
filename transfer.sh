#!/usr/bin/env bash
# Step 4: once every leg has finished, pack the results with a sha256 manifest
# and send them to KIT.
#
#   ./transfer.sh            print the expected size and the exact commands
#   ./transfer.sh --run      run them: mkdir, rsync, then sha256sum -c on KIT
#   ./transfer.sh --bundle   write one tar plus its sha256 instead, for any other channel
#   add --smoke for the smoke campaign, --h1a for the 72-run H1a campaign (the default is the
#   42-run final), --allow-incomplete to send a partial campaign
#
# Target: $TRANSFER_KIT_USER@$TRANSFER_KIT_HOST (site.env), into the KIT home
# directory under ~/supervisor-runs/<campaign>-<date>/. You type your own password
# and OTP; one SSH connection is reused for all three steps, so you
# authenticate once. This script never reads or stores credentials.
set -euo pipefail

action=print slug=2026-10-17-go2-depth-final-mixed allow=()
for arg in "$@"; do
  case "$arg" in
    --run) action=run ;;
    --bundle) action=bundle ;;
    --smoke) slug=2026-10-17-go2-depth-final-smoke ;;
    --h1a) slug=2026-10-18-go2-depth-h1a ;;
    --allow-incomplete) allow=(--allow-incomplete) ;;
    *) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO SITE=external
source "$REPO/containers/site-profile.sh"
scaldp_external_site_file
: "${SITE_SCRATCH:?site.env: SITE_SCRATCH is empty}"
LOGS="${LOGS:-$SITE_SCRATCH/scaldp-logs}"
user="${TRANSFER_KIT_USER:?site.env: set TRANSFER_KIT_USER}"
host="${TRANSFER_KIT_HOST:?site.env: set TRANSFER_KIT_HOST}"

stamp="$(date -u +%Y-%m-%d)"
name="$slug-$stamp"
manifest="$LOGS/$slug/MANIFEST-$stamp.sha256"
list="$LOGS/$slug/FILES-$stamp.txt"
python3 "$REPO/containers/external/pack.py" --logs "$LOGS" --campaign "$slug" \
  --slurm-logs "$REPO/slurm-logs" --manifest "$manifest" "${allow[@]}" > "$list"
manifest_rel="$slug/MANIFEST-$stamp.sha256"
bytes="$(cd "$LOGS" && xargs -d '\n' stat -c %s < "$list" | awk '{s+=$1} END {print s}')"
echo "transfer.sh: $(wc -l < "$list") files, $(awk -v b="$bytes" 'BEGIN {printf "%.2f GB", b/1e9}') to send"

if [[ "$action" == bundle ]]; then
  bundle="$LOGS/transfer/$name.tar"
  mkdir -p "$LOGS/transfer"
  tar -C "$LOGS" -cf "$bundle" -T "$list"
  (cd "$LOGS/transfer" && sha256sum "$name.tar" > "$name.tar.sha256")
  echo "transfer.sh: wrote $bundle and $bundle.sha256"
  echo "Receiver: sha256sum -c $name.tar.sha256 && mkdir $name && tar -C $name -xf $name.tar && (cd $name && sha256sum -c $manifest_rel)"
  exit 0
fi

control="$HOME/.ssh/scaldp-transfer-%r@%h:%p"
ssh_opts=(-o ControlMaster=auto -o "ControlPath=$control" -o ControlPersist=15m)
dest="supervisor-runs/$name"
steps=(
  "ssh ${ssh_opts[*]} $user@$host 'mkdir -p ~/$dest'"
  "cd $LOGS && rsync -a --partial --files-from=$list -e 'ssh ${ssh_opts[*]}' ./ $user@$host:$dest/"
  "ssh ${ssh_opts[*]} $user@$host 'cd ~/$dest && sha256sum -c --quiet $manifest_rel && echo MANIFEST OK'"
)
if [[ "$action" == print ]]; then
  echo "Run these from this login node (or rerun with --run):"
  printf '  %s\n' "${steps[@]}"
  exit 0
fi
mkdir -p "$HOME/.ssh"
ssh "${ssh_opts[@]}" "$user@$host" "mkdir -p ~/$dest"
(cd "$LOGS" && rsync -a --partial --files-from="$list" -e "ssh ${ssh_opts[*]}" ./ "$user@$host:$dest/")
ssh "${ssh_opts[@]}" "$user@$host" "cd ~/$dest && sha256sum -c --quiet $manifest_rel && echo MANIFEST OK"
echo "transfer.sh: done; results in $user@$host:~/$dest"
