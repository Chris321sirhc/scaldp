#!/usr/bin/env bash
# Step 2: build the Apptainer image from containers/Apptainer.def and write the
# runtime receipt the checkpoint-grid scorer requires.
#
#   ./build.sh               build $SIF (from site.env), then write receipts
#   ./build.sh --rebuild     replace an existing $SIF
#   ./build.sh --receipts    keep the existing $SIF, rewrite receipts only
#
# The build needs network access (apt, uv, PyPI) and `apptainer build
# --fakeroot`. If the login node refuses fakeroot, run this script inside a
# short CPU job (README, "Troubleshooting"). Outputs:
#   $SIF                                   the image
#   $LOGS/receipts/sif-build.json          definition/lock hashes + SIF hash
#   $LOGS/receipts/runtime-evidence.json   what eval_checkpoint_grid.py checks
#   $LOGS/receipts/image-digest            sha256:<SIF hash>
#   .scaldp-commit, .scaldp-mjlab-commit   source stamps (kept if present)
#   .scaldp-tree.sha256                    byte inventory of this checkout
set -euo pipefail

mode=build
case "${1:-}" in
  "") ;;
  --rebuild) mode=rebuild ;;
  --receipts) mode=receipts ;;
  *) echo "usage: $0 [--rebuild|--receipts]" >&2; exit 2 ;;
esac

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO SITE=external
# shellcheck source=containers/site-profile.sh
source "$REPO/containers/site-profile.sh"
scaldp_site_resources
scaldp_site_init

runtime="$(command -v apptainer || command -v singularity || true)"
[[ -n "$runtime" ]] || { echo "build.sh: neither apptainer nor singularity is on PATH (see SITE_RUNTIME_SETUP in site.env)" >&2; exit 2; }
command -v python3 >/dev/null || { echo "build.sh: python3 is needed on this host for the receipts" >&2; exit 2; }

# --- source stamps --------------------------------------------------------------
# The package ships them (cut from a named scaldp commit). A git checkout of
# the development repository derives them.
if [[ ! -s "$REPO/.scaldp-commit" || ! -s "$REPO/.scaldp-mjlab-commit" ]]; then
  if git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1 && [[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then
    git -C "$REPO" rev-parse HEAD > "$REPO/.scaldp-commit"
    git -C "$REPO/unitree_rl_mjlab" rev-parse HEAD > "$REPO/.scaldp-mjlab-commit"
  else
    echo "build.sh: missing .scaldp-commit/.scaldp-mjlab-commit and no clean git checkout to derive them" >&2
    exit 2
  fi
fi

receipts="$LOGS/receipts"
mkdir -p "$receipts" "$CACHE"

# --- image ----------------------------------------------------------------------
if [[ "$mode" == receipts ]]; then
  [[ -f "$SIF" ]] || { echo "build.sh: --receipts needs an existing $SIF" >&2; exit 2; }
else
  if [[ -e "$SIF" && "$mode" != rebuild ]]; then
    echo "build.sh: $SIF exists; pass --rebuild to replace it or --receipts to keep it" >&2
    exit 2
  fi
  export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$CACHE/apptainer}"
  export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SITE_TMPDIR:-$SITE_SCRATCH/tmp}}"
  mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
  echo "build.sh: building $SIF from containers/Apptainer.def (needs network; takes 10-30 min)"
  partial="$SIF.partial-$$"
  # %files paths in the definition are relative to containers/.
  (cd "$REPO/containers" && "$runtime" build ${BUILD_FLAGS:---fakeroot} "$partial" Apptainer.def)
  mv -f "$partial" "$SIF"
  python3 "$REPO/containers/external/receipt.py" image \
    --repo "$REPO" --sif "$SIF" --out "$receipts" --builder "$("$runtime" --version)"
fi
[[ -f "$receipts/sif-build.json" ]] || { echo "build.sh: $receipts/sif-build.json missing; run ./build.sh --rebuild" >&2; exit 2; }

# --- runtime receipt + check with the scorer's own verifier ----------------------
python3 "$REPO/containers/external/receipt.py" runtime --repo "$REPO" --sif "$SIF" --out "$receipts"
"$runtime" exec --bind "$REPO:/workspace" --bind "$LOGS:/workspace/logs" --pwd /workspace \
  --env PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab \
  "$SIF" python containers/external/receipt.py verify \
  --evidence /workspace/logs/receipts/runtime-evidence.json
echo "build.sh: image $SIF ($(cat "$receipts/image-digest")) and receipts in $receipts verified"
