#!/bin/bash
# Fail-fast artifact preflight for the retained multi-head KD exploration launcher.
# This checks the four manifest-declared PPO checkpoints before any training container starts.

set -euo pipefail

REPO="${1:-${REPO:-$HOME/scaldp}}"
MANIFEST="$REPO/configs/karam_specialists/artifacts.json"

# These are the top-level packages declared by the retained and action-matching KIT
# launchers' import preflights. A repository-root <package>.py wins over the installed
# package once /workspace is placed on PYTHONPATH, so reject it before Apptainer starts.
declared_top_level_packages=(mjlab src trudi scaldp eval)
shadowing_paths=()
for package in "${declared_top_level_packages[@]}"; do
  candidate="$REPO/${package}.py"
  if [ -f "$candidate" ]; then
    shadowing_paths+=("$candidate")
  fi
done

if [ "${#shadowing_paths[@]}" -gt 0 ]; then
  echo "KIT STUDENT PREFLIGHT FAILED: repository-root module shadows an installed package." >&2
  for path in "${shadowing_paths[@]}"; do
    echo "  offending path: $path" >&2
    echo "  safe remediation: stop, resync matching source -> destination pairs, and have the parent inspect it." >&2
    echo "    Do not delete or move remote files from this preflight." >&2
  done
  echo "No Apptainer or GPU launch was attempted." >&2
  exit 2
fi

if [ ! -r "$MANIFEST" ]; then
  echo "KIT STUDENT PREFLIGHT FAILED: teacher manifest is missing: $MANIFEST" >&2
  echo "Sync the manifest and teacher artifacts before resubmitting." >&2
  exit 2
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "KIT STUDENT PREFLIGHT FAILED: python3 is required to verify $MANIFEST" >&2
  echo "Run this launcher on the KIT login/compute environment with python3 available." >&2
  exit 2
fi

python3 - "$REPO" "$MANIFEST" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
manifest_path = Path(sys.argv[2]).resolve()

try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_root = (repo / manifest["artifact_root"]).resolve()
    specialists = manifest["specialists"]
except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
    print(f"KIT STUDENT PREFLIGHT FAILED: cannot read teacher manifest: {error}", file=sys.stderr)
    raise SystemExit(2)

if not isinstance(specialists, dict) or len(specialists) != 4:
    print(
        "KIT STUDENT PREFLIGHT FAILED: expected exactly four manifest-declared PPO specialists "
        f"under {manifest_path}, found {len(specialists) if isinstance(specialists, dict) else 'invalid data'}.",
        file=sys.stderr,
    )
    raise SystemExit(2)

failures: list[str] = []
verified: list[str] = []
for family, record in specialists.items():
    try:
        checkpoint = record["checkpoint"]
        relative_path = Path(checkpoint["path"])
        expected = str(checkpoint["sha256"])
        path = (artifact_root / relative_path).resolve()
        path.relative_to(artifact_root)
    except (KeyError, TypeError, ValueError) as error:
        failures.append(f"{family}: malformed checkpoint record ({error})")
        continue

    if not path.is_file():
        failures.append(f"{family}: missing {path} (expected SHA256 {expected})")
        continue

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        failures.append(f"{family}: SHA256 mismatch for {path}: got {actual}, expected {expected}")
    else:
        verified.append(family)

if failures:
    print("KIT STUDENT PREFLIGHT FAILED: synchronize all four PPO teacher checkpoints before training.", file=sys.stderr)
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    print("Required artifact sync from the local repository root:", file=sys.stderr)
    print(
        "  rsync -a --exclude='.git' --exclude='__pycache__' "
        "artifacts/karam_specialists/ kit-cluster:~/scaldp/artifacts/karam_specialists/",
        file=sys.stderr,
    )
    raise SystemExit(2)

print(
    "[student-preflight] PASS — verified 4 manifest-declared PPO teacher checkpoints "
    f"({', '.join(sorted(verified))}) against SHA256."
)
PY
