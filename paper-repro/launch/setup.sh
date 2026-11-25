#!/usr/bin/env bash
# One-shot environment setup. Safe to re-run; every step is idempotent.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

echo "== 1/4 sync the environment =="
uv sync --locked

echo "== 2/4 clear jaxlib's executable-stack marker =="
# Not optional. jaxlib 0.5.1 ships xla_extension.so marked RWE, kernels from ~6.x
# refuse it, and `import jax` dies. Must run after every `uv sync`.
uv run python scripts/fix_execstack.py

echo "== 3/4 vendor the upstream archive =="
uv run python scripts/setup_vendor.py

echo "== 4/4 prove both stacks import together =="
uv run python scripts/stack_smoke.py

echo
echo "Ready. Next:  DRY_RUN=1 ./launch/train.sh"
