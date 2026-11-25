#!/bin/bash
# Shared pre-compute preflight. Source or call before spending queue time.
#
#   bash containers/kit-preflight.sh mjlab.tasks src.tasks safe_rl.envs
#
# Two checks, both inside the image so they test the real interpreter:
#
#   1. SHADOWING. A flat module at the repository root wins over an installed package of
#      the same name, because the launchers put /workspace (the repo root) on PYTHONPATH.
#      This killed job 6531166 at 38 s after a 6.7 h queue wait.
#   2. IMPORTABILITY. Every module the job will import, imported for real. `rsync` runs
#      without --delete and never removes anything, so a directory can exist on the cluster
#      while holding the wrong contents -- which is exactly how job 6581229 died at 78 s:
#      `~/scaldp/safe_rl/` existed but held YAML configs, so `import safe_rl` resolved to an
#      empty namespace package instead of failing at path setup.
#
# Exit 2 on failure, so a launcher can `|| exit 2` and cost seconds instead of minutes.

set -euo pipefail

REPO="${REPO:-$HOME/scaldp}"
SIF="${SIF:?kit-preflight.sh needs SIF; source containers/kit-env.sh first}"
PYTHONPATH_ARG="${PREFLIGHT_PYTHONPATH:-/workspace/src:/workspace:/workspace/unitree_rl_mjlab:/workspace/safe_rl}"

modules=("$@")
if [ "${#modules[@]}" -eq 0 ]; then
  modules=(mjlab.tasks src.tasks)
fi

apptainer exec --bind "$REPO:/workspace" --pwd /workspace \
  --env "PYTHONPATH=$PYTHONPATH_ARG" "$SIF" python - "${modules[@]}" <<'PYEOF'
import importlib, importlib.util, pathlib, sys

failures = []

# 1. shadowing
for path in sorted(pathlib.Path("/workspace").glob("*.py")):
    name = path.stem
    if name in {"__init__", "setup"}:
        continue
    saved = sys.path
    sys.path = [p for p in saved if p not in ("", "/workspace")]
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        spec = None
    finally:
        sys.path = saved
    if spec is not None and spec.origin and "site-packages" in str(spec.origin):
        failures.append(f"SHADOW: /workspace/{path.name} shadows {spec.origin}")

# 2. importability
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception as error:
        failures.append(f"IMPORT: {name} -> {type(error).__name__}: {error}")

if failures:
    print("PREFLIGHT FAILED:")
    for line in failures:
        print("  " + line)
    raise SystemExit(2)

print(f"[preflight] ok — no shadowing; imported: {', '.join(sys.argv[1:])}")
PYEOF
