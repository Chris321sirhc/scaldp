"""Compatibility delegate. Logic lives in scaldp.playback.ppo_router_demo (R8).
This name is an alias of that module, so attribute patches reach the code that runs.
Do not edit or patch this module."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if Path(_SRC).is_dir() and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import scaldp.playback.ppo_router_demo as _owner  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    sys.modules[__name__] = _owner
