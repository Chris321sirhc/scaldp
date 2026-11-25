"""Compatibility delegate. Logic lives in scaldp.playback.adapters.trudi (R7).
This name is an alias of that module, so attribute patches reach the code that runs.
Do not edit or patch this module."""

import sys
from pathlib import Path

# Legacy root bootstrap: the safe_rl payload in rsl.py imports viewers.shared from
# a container where only scripts/ and src/ of this checkout are reachable.
_SRC = str(Path(__file__).resolve().parents[2] / "src")
if Path(_SRC).is_dir() and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import scaldp.playback.adapters.trudi as _owner  # noqa: E402

sys.modules[__name__] = _owner
