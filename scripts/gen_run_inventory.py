"""Compatibility delegate. Logic lives in scaldp.tooling.gen_run_inventory (R8 wave 4)."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if Path(_SRC).is_dir() and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from scaldp.tooling.gen_run_inventory import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
