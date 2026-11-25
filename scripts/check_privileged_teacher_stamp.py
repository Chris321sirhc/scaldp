"""Compatibility delegate. Logic lives in scaldp.tooling.check_privileged_teacher_stamp (R8 wave 4).
Imports by name return that module, so attribute patches reach the code that runs.
A file-path load gets this stub, whose attribute reads forward to that module.
Do not edit or patch this module."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if Path(_SRC).is_dir() and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import scaldp.tooling.check_privileged_teacher_stamp as _owner  # noqa: E402


def __getattr__(name):
    return getattr(_owner, name)


if __name__ == "__main__":
    sys.exit(_owner.main())
else:
    sys.modules[__name__] = _owner
