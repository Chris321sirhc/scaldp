"""Compatibility alias for the run-composition family registry."""

import sys

from scaldp.runs import family_registry as _owner

if __name__ == "__main__":
    raise SystemExit(_owner.main())
else:
    # Keep direct spec_from_file_location callers able to inspect public names.
    globals().update(
        {
            name: value
            for name, value in vars(_owner).items()
            if not name.startswith("__")
        }
    )
    sys.modules[__name__] = _owner
