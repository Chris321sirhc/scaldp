"""Compatibility alias for scaldp.config_guided."""

import sys

from scaldp import config_guided as _owner

# Keep direct spec_from_file_location callers able to inspect public names.
globals().update(
    {name: value for name, value in vars(_owner).items() if not name.startswith("__")}
)
sys.modules[__name__] = _owner
