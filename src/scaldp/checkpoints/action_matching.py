"""Compatibility alias for scaldp.runs.action_matching_checkpoint."""

import sys

from scaldp.runs import action_matching_checkpoint as _owner

# Keep direct spec_from_file_location callers able to inspect public names.
globals().update(
    {name: value for name, value in vars(_owner).items() if not name.startswith("__")}
)
sys.modules[__name__] = _owner
