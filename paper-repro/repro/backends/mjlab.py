"""mjlab backend for our arm.

Deliberately a thin re-export. The wrapper itself lives in the vendored tree, at
`src/env_utils/torch_wrappers/mjlab_env.py`, added by
`patches/0002-mjlab-backend.patch`, so that both arms construct the identical
environment object: the reference reaches it through its own `make_envs`, and we
import the same module here. Two wrappers with the same intent would be free to
drift, and an environment drift is indistinguishable from an algorithm drift in the
final comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "trudi-b564c531"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from src.env_utils.torch_wrappers.mjlab_env import (  # noqa: E402
    MjlabEnvWrapper,
    enable_mjlab_imports,
    make_mjlab_env,
)

__all__ = ["MjlabEnvWrapper", "enable_mjlab_imports", "make_mjlab_env"]
