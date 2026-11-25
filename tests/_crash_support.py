"""Test support for subprocesses that are meant to die by a signal.

Standard library only, so any test package can import it.
"""

from __future__ import annotations

import sys

# Runs inside the child, after exec. A parent-side preexec_fn cannot do this job,
# because execve resets the dumpable flag to 1. PR_SET_DUMPABLE=0 stops the kernel
# from handing an expected core to systemd-coredump, so no coredump entry and no
# desktop crash popup appear. SIGABRT still terminates the child, and the parent
# still sees -signal.SIGABRT. Only this child changes; real crashes elsewhere keep
# normal coredump handling.
_NON_DUMPABLE_ABORT = """\
import ctypes, os, sys
if sys.platform.startswith("linux"):
    PR_SET_DUMPABLE = 4
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
os.abort()
"""


def expected_abort_child_argv() -> list[str]:
    """Return argv for a Python child that aborts without leaving a core dump."""
    return [sys.executable, "-c", _NON_DUMPABLE_ABORT]
