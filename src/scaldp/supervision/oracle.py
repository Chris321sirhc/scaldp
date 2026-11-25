"""Compatibility delegate. Logic lives in scaldp.envs.oracle_labels (R9 M6).
This name is an alias of that module, so attribute patches reach the code that runs.
Do not edit or patch this module."""

import sys
import scaldp.envs.oracle_labels as _owner

for _name in getattr(
    _owner, "__all__", [n for n in dir(_owner) if not n.startswith("_")]
):
    globals()[_name] = getattr(_owner, _name)


def __getattr__(name: str):
    return getattr(_owner, name)


sys.modules[__name__] = _owner
