"""Compatibility forwarder. Logic lives in scaldp.eval.preflight.
Kept because: the pinned native train.py imports these four hooks.
Do not edit or patch this module.
"""

from scaldp.eval.preflight import (
    resolve_declaration,
    prepare_ppo,
    check_ppo_live,
    write_record,
)

__all__ = ["resolve_declaration", "prepare_ppo", "check_ppo_live", "write_record"]
