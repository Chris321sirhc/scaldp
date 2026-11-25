"""Compatibility delegate. Logic lives in scaldp.training_eval.eval_routed_stratified (R8 wave 4).
Imports by name return that module, so attribute patches reach the code that runs.
A file-path load gets this stub, whose attribute reads forward to that module.
Do not edit or patch this module, except the EF6b `--eval-spec` branch below:
the owner may not import scaldp.eval (concern matrix), so the branch sits here."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if Path(_SRC).is_dir() and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import scaldp.training_eval.eval_routed_stratified as _owner  # noqa: E402


def __getattr__(name):
    return getattr(_owner, name)


if __name__ == "__main__":
    from scaldp.eval import legacy_routes

    if legacy_routes.requested(sys.argv[1:]):
        raise SystemExit(legacy_routes.main("eval_routed_stratified"))
    _owner.main()
else:
    sys.modules[__name__] = _owner
