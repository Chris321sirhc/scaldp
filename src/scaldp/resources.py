"""Resolve typed external roots without searching ancestors or the working directory.

Scope: Configuration, evaluation data, native assets and provenance source roots.
Non-goals: No package data, simulator imports or configuration parsing.
Shapes: Path inputs and outputs only.
Dtype/device: No tensors.
RNG: No draws.
Gradients: No graph.
State identity: Roots are resolved at use time, without cached mount state.
Configuration: Explicit root, SCALDP_<KIND>_ROOT, fixed checkout, then refusal.
Code identity: source_root(require_running=True) also refuses a root whose
src/scaldp is not the imported scaldp package, so provenance never records the
commit or file hashes of a tree other than the running code.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

__all__ = [
    "SourceRootMismatchError",
    "config_root",
    "eval_root",
    "native_root",
    "source_root",
]


class SourceRootMismatchError(RuntimeError):
    """The source root's src/scaldp is not the imported scaldp package."""


@lru_cache(maxsize=32)
def _path(value):
    # Preserve Path object identity for historical aliases; never cache validation.
    return Path(value)


def _root(explicit, *, kind, environment_name, relative, marker=""):
    return _select(explicit, kind, environment_name, relative, marker)[0]


def _select(explicit, kind, environment_name, relative, marker=""):
    """Return (root, source), where source names what chose the root."""
    checkout = Path(__file__).resolve().parents[2] / relative
    environment = os.environ.get(environment_name)
    if explicit is not None:
        selected, source = Path(explicit), "explicit"
    elif environment is not None:
        selected, source = Path(environment), environment_name
    else:
        selected, source = checkout, "checkout"
    if (source != environment_name or environment) and (selected / marker).is_dir():
        return _path(str(selected)), source
    raise FileNotFoundError(
        f"{kind} root unavailable: tried {source}={str(selected)!r}; "
        f"explicit={explicit!r}, {environment_name}={environment!r}, "
        f"checkout={str(checkout)!r}. Set {environment_name[7:-5].lower()}_root= or "
        f"{environment_name} to the external {kind.lower()} directory"
        f"{f' containing {marker}/' if marker else ''}. "
        "Explicit and environment roots do not fall back."
    )


def config_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the configs directory (trudi/ and logging/ stay external)."""
    return _root(
        explicit,
        kind="Configuration",
        environment_name="SCALDP_CONFIG_ROOT",
        relative="configs",
    )


def eval_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the independent evaluator data directory."""
    return _root(
        explicit, kind="Eval", environment_name="SCALDP_EVAL_ROOT", relative="eval"
    )


def native_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the native checkout containing src/assets/ robot XMLs."""
    return _root(
        explicit,
        kind="Native",
        environment_name="SCALDP_NATIVE_ROOT",
        relative="unitree_rl_mjlab",
        marker="src/assets",
    )


def source_root(
    explicit: str | os.PathLike[str] | None = None, *, require_running: bool = False
) -> Path:
    """Resolve the repository source tree used for code provenance.

    require_running=True is for code identity (git commit, dirty flag, file
    hashes): it refuses a root whose src/scaldp is not the directory the running
    scaldp package was imported from. An installed wheel with SCALDP_SOURCE_ROOT
    pointing at a checkout refuses here on purpose; its files are not that tree.
    """
    root, source = _select(
        explicit, "Source", "SCALDP_SOURCE_ROOT", relative="", marker="src/scaldp"
    )
    if require_running:
        running = Path(sys.modules["scaldp"].__file__).resolve().parent
        claimed = (root / "src" / "scaldp").resolve()
        if claimed != running:
            raise SourceRootMismatchError(
                f"Source root chosen by {source} is not the running code: "
                f"{source}={str(root)!r} gives src/scaldp={str(claimed)!r}, but "
                f"scaldp was imported from {str(running)!r}. Point "
                "SCALDP_SOURCE_ROOT (or the explicit root) at the checkout that "
                "holds the imported package, or unset it."
            )
    return root
