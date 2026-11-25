"""Path safety: explicit roots, no symlinks, no escape, no output collisions.

Every path the runner touches resolves inside a declared root (a run
directory, an `input_root`, the output root, or the W&B cache root). `..` is
allowed only when the resolved path stays inside its declared root. Symlinks
are rejected on sources and outputs alike.
"""

from __future__ import annotations

from pathlib import Path

from .errors import UnsafePathError


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def reject_symlink(path: Path, *, what: str) -> None:
    if path.is_symlink():
        raise UnsafePathError(f"{what} must not be a symlink: {path}")


def resolve_source(
    path: Path, root: Path, *, what: str, must_exist: bool = True
) -> Path:
    """Resolve one source path relative to its declared root and refuse
    escape, symlinks, and (optionally) absence.

    The symlink check runs on the DECLARED path before it is resolved: once
    resolved, a symlink's target (a regular file inside the root) would pass,
    and the contract rejects symlinked sources outright.
    """
    declared = root / path
    if must_exist:
        if not declared.exists():
            raise UnsafePathError(f"{what} does not exist: {path}")
        reject_symlink(declared, what=what)
    resolved = declared.resolve(strict=False)
    if not _is_within(resolved, root.resolve(strict=False)):
        raise UnsafePathError(f"{what} escapes its declared root: {path}")
    return resolved


def resolve_output_root(value: Path, run_dirs: list[Path]) -> Path:
    """Resolve and validate the analysis output root.

    Rejects: symlinks, an output root inside any selected run directory, an
    output root equal to a source root, and non-directories. Never creates
    the directory; dry-run relies on that.
    """
    path = Path(value)
    if path.is_symlink():
        raise UnsafePathError(f"output root must not be a symlink: {path}")
    resolved = path.resolve(strict=False)
    for run_dir in run_dirs:
        source_root = Path(run_dir).resolve(strict=False)
        if resolved == source_root:
            raise UnsafePathError(
                f"output root must not equal a selected run directory: {run_dir}"
            )
        if _is_within(resolved, source_root):
            raise UnsafePathError(
                f"output root must not lie inside a selected run directory: {run_dir}"
            )
    if path.exists() and not path.is_dir():
        raise UnsafePathError(f"output root exists and is not a directory: {path}")
    return resolved


def safe_output_path(output_root: Path, relative: str) -> Path:
    """Join one planned artifact name below the output root; refuse escape."""
    destination = (output_root / relative).resolve(strict=False)
    if not _is_within(destination, output_root.resolve(strict=False)):
        raise UnsafePathError(
            f"refusing output path outside the output root: {relative}"
        )
    reject_symlink(
        destination.parent if not destination.exists() else destination,
        what="output path",
    )
    return destination


def check_replacements(
    output_root: Path,
    planned: dict[str, Path],
    prior_owned: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Refuse overwriting entries the plan does not own.

    An existing entry may be replaced only when it is a regular file claimed
    by the prior runner-owned bundle (prior_owned holds its relative paths).
    Symlinks, directories, and unowned regular files are refused. Safe to
    call before the output root exists: missing planned paths pass.
    """
    for relative, destination in planned.items():
        if not destination.exists() and not destination.is_symlink():
            continue
        if destination.is_symlink():
            raise UnsafePathError(f"planned output is a symlink: {relative}")
        if destination.is_dir():
            raise UnsafePathError(f"planned output is a directory: {relative}")
        if relative not in prior_owned:
            raise UnsafePathError(
                f"refusing to overwrite a file the prior bundle does not own: {relative}"
            )
