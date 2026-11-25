"""Stable hashing helpers shared by adapters, provenance, and the runner."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> tuple[str, int]:
    """Hash one stable regular file; refuse a file changed during the read."""
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise OSError(f"file changed during hashing: {path}")
    return digest.hexdigest(), after.st_size


def file_identity(path: Path, *, declared_path: str | None = None) -> dict[str, Any]:
    """Provenance identity for one input file: declared path, resolved posix
    path, sha256, size."""
    digest, size = sha256_file(path)
    return {
        "path": declared_path if declared_path is not None else path.as_posix(),
        "resolved_path": path.resolve(strict=True).as_posix(),
        "sha256": digest,
        "size_bytes": size,
    }
