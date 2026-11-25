#!/usr/bin/env python3
"""Extract the upstream TruDi archive into a gitignored vendor/ tree.

Fails closed on a hash mismatch: the whole reproduction rests on running the exact
code the paper's authors handed over, so an unverified archive is worse than none.

The archive itself is never committed. See trudi/THIRD_PARTY.md for the publication
gate this exists to respect.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUBDIR = Path(__file__).resolve().parents[1]

ARCHIVE = REPO / "artifacts" / "trudi" / "trudi.zip"
EXPECTED_SHA256 = "b148b2c6a9ce368e3a31c1cf7168a3935f1173f4e725677125bf2482b46f0246"
EXPECTED_COMMIT = "b564c531575be7149a88a31f520f798bd32b3118"
VENDOR = SUBDIR / "vendor"
TARGET = VENDOR / f"trudi-{EXPECTED_COMMIT[:8]}"
PATCHES = SUBDIR / "patches"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_commit(path: Path) -> str | None:
    """Read the archive's own git HEAD, so provenance comes from the file, not a constant."""
    with zipfile.ZipFile(path) as zf:
        try:
            head = zf.read("trudi/.git/HEAD").decode().strip()
        except KeyError:
            return None
        if head.startswith("ref: "):
            try:
                return zf.read(f"trudi/.git/{head[5:]}").decode().strip()
            except KeyError:
                return None
        return head


def extract(path: Path, target: Path) -> int:
    """Extract everything except the embedded .git tree, which we never need."""
    count = 0
    with zipfile.ZipFile(path) as zf:
        for member in zf.infolist():
            name = member.filename
            if not name.startswith("trudi/") or "/.git/" in name:
                continue
            relative = name[len("trudi/") :]
            if not relative:
                continue
            destination = target / relative
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def apply_patches(target: Path) -> list[str]:
    applied = []
    for patch in sorted(PATCHES.glob("*.patch")):
        # -p1 strips the a/ and b/ prefixes; cwd is the vendor root, so paths land
        # correctly. --directory= must NOT be combined with cwd, or git prepends the
        # target twice and silently applies nothing while still exiting 0.
        result = subprocess.run(
            ["git", "apply", "-p1", "--verbose", str(patch)],
            cwd=target,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SystemExit(f"FAIL  patch {patch.name} did not apply:\n{result.stderr}")
        applied.append(patch.name)
    return applied


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-extract over an existing vendor tree")
    args = parser.parse_args()

    if not ARCHIVE.exists():
        print(f"FAIL  archive not found: {ARCHIVE}", file=sys.stderr)
        return 2

    digest = sha256(ARCHIVE)
    if digest != EXPECTED_SHA256:
        print(f"FAIL  sha256 mismatch\n  expected {EXPECTED_SHA256}\n  actual   {digest}", file=sys.stderr)
        return 2
    print(f"ok    sha256 {digest}")

    commit = archive_commit(ARCHIVE)
    if commit != EXPECTED_COMMIT:
        print(f"FAIL  embedded git HEAD is {commit}, expected {EXPECTED_COMMIT}", file=sys.stderr)
        return 2
    print(f"ok    upstream commit {commit}")

    if TARGET.exists():
        if not args.force:
            print(f"ok    already vendored at {TARGET.relative_to(SUBDIR)} (use --force to redo)")
            return 0
        shutil.rmtree(TARGET)

    count = extract(ARCHIVE, TARGET)
    print(f"ok    extracted {count} files to {TARGET.relative_to(SUBDIR)}")

    applied = apply_patches(TARGET)
    print(f"ok    patches applied: {', '.join(applied) if applied else 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
