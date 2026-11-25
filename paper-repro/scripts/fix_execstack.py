#!/usr/bin/env python3
"""Clear spurious executable-stack markers on wheels in the environment.

jaxlib 0.5.1 ships `xla_extension.so` with GNU_STACK marked RWE. Kernels from
roughly 6.x on refuse to honour that and the import dies with

    cannot enable executable stack as shared object requires: Invalid argument

The marker is a build artifact -- an assembly object without a `.note.GNU-stack`
section makes the linker mark the whole library conservatively -- not a real
requirement. Clearing it is the upstream-recommended fix and does not touch code.

Idempotent, so it is safe to run after every `uv sync`. Run it as part of setup;
the environment is unusable without it on a modern kernel.
"""

from __future__ import annotations

import subprocess
import sys
import sysconfig
from pathlib import Path


def has_exec_stack(path: Path) -> bool:
    try:
        out = subprocess.run(
            ["readelf", "-lW", str(path)], capture_output=True, text=True, check=False
        ).stdout
    except FileNotFoundError:
        print("FAIL  readelf not found; install binutils", file=sys.stderr)
        raise SystemExit(2)
    return any("GNU_STACK" in line and "RWE" in line for line in out.splitlines())


def main() -> int:
    site = Path(sysconfig.get_paths()["purelib"])
    if not site.exists():
        print(f"FAIL  site-packages not found: {site}", file=sys.stderr)
        return 2

    patchelf = Path(sys.executable).parent / "patchelf"
    if not patchelf.exists():
        print("FAIL  patchelf not in the environment (uv pip install patchelf)", file=sys.stderr)
        return 2

    fixed = 0
    for so in site.rglob("*.so"):
        if not has_exec_stack(so):
            continue
        subprocess.run([str(patchelf), "--clear-execstack", str(so)], check=True)
        if has_exec_stack(so):
            print(f"FAIL  still marked RWE after patchelf: {so}", file=sys.stderr)
            return 1
        print(f"ok    cleared execstack  {so.relative_to(site)}")
        fixed += 1

    print(f"ok    {fixed} librar{'y' if fixed == 1 else 'ies'} cleared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
