from pathlib import Path

# Discovery imports this directory as a package under the source containers/
# tree's name; nothing imports the source tree as a package, but the path is
# merged for symmetry with tests/scripts/. Importing trudi first binds the
# mirrored package before any imported source module can steal the name.
__path__.append(str(Path(__file__).resolve().parents[2] / "containers"))

import trudi  # noqa: E402,F401
