from pathlib import Path

# Discovery imports this directory as a package whose name matches the source
# scripts/ tree (a namespace package without an __init__ of its own). Extending
# __path__ keeps the moved test modules and the real scripts/ modules importable
# under one name. Importing trudi first binds the mirrored package before any
# imported source module rewrites sys.path and steals the name.
__path__.append(str(Path(__file__).resolve().parents[2] / "scripts"))

import trudi  # noqa: E402,F401
