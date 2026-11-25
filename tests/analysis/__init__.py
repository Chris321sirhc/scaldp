from pathlib import Path

# Discovery imports this directory as a package whose name matches the source
# tree. Extending __path__ keeps the moved test modules and the real package
# modules importable under one name, and executing the source package's own
# __init__ adopts its public names (schemas, __version__, lazy exports).
# Pre-binding trudi below keeps a source module's sys.path munging from
# stealing the name for the source tree alone.
_source = Path(__file__).resolve().parents[2] / "src" / "scaldp" / "analysis"
__path__.append(str(_source))
exec(
    compile(
        (_source / "__init__.py").read_text(encoding="utf-8"),
        str(_source / "__init__.py"),
        "exec",
    ),
    globals(),
)
