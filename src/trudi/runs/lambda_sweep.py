"""Compatibility forwarder. Logic lives in scaldp.runs.lambda_sweep.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.lambda_sweep import (
    ManifestError,
    REPO_ROOT,
    ResolvedPoint,
    _UniqueKeyLoader,
    _main,
    build_package,
    equivalence_signature,
    load_manifest,
    resolve_points,
    validate_manifest,
)

__all__ = [
    "ManifestError",
    "REPO_ROOT",
    "ResolvedPoint",
    "_UniqueKeyLoader",
    "_main",
    "build_package",
    "equivalence_signature",
    "load_manifest",
    "resolve_points",
    "validate_manifest",
]

if __name__ == "__main__":
    raise SystemExit(_main())
