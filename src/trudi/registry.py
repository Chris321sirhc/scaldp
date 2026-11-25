"""Compatibility forwarder. Logic lives in scaldp.registry.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.registry import (
    FAMILIES,
    FamilyDescriptor,
    FamilySpec,
    ObservationSpec,
    SymbolRef,
    list_families,
    main,
    resolve_family,
)

__all__ = [
    "FAMILIES",
    "FamilyDescriptor",
    "FamilySpec",
    "ObservationSpec",
    "SymbolRef",
    "list_families",
    "main",
    "resolve_family",
]

if __name__ == "__main__":
    raise SystemExit(main())
