"""Ordered results sections.

RN2–RN5 add one module per name and expose an instantiated ``SECTION``. The
renderer skips a module that has not landed yet, while preserving this order.
"""

from __future__ import annotations

from importlib import import_module
from typing import Iterator

SECTIONS = ("hypotheses", "kd_vs_base", "lambda_table", "matrix", "clips", "detail", "appendix")


def load_sections() -> Iterator[object]:
    # Literal module targets let the concern-boundary checker audit every section.
    # Keep imports lazy: RN2–RN5 land independently after this skeleton.
    loaders = {
        "hypotheses": lambda: import_module("scaldp.reporting.results.sections.hypotheses"),
        "kd_vs_base": lambda: import_module("scaldp.reporting.results.sections.kd_vs_base"),
        "lambda_table": lambda: import_module("scaldp.reporting.results.sections.lambda_table"),
        "matrix": lambda: import_module("scaldp.reporting.results.sections.matrix"),
        "clips": lambda: import_module("scaldp.reporting.results.sections.clips"),
        "detail": lambda: import_module("scaldp.reporting.results.sections.detail"),
        "appendix": lambda: import_module("scaldp.reporting.results.sections.appendix"),
    }
    for name in SECTIONS:
        module_name = f"{__name__}.{name}"
        try:
            module = loaders[name]()
        except ModuleNotFoundError as error:
            if error.name == module_name:
                continue
            raise
        section = getattr(module, "SECTION", None)
        if section is None:
            raise ValueError(f"{module_name} must expose SECTION")
        yield section
