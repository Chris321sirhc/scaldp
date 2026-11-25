"""Thesis figure pipeline (H-E148): one command from a campaign run set to every
thesis figure, through the shipped analysis registry and runner.

The register in the hub catalogue (`planning/analysis/2026-10-21-thesis-figure-catalogue.md`)
stays the human authority; `figures_plan.py` is its executable form. Nothing here
writes experiment numbers into LaTeX; the port step references artifacts by name.
"""

KEY_INVENTORY_SCHEMA = "thesis-key-inventory/v1"
FIGURE_INDEX_SCHEMA = "thesis-figure-index/v1"
