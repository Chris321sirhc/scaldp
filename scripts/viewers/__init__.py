"""Viewer package: one velocity-GUI patch, one entry point per checkpoint family.

`scripts/view.py` dispatches on `--family`: `trudi.py`, `ppo.py` (Batch F1) and
`moe.py`, `dp.py`, `nav.py`, `rsl.py` plus `two_container.py`, the DP
two-container bridge they share (Batch F2). The frozen copy in
`scripts/view_ppo_oracle_router.py` stays its own entry point untouched
(ledger decision, 2026-09-20).
"""
