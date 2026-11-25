"""H1a.2: expert disagreement against the teacher-loss gain per family (H-R12).

Each student gets one point per family: x is the headline panel's mean pairwise
expert distance on that family, y is teacher loss − Base (λ = 0) at the declared
weight, with its seed-bootstrap interval from `headline-contrasts`. Spearman rho
over the points gives a retained descriptive rank verdict against the declared threshold.
The strict all-pairs ordering is the headline verdict (Chris G2, 2026-11-05).
Two variants share the rule: four-terrain training scored per family, and
single-terrain (H1a) training scored on its own family.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import pandas as pd

from .headlines import CLASS, H1A2_FOUR, H1A2_SINGLE
from .schema import ARTIFACT_COLUMNS, NATIVE_RETURN, DisagreementDeclaration

VARIANTS = (
    (H1A2_FOUR, "four-terrain training"),
    (H1A2_SINGLE, "single-terrain training"),
)


def panel_values(declaration: DisagreementDeclaration, hub_root: str | Path) -> dict:
    """Family disagreement from the owner reader; refuses a fingerprint mismatch."""
    from ..adapters.disagreement import read_panel

    path = Path(declaration.panel_path)
    if not path.is_absolute():
        path = Path(hub_root) / path
    panel = read_panel(
        path,
        expected_panel_id=declaration.panel_id,
        expected_panel_fingerprint=declaration.panel_fingerprint,
    )
    return dict(
        path=str(path),
        panel_id=panel["panel_id"],
        panel_fingerprint=panel["panel_fingerprint"],
        values={row["family"]: float(row["mean_pairwise_box_rms"]) for row in panel["table"]},
    )


def _ranks(values):
    """Average ranks, so tied values share their mean rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for index in order[start : end + 1]:
            ranks[index] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman(x, y) -> float:
    """Pearson correlation of average ranks; refuses a constant side."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("spearman needs two equal-length sequences of at least two values")
    rx, ry = _ranks(list(x)), _ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        raise ValueError("spearman is undefined when one side is constant")
    return sxy / math.sqrt(sxx * syy)


def attainable_rho(n: int) -> list[float]:
    """Every value rho can take for n untied points."""
    base = list(range(n))
    return sorted({round(spearman(base, list(p)), 10) for p in itertools.permutations(base)})


def chance_line(n: int, declaration: DisagreementDeclaration) -> str:
    """How often a random ordering of n families reaches each verdict threshold."""
    base = list(range(n))
    rhos = [spearman(base, list(p)) for p in itertools.permutations(base)]
    hits = sum(r >= declaration.supported_at - 1e-12 for r in rhos)
    return (
        f"With {n} families, a random ordering reaches rho >= {declaration.supported_at:g} "
        f"in {hits} of {len(rhos)} orderings (and rho <= {declaration.against_at:g} equally often), "
        "so the rank verdict is weak evidence."
    )


def rank_verdict(rho: float, declaration: DisagreementDeclaration) -> str:
    if rho >= declaration.supported_at - 1e-12:
        return "supported"
    if rho <= declaration.against_at + 1e-12:
        return "against"
    return "inconclusive"


def strict_verdict(x, y) -> str:
    """Every distinct-disagreement pair must order gains strictly (Chris G2)."""
    differences = [(b - a, v - u) for (a, u), (b, v) in
                   itertools.combinations(zip(x, y), 2) if b != a]
    if differences and all(dx * dy > 0 for dx, dy in differences):
        return "supported"
    if differences and all(dx * dy < 0 for dx, dy in differences):
        return "against"
    return "inconclusive"


def points(evidence: pd.DataFrame, panel: dict, scope) -> pd.DataFrame:
    """Join each available H1a.2 contrast to its family's disagreement value."""
    rows = []
    for question, _ in VARIANTS:
        for _, r in evidence.loc[evidence.question == question].iterrows():
            if r.condition not in panel["values"]:
                raise ValueError(f"disagreement panel has no family {r.condition!r}")
            student = next(
                s for s in scope.students if r.comparison.startswith(CLASS.get(s, s) + ":")
            )
            rows.append(
                dict(
                    scope_id=scope.scope_id,
                    question=question,
                    student=student,
                    family=r.condition,
                    disagreement=panel["values"][r.condition],
                    estimate=r.estimate,
                    ci95_low=r.ci95_low,
                    ci95_high=r.ci95_high,
                    a_run_ids=r.a_run_ids,
                    b_run_ids=r.b_run_ids,
                    panel_id=panel["panel_id"],
                    panel_fingerprint=panel["panel_fingerprint"],
                )
            )
    return pd.DataFrame(rows, columns=ARTIFACT_COLUMNS["h1a2-points"])


def answers(frame: pd.DataFrame, declaration: DisagreementDeclaration, panel: dict, scope):
    """One rank-rule answer per variant and student, caveat beside the verdict."""
    records = []
    for question, training in VARIANTS:
        for student in scope.students:
            own = frame.loc[(frame.question == question) & (frame.student == student)]
            name = CLASS.get(student, student)
            base = dict(
                question=question,
                contrast=f"{name}: expert disagreement vs teacher loss − Base (λ = 0), {training}",
                metric=NATIVE_RETURN,
                declared=False,
                scope_id=scope.scope_id,
                weight_sensitive=False,
                weight_sensitive_reason="",
                sweep_href="",
                evidence=(
                    f"headline-contrasts.csv:question={question}; h1a2-points.csv:student={student}; "
                    f"panel {panel['panel_id']} fingerprint {panel['panel_fingerprint'][:12]}…; "
                    f"rank rule {declaration.as_of}, {declaration.attributed_to}"
                ),
            )
            available = own.dropna(subset=["estimate"])
            if len(available) < declaration.min_families or len(available) < len(own):
                missing = sorted(set(own.family) - set(available.family))
                records.append(
                    dict(
                        base,
                        conditions="/".join(own.family) or "not available",
                        direction="unavailable; no subset rank",
                        effect_range="",
                        interval_summary="",
                        rho=None, strict_verdict="not answerable", spearman_verdict="not answerable",
                        verdict="not answerable: H1a.2 needs every in-scope family "
                        f"(at least {declaration.min_families}); missing {missing or 'families'}",
                        caveat="",
                    )
                )
                continue
            ordered = available.sort_values("disagreement")
            rho = spearman(ordered.disagreement.tolist(), ordered.estimate.tolist())
            n = len(ordered)
            values = ", ".join(f"{v:+.1f}" for v in attainable_rho(n))
            caveat = " ".join(
                [f"Caveat: n = {n} families; rho can only take {values}.", chance_line(n, declaration)]
                + [text for family, text in declaration.caveats
                   if family is None or family in set(ordered.family)]
            )
            records.append(
                dict(
                    base,
                    conditions="/".join(ordered.family),
                    direction="Strict ordering: every distinct-disagreement pair; "
                    f"Spearman rho = {rho:+.2f} over {n} families "
                    f"(supported at ≥ {declaration.supported_at:g}, against at ≤ {declaration.against_at:g})",
                    effect_range="; ".join(
                        f"{r.family} {r.disagreement:.3f} → {r.estimate:+.2f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}]"
                        for r in ordered.itertuples()
                    ),
                    interval_summary="disagreement → gain [95% seed-bootstrap interval], ordered by disagreement",
                    rho=rho,
                    strict_verdict=strict_verdict(ordered.disagreement, ordered.estimate),
                    spearman_verdict=rank_verdict(rho, declaration),
                    verdict=strict_verdict(ordered.disagreement, ordered.estimate),
                    caveat=caveat,
                )
            )
    return records
