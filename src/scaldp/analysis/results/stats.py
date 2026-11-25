"""Independent training-seed contrasts and exploratory permutation sensitivity.

Numerical reductions belong to seed_statistics and thesis_results. Labels and
family order come from contrasts.yaml; conditions and weights come from scope
and the admitted seed table. Refused seeds never become subset estimates.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Sequence

import pandas as pd

from ..analyses.thesis_results import bootstrap_difference
from ..seed_statistics import iqm
from .schema import ContrastFamily, Scope, comparison_label, read_contrasts
from .table import group_frame

# Structured sides and seed run ids (H-R13): the tiered page reads these
# instead of parsing `comparison` or re-joining seed-values.
SIDE_COLUMNS = (
    "a_student", "a_arm", "a_lambda", "b_student", "b_arm", "b_lambda",
    "a_run_ids", "b_run_ids",
)
INTERPRETATION = "exploratory fixed-weight comparison; not selected-lambda or final hypothesis verdict"
CONTRAST_COLUMNS = (
    "hypothesis",
    "condition",
    "comparison",
    "estimate",
    "ci95_low",
    "ci95_high",
    "direction",
    "bootstrap_interval",
    "exact_permutation_p",
    "interpretation",
    "a_seeds",
    "b_seeds",
    "comparability_note",
    *SIDE_COLUMNS,
)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Monotone step-down Holm correction, returned in the input order."""
    values = [float(p) for p in pvalues]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("Holm requires finite p-values in [0, 1]")
    result = [0.0] * len(values)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        result[index] = running
    return result


def _values(values):
    result = [float(v) for v in values]
    if not result or not all(math.isfinite(v) for v in result):
        raise ValueError("contrast requires non-empty finite seed values")
    return result


def exact_permutation_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided exact IQM label permutation under exchangeability.

    Enumerate assignments, including duplicates. Three seeds per arm give 20
    assignments and a minimum two-sided p of 0.1. This is a sensitivity check.
    """
    a, b = _values(a), _values(b)
    pool = a + b
    observed = abs(iqm(a) - iqm(b))
    extreme = total = 0
    for indices in itertools.combinations(range(len(pool)), len(a)):
        chosen = set(indices)
        x = [v for i, v in enumerate(pool) if i in chosen]
        y = [v for i, v in enumerate(pool) if i not in chosen]
        extreme += abs(iqm(x) - iqm(y)) >= observed - 1e-10
        total += 1
    return extreme / total


def contrast(a: Sequence[float], b: Sequence[float]) -> dict:
    """IQM(a) − IQM(b), independent-arm bootstrap CI and permutation p.

    Callers supply vectors ordered by training seed. Seed labels do not imply
    paired resampling. Preserve this order for the fixed bootstrap RNG stream.
    """
    a, b = _values(a), _values(b)
    estimate, ci = bootstrap_difference([(1, a), (-1, b)])
    low, high = ci if ci is not None else (None, None)
    return dict(
        estimate=estimate,
        ci95_low=low,
        ci95_high=high,
        direction="estimated higher"
        if estimate > 0
        else "estimated lower"
        if estimate < 0
        else "equal point estimate",
        bootstrap_interval="unavailable"
        if ci is None
        else "above zero"
        if low > 0
        else "below zero"
        if high < 0
        else "includes zero",
        exact_permutation_p=exact_permutation_p(a, b),
        a_seeds=json.dumps(a),
        b_seeds=json.dumps(b),
    )


def load_contrasts(path: Path) -> tuple[ContrastFamily, ...]:
    return read_contrasts(path).families


def _seed_lookup(seed_values, metric):
    frame = seed_values.loc[seed_values.metric == metric]
    # Legacy pair labels cannot distinguish cohorts, ablations or reset regimes.
    # Refuse ambiguous scope strata rather than pooling them as training seeds.
    for column in ("cohort", "inputs_ablation", "spawn_regime"):
        if column in frame and frame[column].nunique(dropna=False) > 1:
            raise ValueError(
                f"contrast scope has multiple {column} values; use a single stratum"
            )
    group_frame(frame)  # validate all GROUP_KEYS before projecting legacy labels
    lookup = {}
    for keys, items in group_frame(frame, ("student", "arm", "lambda", "condition")):
        items = items.sort_values("seed")
        if items.seed.duplicated().any():
            raise ValueError(f"duplicate contrast seed: {keys}")
        if "status" in items and not items.status.eq("available").all():
            raise ValueError(f"refused contrast seed: {keys}")
        _values(items.value.tolist())
        lookup[keys] = items
    return lookup


def side_columns(akey, bkey, a, b) -> dict:
    """Both sides' (student, arm, lambda) and their seed-ordered run ids."""
    return dict(
        a_student=akey[0], a_arm=akey[1], a_lambda=float(akey[2]),
        b_student=bkey[0], b_arm=bkey[1], b_lambda=float(bkey[2]),
        a_run_ids=";".join(a.sort_values("seed").run_id),
        b_run_ids=";".join(b.sort_values("seed").run_id),
    )


def _family_pairs(lookup, family, scope):
    students = (
        [(s, s) for s in family.students if s in scope.students]
        if family.pairing == "within_student"
        else [(family.a.student, family.b.student)]
    )
    for sa, sb in students:
        if sa not in scope.students or sb not in scope.students:
            continue
        akeys = sorted(
            {
                k[:3]
                for k in lookup
                if k[0] == sa
                and k[1] == family.a.arm
                and (family.a.lambdas is None or k[2] in family.a.lambdas)
            }
        )
        bkeys = sorted(
            {
                k[:3]
                for k in lookup
                if k[0] == sb
                and k[1] == family.b.arm
                and (family.b.lambdas is None or k[2] in family.b.lambdas)
            }
        )
        yield from itertools.product(akeys, bkeys)


def _comparability_note(a, b, condition, scope):
    if (
        a.iloc[0].student == b.iloc[0].student
        or condition not in scope.required_corrections
    ):
        return ""
    identities = []
    for side in (a, b):
        paths = json.loads(side.iloc[0].summary_paths)
        if not paths:
            raise ValueError(f"no evaluator identity for {condition}")
        identity = json.loads(Path(paths[0]).with_name("identity.json").read_text())
        identities.append(identity)
    builds = [identity["runtime"]["parent_commit"] for identity in identities]
    if builds[0] == builds[1]:
        return ""
    for key in ("env_commit", "image_digest"):
        if identities[0]["runtime"][key] != identities[1]["runtime"][key]:
            raise ValueError(f"cross-family {condition}: evaluator {key} differs")
    if identities[0]["world"] != identities[1]["world"]:
        raise ValueError(
            f"cross-family {condition}: non-runtime world identity differs"
        )
    return (
        f"cross-family corrected {condition}: evaluator builds differ "
        f"({builds[0][:7]} vs {builds[1][:7]}); same MJLab env "
        "commit and image digest; same non-runtime world identity"
    )


def contrast_table(
    seed_values: pd.DataFrame,
    family: ContrastFamily,
    scope: Scope,
    metric: str = "task_return_v1",
) -> pd.DataFrame:
    """One row per declared pair and condition, without the table-wide Holm."""
    lookup = _seed_lookup(seed_values, metric)
    records = []
    for akey, bkey in _family_pairs(lookup, family, scope):
        for condition in scope.conditions:
            try:
                a, b = lookup[(*akey, condition)], lookup[(*bkey, condition)]
            except KeyError as exc:
                raise ValueError(f"missing contrast cell: {exc.args[0]}") from exc
            values = contrast(a.value.tolist(), b.value.tolist())
            records.append(
                dict(
                    hypothesis=family.family_id,
                    condition=condition,
                    comparison=comparison_label(*akey, *bkey),
                    **values,
                    interpretation=INTERPRETATION,
                    comparability_note=_comparability_note(a, b, condition, scope),
                    **side_columns(akey, bkey, a, b),
                    scope_id=scope.scope_id,
                )
            )
    return pd.DataFrame(records, columns=[*CONTRAST_COLUMNS, "scope_id"])
