"""Seed-level IQM and its seed-bootstrap CI (reducer `seed-iqm/v1`).

The accepted H-E88 plan (`planning/analysis/implementation-plan.md`, hub) fixes
the method: sort the n finite seed values, give each mass 1/n, integrate the
quantile step function from 0.25 to 0.75 with fractional boundary masses, and
divide by 0.5. For n = 3 the weights are 1/6, 2/3, 1/6, so no observation is
rounded away; for n = 4 it is the mean of the middle two. The CI resamples the
n training-seed values with replacement, recomputes the IQM per replicate and
takes the 2.5/97.5 percentiles with linear interpolation. Episodes are never
pooled or resampled here; the evaluator's trial CI keeps its own meaning.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

REDUCER_VERSION = "seed-iqm/v1"
BOOTSTRAP_REPLICATES = 4000
ANALYSIS_SEED = 0
PERCENTILE_METHOD = "linear"
INSUFFICIENT_SEEDS = "insufficient_training_seeds"


def iqm_weights(count: int) -> np.ndarray:
    """Weight of each sorted seed value in the IQM of `count` values."""
    if count < 1:
        raise ValueError("the IQM needs at least one seed value")
    edges = np.arange(count + 1) / count
    clipped = np.clip(edges, 0.25, 0.75)
    return np.diff(clipped) / 0.5


def _finite(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("seed values must be a non-empty flat sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"seed values must be finite, got {array.tolist()}")
    return array


def iqm(values: Sequence[float]) -> float:
    """`seed-iqm/v1` of finite per-seed values."""
    array = np.sort(_finite(values))
    return float(array @ iqm_weights(array.size))


def bootstrap_iqm_ci(
    values: Sequence[float],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = ANALYSIS_SEED,
) -> tuple[float, float] | None:
    """95% seed-bootstrap CI of the IQM; None for fewer than two seeds."""
    array = _finite(values)
    if array.size < 2:
        return None
    estimates = _bootstrap_iqms(array, replicates, seed)
    low, high = np.percentile(estimates, [2.5, 97.5], method=PERCENTILE_METHOD)
    return float(low), float(high)


def _bootstrap_iqms(array: np.ndarray, replicates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = np.sort(array[rng.integers(0, array.size, size=(replicates, array.size))], axis=1)
    return draws @ iqm_weights(array.size)


def bootstrap_iqm_minus_reference_ci(
    values: Sequence[float],
    reference: float,
    reference_se: float,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = ANALYSIS_SEED,
) -> tuple[float, float] | None:
    """95% interval of IQM(values) − reference, with the reference's trial noise.

    The seed resampling reuses `bootstrap_iqm_ci`'s generator and draws. Each
    replicate subtracts an independent normal draw N(reference, reference_se²)
    from a second generator seeded `seed + 1` (a parametric resample of the
    reference mean). A zero standard error gives the fixed-reference interval.
    """
    array = _finite(values)
    if array.size < 2:
        return None
    reference, reference_se = float(reference), float(reference_se)
    if not np.isfinite(reference) or not np.isfinite(reference_se) or reference_se < 0:
        raise ValueError("reference and its standard error must be finite, SE >= 0")
    estimates = _bootstrap_iqms(array, replicates, seed)
    noise = np.random.default_rng(seed + 1).normal(0.0, 1.0, size=replicates)
    differences = estimates - (reference + reference_se * noise)
    low, high = np.percentile(differences, [2.5, 97.5], method=PERCENTILE_METHOD)
    return float(low), float(high)


def intervals_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Closed-interval overlap; touching endpoints count as overlapping."""
    return a[0] <= b[1] and b[0] <= a[1]


def settings() -> dict[str, object]:
    """The reducer settings every consumer records next to its estimates."""
    return {
        "reducer_version": REDUCER_VERSION,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "analysis_seed": ANALYSIS_SEED,
        "percentile_method": PERCENTILE_METHOD,
        "interval": [2.5, 97.5],
        "resampling_unit": "training seed",
    }


__all__ = [
    "ANALYSIS_SEED",
    "BOOTSTRAP_REPLICATES",
    "INSUFFICIENT_SEEDS",
    "REDUCER_VERSION",
    "bootstrap_iqm_ci",
    "intervals_overlap",
    "iqm",
    "iqm_weights",
    "settings",
]
