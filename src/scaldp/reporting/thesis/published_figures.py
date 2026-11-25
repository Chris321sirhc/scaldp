"""Thesis results figures drawn from manifest-verified published results scopes.

The results pipeline (`scaldp.reporting.results.publish`) writes one folder per scope
(`full`, `no-slopes`) with a `manifest.json` (`results-manifest/v1`) that records the
sha256 of every output. These figures read those CSVs and nothing else: no run
table, no evaluator directories. Each file is hash-checked against the manifest
before it is read, so a figure names the exact bytes it shows, and it matches the
results pages by construction.

Each figure runs its plan check before it draws and refuses to draw on a failure.
It writes `<ID>.png`, `<ID>.pdf`, `<ID>-data.csv` (the plotted numbers) and
`<ID>-checks.json` (the check, its tolerance and the observed worst case).

Seed statistics use `scaldp.analysis.seed_statistics` (`seed-iqm/v1`), the reducer
the pages use. "Headline weight" means the declared `headline_lambda` of
`lambda-selection.csv` (Chris, 2026-11-02), not the automatic tie-break.
"""

from __future__ import annotations

import csv
import gzip
import hashlib

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import style as figures
from . import core_figures
from .core_figures import (contrast_figure, crossing_figure, interval_points_figure,
                           seed_group_curves_figure)
from scaldp.analysis.seed_statistics import iqm

from .method_figures import TEXT_WIDTH_IN, _save, _write_csv
from .style import mpl

MANIFEST_SCHEMA = "results-manifest/v1"
FAMILIES = ("stairs", "slopes", "rough", "waves")
CONDITIONS = FAMILIES + ("mixed",)
STUDENTS = ("gaussian", "trudi")
STUDENT_LABEL = {"gaussian": "Gaussian", "trudi": "TruDi"}
ARMS = ("zero", "kd", "am")
ARM_LABEL = {"zero": "0", "kd": "KD", "am": "AM"}
RETURN = "task_return_v1"
CPE = "travel_v1/command_progress_efficiency"


class PublishedInputError(ValueError):
    """A published file is missing, unlisted or differs from its manifest hash."""


class CheckFailed(ValueError):
    """A plan check failed; the figure is not drawn."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_listed(
    root: Path, name: str, hashes: dict[str, str], read: dict[str, str]
) -> Path:
    """`root/name` once its sha256 matches `hashes[name]`; records it in `read`.

    The one manifest check every pinned figure input goes through: an unlisted name,
    a listed file that is missing, or a byte difference raises PublishedInputError.
    """
    if name not in read:
        expected = hashes.get(name)
        if expected is None:
            raise PublishedInputError(f"{name} is not listed in the manifest")
        path = root / name
        if not path.is_file():
            raise PublishedInputError(f"{name} is listed but missing")
        actual = _sha256(path)
        if actual != expected:
            raise PublishedInputError(
                f"{name}: sha256 {actual} differs from the manifest's {expected}"
            )
        read[name] = actual
    return root / name



@dataclass
class PublishedResults:
    """One published scope folder, read only through manifest-verified files."""

    root: Path
    manifest: dict[str, Any] = field(init=False)
    _hashes: dict[str, str] = field(init=False)
    _read: dict[str, str] = field(init=False, default_factory=dict)
    _cache: dict[str, list[dict[str, str]]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise PublishedInputError(f"no manifest.json in {self.root}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != MANIFEST_SCHEMA:
            raise PublishedInputError(f"{manifest_path} is not {MANIFEST_SCHEMA}")
        self._hashes = {
            item["path"]: item["sha256"] for item in self.manifest["outputs"]
        }
        self._read["manifest.json"] = _sha256(manifest_path)
        # The publisher's own gates: a scope with any check not true is not evidence
        # (reporting/results/combined.py refuses it the same way).
        failing = sorted(
            k for k, v in (self.manifest.get("checks") or {}).items() if v is not True
        )
        if failing:
            raise PublishedInputError(
                f"{manifest_path}: manifest checks not true: {failing}"
            )

    @property
    def scope_id(self) -> str:
        return str(self.manifest["scope_id"])

    def verified(self, name: str) -> Path:
        return verify_listed(self.root, name, self._hashes, self._read)

    def rows(self, name: str) -> list[dict[str, str]]:
        if name not in self._cache:
            path = self.verified(name)
            opener = gzip.open if name.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8", newline="") as stream:
                self._cache[name] = list(csv.DictReader(stream))
        return self._cache[name]

    def stream(self, name: str, keep: Callable[[dict[str, str]], bool]):
        """Yield the rows of a large file that pass `keep`, without caching it."""
        path = self.verified(name)
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if keep(row):
                    yield row

    def provenance(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "scope_id": self.scope_id,
            "run_table_sha256": self.manifest.get("run_table_sha256"),
            "scaldp_commit": self.manifest.get("scaldp_commit"),
            "generated_at": self.manifest.get("generated_at"),
            "files": [{"path": p, "sha256": h} for p, h in sorted(self._read.items())],
        }


# ---------------------------------------------------------------- shared helpers


def _float(value: str) -> float | None:
    if value in ("", None):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _lambda_key(value: str) -> str:
    """'1.0' and '1' name the same weight; '0.0' is the zero arm."""
    return repr(float(value))


def group_labels(results: PublishedResults) -> dict[tuple[str, str, str], str]:
    """(student, arm, lambda) -> the pages' group label, e.g. 'T-KD 0.005'."""
    labels = {}
    for row in results.rows("summaries.csv"):
        labels[(row["student"], row["arm"], _lambda_key(row["lambda"]))] = row["group"]
    return labels


def ordered_groups(results: PublishedResults) -> list[tuple[str, str, str]]:
    keys = list(group_labels(results))
    return sorted(
        keys,
        key=lambda k: (STUDENTS.index(k[0]), ARMS.index(k[1]), float(k[2])),
    )


def headline_lambdas(results: PublishedResults, metric: str = RETURN) -> dict[tuple[str, str], str]:
    """(student, arm) -> declared headline weight; zero arm -> 0.0."""
    chosen: dict[tuple[str, str], str] = {}
    for row in results.rows("lambda-selection.csv"):
        if row["condition"] != _mixed_condition(results) or row["metric"] != metric:
            continue
        key = row["student"], row["arm"]
        if _float(row.get("headline_lambda")) is None:
            raise CheckFailed(f"headline weight unavailable for {key}")
        weight = _lambda_key(row["headline_lambda"])
        if key in chosen and chosen[key] != weight:
            raise CheckFailed(f"conflicting headline weights for {key}")
        chosen[key] = weight
    for student in STUDENTS:
        chosen[(student, "zero")] = _lambda_key("0.0")
    if set(chosen) != {(s, a) for s in STUDENTS for a in ARMS}:
        raise CheckFailed("incomplete declared headline weights")
    return chosen


def summaries(results: PublishedResults) -> dict[tuple, dict[str, str]]:
    """(student, arm, lambda, condition, metric) -> the results_final_rows summary."""
    return {
        (
            r["student"],
            r["arm"],
            _lambda_key(r["lambda"]),
            r["condition"],
            r["metric"],
        ): r
        for r in results.rows("summaries.csv")
    }


def teacher_values(
    results: PublishedResults, metric: str = RETURN
) -> dict[tuple, float]:
    """(condition, terrain_row) -> routed-teacher value; row 'equal-row mean' too."""
    return {
        (r["condition"], r["terrain_row"]): float(r["value"])
        for r in results.rows("teacher-reference.csv")
        if r["metric"] == metric and r["role"] == "routed_teacher_reference"
    }


def _write_checks(path: Path, checks: dict[str, Any]) -> Path:
    path.write_text(
        json.dumps(checks, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def _require(checks: dict[str, Any]) -> None:
    if not checks["passed"]:
        raise CheckFailed(f"{checks['check']}: {checks['failures'][:5]}")


def _close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------- F19 family matrix


def family_matrix(results: PublishedResults) -> dict[str, Any]:
    """Seed-IQM final return per group x condition from matrix-cells.csv."""
    cells = {}
    for row in results.rows("matrix-cells.csv"):
        if row["metric"] != RETURN:
            continue
        key = (row["student"], row["arm"], _lambda_key(row["lambda"]), row["condition"])
        cells[key] = row
    return cells


CORRECTED_CONDITIONS = {
    "mixed": "rescore-waves_surface_lift_v1",
    "waves": "rescore-waves_surface_lift_v1",
}


def check_corrections(results: PublishedResults) -> dict[str, Any]:
    """Every mixed/waves row the figures read was scored under the
    waves_surface_lift_v1 correction (row-metrics.csv spawn_regime)."""
    failures, counted = [], 0
    for row in results.rows("row-metrics.csv"):
        wanted = CORRECTED_CONDITIONS.get(row["condition"])
        if wanted is None:
            continue
        counted += 1
        if row["spawn_regime"] != wanted:
            failures.append(
                f"{row['run_id']}/{row['condition']}/r{row['terrain_row']}: "
                f"spawn_regime {row['spawn_regime']!r}"
            )
    return {
        "corrected_rows": counted,
        "failures": failures[:20],
        "passed": not failures and counted > 0,
    }


def check_family_matrix(
    results: PublishedResults, tolerance: float = 1e-12
) -> dict[str, Any]:
    """P5 check: every F19 cell equals results_final_rows (summaries.csv), the
    mixed column included, and the teacher row equals the teacher reference."""
    cells = family_matrix(results)
    final = summaries(results)
    teacher = teacher_values(results)
    failures, worst, compared = [], 0.0, 0
    for (student, arm, lam, condition), row in cells.items():
        reference = final.get((student, arm, lam, condition, RETURN))
        if reference is None:
            failures.append(f"{student}/{arm}/{lam}/{condition}: no summary row")
            continue
        a, b = _float(row["iqm"]), _float(reference["iqm"])
        if a is None or b is None:
            if (a is None) != (b is None):
                failures.append(f"{student}/{arm}/{lam}/{condition}: one side missing")
            continue
        compared += 1
        worst = max(worst, abs(a - b))
        if not _close(a, b, tolerance):
            failures.append(f"{student}/{arm}/{lam}/{condition}: {a} != {b}")
        tv = _float(row["teacher_value"])
        if tv is not None and not _close(
            tv, teacher[(condition, "equal-row mean")], tolerance
        ):
            failures.append(f"{condition}: teacher {tv} != reference")
    expected = len(group_labels(results)) * len(CONDITIONS)
    if compared != expected:
        failures.append(f"compared {compared} cells, expected {expected}")
    corrections = check_corrections(results)
    failures += [f"correction: {item}" for item in corrections["failures"]]
    if not corrections["passed"] and not corrections["failures"]:
        failures.append("correction: no mixed/waves rows found")
    return {
        "check": "F19 cells equal results_final_rows (summaries.csv) seed-IQM, mixed column included",
        "corrected_rows": corrections["corrected_rows"],
        "tolerance": tolerance,
        "compared": compared,
        "worst_abs_diff": worst,
        "failures": failures,
        "passed": not failures,
    }


def family_matrix_figure(results: PublishedResults, out_dir: Path) -> list[Path]:
    """F19: teacher row, then every student x arm x weight, against the five conditions."""
    import numpy as np

    checks = check_family_matrix(results)
    _require(checks)
    cells = family_matrix(results)
    labels = group_labels(results)
    groups = ordered_groups(results)
    headline = headline_lambdas(results)
    teacher = teacher_values(results)

    names = ["Routed teachers"] + [
        labels[g] + (" *" if headline.get(g[:2]) == g[2] and g[1] != "zero" else "")
        for g in groups
    ]
    grid = np.full((len(names), len(CONDITIONS)), np.nan)
    for j, condition in enumerate(CONDITIONS):
        grid[0, j] = teacher[(condition, "equal-row mean")]
        for i, g in enumerate(groups, start=1):
            value = _float(cells[g + (condition,)]["iqm"])
            grid[i, j] = np.nan if value is None else value

    plt = mpl()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = figures.sequential_map()
    vmax = float(np.nanmax(grid))
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.78, 5.2))
    image = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid[i, j]
            if np.isnan(value):
                ax.text(
                    j,
                    i,
                    "n/a",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=figures.INK_2,
                )
                continue
            dark = value > 0.55 * vmax
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=figures.SURFACE if dark else figures.INK,
            )
    ax.axhline(0.5, color=figures.SURFACE, linewidth=3.0)
    boundary = sum(1 for g in groups if g[0] == "gaussian") + 0.5
    ax.axhline(boundary, color=figures.SURFACE, linewidth=3.0)
    ax.set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0, labelsize=8, colors=figures.INK_2)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label("final native return (seed IQM)", fontsize=8, color=figures.INK_2)
    bar.ax.tick_params(labelsize=7, colors=figures.INK_2)
    bar.outline.set_visible(False)

    written = _save(fig, out_dir, "F19")
    rows = []
    for j, condition in enumerate(CONDITIONS):
        rows.append(["teacher", "", "", condition, grid[0, j], "", "", "", "", ""])
        for g in groups:
            r = cells[g + (condition,)]
            rows.append(
                [
                    g[0],
                    g[1],
                    r["lambda"],
                    condition,
                    r["iqm"],
                    r["ci95_low"],
                    r["ci95_high"],
                    r["seed0"],
                    r["seed1"],
                    r["seed2"],
                ]
            )
    written.append(
        _write_csv(
            out_dir / "F19-data.csv",
            [
                "student",
                "arm",
                "lambda",
                "condition",
                "iqm",
                "ci95_low",
                "ci95_high",
                "seed0",
                "seed1",
                "seed2",
            ],
            rows,
        )
    )
    written.append(_write_checks(out_dir / "F19-checks.json", checks))
    return written


# ---------------------------------------------------------------- F20 failure modes


FAILURE_METRICS = (
    ("survived_to_horizon_v1", "survived to horizon"),
    ("fall_v1", "fall rate"),
    ("tracking_xy_v1", "planar tracking error"),
    ("tracking_yaw_v1", "yaw tracking error"),
)


def check_failure_modes(
    results: PublishedResults, tolerance: float = 1e-12
) -> dict[str, Any]:
    """Every F20 bar is the seed-IQM (seed-iqm/v1, recomputed here) of its three
    seed values, equal to the published summary, at the declared headline weight."""
    final = summaries(results)
    headline = headline_lambdas(results)
    failures, worst, compared = [], 0.0, 0
    for student in STUDENTS:
        for arm in ARMS:
            lam = headline[(student, arm)]
            for condition in CONDITIONS:
                for metric, _ in FAILURE_METRICS:
                    row = final.get((student, arm, lam, condition, metric))
                    if row is None:
                        failures.append(
                            f"{student}/{arm}/{lam}/{condition}/{metric}: missing"
                        )
                        continue
                    seeds = [
                        v
                        for v in (_float(row[f"seed{i}"]) for i in range(3))
                        if v is not None
                    ]
                    published = _float(row["iqm"])
                    if not seeds or published is None:
                        continue
                    ours = iqm(seeds)
                    compared += 1
                    worst = max(worst, abs(ours - published))
                    if not _close(ours, published, tolerance):
                        failures.append(
                            f"{student}/{arm}/{condition}/{metric}: {ours} != {published}"
                        )
    return {
        "check": "F20 bars: seed-iqm/v1 of the seed values equals the published summary",
        "tolerance": tolerance,
        "headline_lambdas": {
            f"{s}/{a}": lam for (s, a), lam in sorted(headline.items())
        },
        "compared": compared,
        "worst_abs_diff": worst,
        "failures": failures,
        "passed": not failures and compared > 0,
    }


ARM_COLOUR = figures.ARM_COLOUR


def failure_modes_figure(results: PublishedResults, out_dir: Path) -> list[Path]:
    """F20: four metrics x two students; per condition, three bars at headline weights."""
    import numpy as np
    from matplotlib.patches import Patch

    checks = check_failure_modes(results)
    _require(checks)
    final = summaries(results)
    headline = headline_lambdas(results)
    plt = mpl()
    fig, axes = plt.subplots(
        len(FAILURE_METRICS), 2, figsize=(TEXT_WIDTH_IN, 7.4), sharex=True, sharey="row"
    )
    x = np.arange(len(CONDITIONS))
    width = 0.26
    rows_out = []
    for r, (metric, title) in enumerate(FAILURE_METRICS):
        for c, student in enumerate(STUDENTS):
            ax = axes[r, c]
            for k, arm in enumerate(ARMS):
                lam = headline[(student, arm)]
                for j, condition in enumerate(CONDITIONS):
                    row = final[(student, arm, lam, condition, metric)]
                    value = _float(row["iqm"])
                    if value is None:
                        continue
                    pos = x[j] + (k - 1) * width
                    ax.bar(
                        pos,
                        value,
                        width * 0.9,
                        color=ARM_COLOUR[arm],
                        alpha=0.85,
                        linewidth=0,
                    )
                    low, high = _float(row["ci95_low"]), _float(row["ci95_high"])
                    if low is not None and high is not None:
                        ax.plot(
                            [pos, pos], [low, high], color=figures.INK, linewidth=0.8
                        )
                    seeds = [_float(row[f"seed{i}"]) for i in range(3)]
                    ax.scatter(
                        [pos] * sum(v is not None for v in seeds),
                        [v for v in seeds if v is not None],
                        s=5,
                        color=figures.INK,
                        zorder=3,
                        linewidths=0,
                    )
                    rows_out.append(
                        [
                            student,
                            arm,
                            row["lambda"],
                            condition,
                            metric,
                            row["iqm"],
                            row["ci95_low"],
                            row["ci95_high"],
                            row["seed0"],
                            row["seed1"],
                            row["seed2"],
                            row["unit"],
                        ]
                    )
            figures.style_axes_eval(ax, None, title if c == 0 else "")
            if r == 0:
                ax.set_title(STUDENT_LABEL[student], fontsize=9, color=figures.INK)
            ax.set_xticks(x, list(CONDITIONS))
            ax.tick_params(axis="x", labelsize=7.5)
    handles = [
        Patch(
            color=ARM_COLOUR[arm],
            label=f"{ARM_LABEL[arm]}"
            + (f" (λ = {float(headline[('trudi', arm)]):g})" if arm != "zero" else ""),
        )
        for arm in ARMS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    written = _save(fig, out_dir, "F20", rect=(0, 0, 1, 0.965))
    written.append(
        _write_csv(
            out_dir / "F20-data.csv",
            [
                "student",
                "arm",
                "lambda",
                "condition",
                "metric",
                "iqm",
                "ci95_low",
                "ci95_high",
                "seed0",
                "seed1",
                "seed2",
                "unit",
            ],
            rows_out,
        )
    )
    written.append(_write_checks(out_dir / "F20-checks.json", checks))
    return written


# ---------------------------------------------------------------- F21 difficulty rows


TERRAIN_ROWS = ("0", "3", "6", "9")
STUDENT_STYLE = {"trudi": "-", "gaussian": ":"}


def row_values(results: PublishedResults, metric: str = RETURN) -> dict[tuple, float]:
    """(run_id, condition, terrain_row) -> the row's trial mean, from row-metrics.csv."""
    return {
        (r["run_id"], r["condition"], r["terrain_row"]): float(r["mean"])
        for r in results.rows("row-metrics.csv")
        if r["metric"] == metric
    }


def run_index(results: PublishedResults, metric: str = RETURN) -> dict[tuple, dict]:
    """(student, arm, lambda, seed, condition) -> its seed-values row."""
    return {
        (r["student"], r["arm"], _lambda_key(r["lambda"]), r["seed"], r["condition"]): r
        for r in results.rows("seed-values.csv")
        if r["metric"] == metric
    }


def check_difficulty_rows(
    results: PublishedResults, tolerance: float = 1e-9
) -> dict[str, Any]:
    """P6 check: a run's equal-row-weight mean over rows 0/3/6/9 reproduces its
    published condition value, and the seed-IQM of those means reproduces the
    F19 cell (matrix-cells.csv), for every group and every condition."""
    rows = row_values(results)
    runs = run_index(results)
    cells = family_matrix(results)
    failures, worst_run, worst_cell, n_runs, n_cells = [], 0.0, 0.0, 0, 0
    for (student, arm, lam, condition), cell in cells.items():
        means = []
        for seed in ("0", "1", "2"):
            run = runs.get((student, arm, lam, seed, condition))
            if run is None or _float(run["value"]) is None:
                continue
            row_means = [rows.get((run["run_id"], condition, r)) for r in TERRAIN_ROWS]
            if any(v is None for v in row_means):
                failures.append(f"{run['run_id']}/{condition}: missing a terrain row")
                continue
            mean = sum(row_means) / len(row_means)
            published = float(run["value"])
            n_runs += 1
            worst_run = max(worst_run, abs(mean - published))
            if not _close(mean, published, tolerance):
                failures.append(
                    f"{run['run_id']}/{condition}: row mean {mean} != {published}"
                )
            means.append(mean)
        target = _float(cell["iqm"])
        if target is None or not means:
            continue
        n_cells += 1
        ours = iqm(means)
        worst_cell = max(worst_cell, abs(ours - target))
        if not _close(ours, target, tolerance):
            failures.append(
                f"{student}/{arm}/{lam}/{condition}: IQM {ours} != F19 {target}"
            )
    corrections = check_corrections(results)
    failures += [f"correction: {item}" for item in corrections["failures"]]
    return {
        "corrected_rows": corrections["corrected_rows"],
        "check": "equal-row-weight mean over rows 0/3/6/9 reproduces each run's condition "
        "value and, through seed-iqm/v1, the F19 cell",
        "tolerance": tolerance,
        "runs_compared": n_runs,
        "cells_compared": n_cells,
        "worst_abs_diff_run": worst_run,
        "worst_abs_diff_cell": worst_cell,
        "failures": failures,
        "passed": not failures and n_cells > 0,
    }


def difficulty_rows_figure(results: PublishedResults, out_dir: Path) -> list[Path]:
    """F21: per family, seed-IQM return against terrain row at the headline weights."""
    import numpy as np
    from matplotlib.lines import Line2D

    checks = check_difficulty_rows(results)
    _require(checks)
    rows = row_values(results)
    runs = run_index(results)
    headline = headline_lambdas(results)
    teacher = teacher_values(results)
    plt = mpl()
    fig, axes = plt.subplots(
        2, 2, figsize=(TEXT_WIDTH_IN, 5.0), sharex=True, sharey=True
    )
    x = np.array([int(r) for r in TERRAIN_ROWS])
    out_rows = []
    for ax, family in zip(axes.flat, FAMILIES):
        ax.plot(
            x,
            [teacher[(family, r)] for r in TERRAIN_ROWS],
            color=figures.REFERENCE,
            linestyle="--",
            linewidth=1.2,
            marker="o",
            markersize=3,
        )
        for student in STUDENTS:
            for arm in ARMS:
                lam = headline[(student, arm)]
                values = []
                for r in TERRAIN_ROWS:
                    seeds = []
                    for seed in ("0", "1", "2"):
                        run = runs.get((student, arm, lam, seed, family))
                        if run is not None and (run["run_id"], family, r) in rows:
                            seeds.append(rows[(run["run_id"], family, r)])
                    values.append(iqm(seeds) if seeds else np.nan)
                    out_rows.append(
                        [family, r, student, arm, lam, values[-1], len(seeds)]
                    )
                ax.plot(
                    x,
                    values,
                    color=ARM_COLOUR[arm],
                    linestyle=STUDENT_STYLE[student],
                    linewidth=1.6,
                    marker="o" if student == "trudi" else "s",
                    markerfacecolor=ARM_COLOUR[arm] if student == "trudi" else "none",
                    markersize=3.5,
                )
        figures.style_axes_eval(ax, None, "")
        ax.set_title(family, fontsize=9, color=figures.INK, loc="left")
        ax.set_xticks(x)
    for ax in axes[-1]:
        ax.set_xlabel("terrain difficulty row", color=figures.INK_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("native return (seed IQM)", color=figures.INK_2, fontsize=9)
    handles = [
        Line2D([], [], color=ARM_COLOUR[arm], linewidth=2, label=ARM_LABEL[arm])
        for arm in ARMS
    ] + [
        Line2D(
            [],
            [],
            color=figures.INK_2,
            linestyle="-",
            marker="o",
            ms=3.5,
            label="TruDi",
        ),
        Line2D(
            [],
            [],
            color=figures.INK_2,
            linestyle=":",
            marker="s",
            markerfacecolor="none",
            ms=3.5,
            label="Gaussian",
        ),
        Line2D(
            [],
            [],
            color=figures.REFERENCE,
            linestyle="--",
            marker="o",
            ms=3,
            label="routed teachers",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=6,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.8,
        columnspacing=1.0,
    )
    written = _save(fig, out_dir, "F21", rect=(0, 0, 1, 0.95))
    out_rows += [
        [family, r, "teacher", "", "", teacher[(family, r)], ""]
        for family in FAMILIES
        for r in TERRAIN_ROWS
    ]
    written.append(
        _write_csv(
            out_dir / "F21-data.csv",
            ["family", "terrain_row", "student", "arm", "lambda", "seed_iqm", "seeds"],
            out_rows,
        )
    )
    written.append(_write_checks(out_dir / "F21-checks.json", checks))
    return written


# ---------------------------------------------------------------- F22, F23 training signals


HISTORIES = "diagnostic-histories.csv.gz"
TEACHER = "trudi/teacher/"
AM_KEYS = ("task_reward_mean", "matching_reward_mean", "shaped_reward_mean")
KD_LOSS = {"trudi": "ell_a_active_mean", "gaussian": "kl_active_mean"}
KD_LOSS_LABEL = {"trudi": "score regression loss", "gaussian": "KL to teacher"}
FAMILY_COLOUR = dict(zip(FAMILIES, figures.PALETTE))
SMOOTHING = 15


@dataclass
class History:
    """One logged key of one run: transitions and values, in logged order."""

    transitions: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)


def histories(results: PublishedResults, keys: set[str]) -> dict[tuple, History]:
    """(student, arm, lambda, seed, raw_key) -> History, streamed from the histories file."""
    out: dict[tuple, History] = {}
    for row in results.stream(HISTORIES, lambda r: r["raw_key"] in keys):
        key = (
            row["student"],
            row["arm"],
            _lambda_key(row["weight"]),
            row["seed"],
            row["raw_key"],
        )
        history = out.setdefault(key, History())
        history.transitions.append(int(float(row["transitions"])))
        history.values.append(float(row["value"]))
    for history in out.values():
        order = sorted(
            range(len(history.transitions)), key=history.transitions.__getitem__
        )
        history.transitions = [history.transitions[i] for i in order]
        history.values = [history.values[i] for i in order]
    return out


def _seed_mean(series: list[History]):
    """Mean over seeds on the first seed's transitions (runs log on a shared grid)."""
    import numpy as np

    length = min(len(h.values) for h in series)
    x = np.asarray(series[0].transitions[:length], dtype=float)
    y = np.mean([h.values[:length] for h in series], axis=0)
    return x, y


def check_am_decomposition(
    results: PublishedResults, tolerance: float = 1e-6
) -> dict[str, Any]:
    """P7 check: in every logged update of every AM run, the shaped reward mean is
    the task reward mean plus the matching reward mean (the plan's "components sum
    to the logged total")."""
    keys = {TEACHER + k for k in AM_KEYS}
    rows: dict[tuple, dict[str, float]] = {}
    for row in results.stream(HISTORIES, lambda r: r["raw_key"] in keys):
        rows.setdefault((row["run_id"], row["transitions"]), {})[row["raw_key"]] = (
            float(row["value"])
        )
    failures, worst, compared = [], 0.0, 0
    for (run, transitions), values in rows.items():
        if len(values) != 3:
            failures.append(
                f"{run}@{transitions}: {sorted(values)} logged, need all three"
            )
            continue
        task, matching, shaped = (values[TEACHER + k] for k in AM_KEYS)
        compared += 1
        gap = abs(shaped - (task + matching))
        worst = max(worst, gap)
        if gap > tolerance:
            failures.append(
                f"{run}@{transitions}: shaped {shaped} != {task} + {matching}"
            )
    return {
        "check": "shaped_reward_mean = task_reward_mean + matching_reward_mean in every "
        "logged update of every AM run",
        "tolerance": tolerance,
        "compared": compared,
        "runs": len({run for run, _ in rows}),
        "worst_abs_diff": worst,
        "failures": failures,
        "passed": not failures and compared > 0,
    }


def am_share_figure(results: PublishedResults, out_dir: Path) -> list[Path]:
    """F22: teacher-matching share of the shaped reward over training, per AM weight."""
    import numpy as np
    from matplotlib.lines import Line2D

    checks = check_am_decomposition(results)
    _require(checks)
    keys = {TEACHER + k for k in AM_KEYS}
    data = histories(results, keys)
    lambdas = sorted({k[2] for k in data if k[1] == "am"}, key=float)
    plt = mpl()
    fig, axes = plt.subplots(1, len(lambdas), figsize=(TEXT_WIDTH_IN, 2.5), sharey=True)
    out_rows = []
    for ax, lam in zip(np.atleast_1d(axes), lambdas):
        for student in STUDENTS:
            shares = []
            for seed in ("0", "1", "2"):
                task = data.get(
                    (student, "am", lam, seed, TEACHER + "task_reward_mean")
                )
                match = data.get(
                    (student, "am", lam, seed, TEACHER + "matching_reward_mean")
                )
                if task is None or match is None:
                    continue
                t, m = np.asarray(task.values), np.asarray(match.values)
                share = np.abs(m) / (np.abs(t) + np.abs(m))
                shares.append(History(task.transitions, share.tolist()))
            if not shares:
                continue
            x, y = _seed_mean(shares)
            smooth = figures.smooth(y, SMOOTHING)
            ax.plot(
                x / 1e6,
                smooth,
                color=figures.PALETTE[1],
                linestyle=STUDENT_STYLE[student],
                linewidth=1.6,
            )
            out_rows += [[student, lam, int(a), b, c] for a, b, c in zip(x, y, smooth)]
        figures.style_axes_eval(
            ax,
            "transitions (millions)",
            "matching share" if ax is np.atleast_1d(axes)[0] else "",
        )
        ax.set_title(
            rf"$\lambda_{{\mathrm{{AM}}}} = {float(lam):g}$",
            fontsize=9,
            color=figures.INK,
            loc="left",
        )
        ax.set_ylim(0.0, 1.0)
    fig.legend(
        handles=[
            Line2D([], [], color=figures.PALETTE[1], linestyle="-", label="TruDi"),
            Line2D([], [], color=figures.PALETTE[1], linestyle=":", label="Gaussian"),
        ],
        loc="upper right",
        ncol=2,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(1.0, 1.0),
    )
    written = _save(fig, out_dir, "F22", rect=(0, 0, 1, 0.92))
    written.append(
        _write_csv(
            out_dir / "F22-data.csv",
            ["student", "lambda", "transitions", "share", "share_smoothed"],
            out_rows,
        )
    )
    written.append(_write_checks(out_dir / "F22-checks.json", checks))
    return written


# ------------------------------------------------------- F25 absolute effect sizes


AM_EFFECT_TERM_KEYS = ("task_reward_mean", "matching_reward_mean")
# The runner logs the penalty parts and the reward constants beside the reward
# means; the fixture scope carries only the three AM reward keys, so the
# recombination tier of the check applies only to runs that log them.
AM_EFFECT_IDENTITY_KEYS = (
    "matching_penalty_mean",
    "distance_mean",
    "lambda_value",
    "dt",
    "oracle/valid_fraction",
)
# In the runner (runs/action_matching_runner.py) the shaped reward is
# task - lambda*dt*distance on valid-label transitions and matching is
# shaped - task, so the logged matching_reward_mean is -lambda_AM*dt*D_H per
# step, averaged over every env-step of the rollout (invalid steps contribute
# zero). F25 plots both series SIGNED: the task reward starts negative (the
# robot is falling) and turns positive once walking pays, and the matching
# term is the negative shaped contribution throughout.


def check_am_teacher_term(
    results: PublishedResults, tolerance: float = 1e-6
) -> dict[str, Any]:
    """F25 check: in every logged AM update the matching part is never positive
    and shaped = task + matching where all three are logged; where a run also
    logs penalty, distance, the reward constants and the valid fraction, the
    parts recombine: -matching = penalty x valid_fraction and
    penalty = lambda x dt x distance."""
    keys = {
        TEACHER + k
        for k in AM_EFFECT_TERM_KEYS + AM_EFFECT_IDENTITY_KEYS + ("shaped_reward_mean",)
    }
    rows: dict[tuple, dict[str, float]] = {}
    for row in results.stream(
        HISTORIES, lambda r: r["raw_key"] in keys and r["arm"] == "am"
    ):
        rows.setdefault((row["run_id"], row["transitions"]), {})[row["raw_key"]] = (
            float(row["value"])
        )
    failures, worst, compared, verified = [], 0.0, 0, 0
    runs_with_matching = {
        run
        for (run, _), values in rows.items()
        if TEACHER + "matching_reward_mean" in values
    }
    absent = 0
    for (run, transitions), values in rows.items():
        if TEACHER + "matching_reward_mean" not in values:
            # A run that never logged the key cannot be hole-checked; the table
            # marks it missing. A hole inside a logging run is corruption.
            if run in runs_with_matching:
                failures.append(f"{run}@{transitions}: no matching part logged")
            else:
                absent += 1
            continue
        matching = values[TEACHER + "matching_reward_mean"]
        if matching > tolerance:
            failures.append(f"{run}@{transitions}: matching part {matching} > 0")
            continue
        task = values.get(TEACHER + "task_reward_mean")
        shaped = values.get(TEACHER + "shaped_reward_mean")
        if task is not None and shaped is not None:
            compared += 1
            gap = abs(shaped - (task + matching))
            worst = max(worst, gap)
            if gap > tolerance:
                failures.append(
                    f"{run}@{transitions}: shaped {shaped} != {task} + {matching}"
                )
        penalty = values.get(TEACHER + "matching_penalty_mean")
        distance = values.get(TEACHER + "distance_mean")
        lam = values.get(TEACHER + "lambda_value")
        dt = values.get(TEACHER + "dt")
        valid = values.get(TEACHER + "oracle/valid_fraction")
        if None in (penalty, distance, lam, dt, valid):
            continue
        verified += 1
        for name, left, right in (
            ("-matching != penalty x valid_fraction", -matching, penalty * valid),
            ("penalty != lambda x dt x distance", penalty, lam * dt * distance),
        ):
            gap = abs(left - right)
            worst = max(worst, gap)
            if gap > tolerance:
                failures.append(f"{run}@{transitions}: {name}: {left} vs {right}")
    return {
        "check": "matching_reward_mean is the negative per-step teacher penalty in "
        "every logged AM update, and where the runner logged its parts: "
        "-matching = matching_penalty_mean x valid_fraction and "
        "matching_penalty_mean = lambda_value x dt x distance_mean",
        "tolerance": tolerance,
        "runs": len({run for run, _ in rows}),
        "updates": len(rows),
        "absent_updates": absent,
        "sum_compared": compared,
        "identity_verified": verified,
        "worst_abs_diff": worst,
        "failures": failures,
        "passed": not failures and compared > 0,
    }


# F25's plotted terms, named after the authority's reward components
# (logging-authority.md "Teacher variants"); the arm itself is named in captions
# and prose ("teacher-reward arm"), never as a bare "AM" in a figure label.
TERM_STYLE = (
    ("task_reward_mean", "task reward", figures.PALETTE[0]),
    ("matching_reward_mean", r"matching term $-\lambda_{\mathrm{AM}}\Delta t\,D_H$",
     figures.PALETTE[1]),
)
CHECKPOINT_LABELS = ("onset", "middle", "last")
# Symlog threshold: the smallest term magnitudes (~5e-4) and the crossing
# region of the task reward sit in the linear band, the rest in log decades.
SYMLOG_LINTHRESH = 1e-3


def positive_onset(
    grid: list[int], seed_mean: dict[int, float]
) -> tuple[int | None, str]:
    """The first logged checkpoint whose seed-mean task reward is positive, or
    None with the reason (the sign change is a single clean crossing on the
    published scope, not chatter around zero)."""
    for point in sorted(grid):
        if point in seed_mean and seed_mean[point] > 0.0:
            return point, ""
    return None, "no logged checkpoint with a positive seed-mean task reward"


def effect_numbers(task_values: list[float], term_values: list[float]) -> dict[str, Any]:
    """The F25 table numbers for one student x weight x checkpoint from the
    per-seed logged means: the signed task-reward and matching-term means,
    their ratio where the task-reward mean is positive, and the term over the
    across-seed task-reward SD. A missing cell carries its reason instead of a
    number, never zero."""
    import numpy as np

    if not task_values or not term_values:
        return {"reasons": {"all": "no logged history at this checkpoint"}}
    task = np.asarray(task_values, dtype=float)
    term = np.asarray(term_values, dtype=float)
    mean_task = float(task.mean())
    mean_term = float(term.mean())
    out: dict[str, Any] = {
        "mean_task": mean_task,
        "mean_matching_term": mean_term,
        "ratio": None,
        "term_over_sd": None,
        "reasons": {},
    }
    if mean_task > 0.0:
        out["ratio"] = mean_term / mean_task
    else:
        out["reasons"]["ratio"] = (
            "seed-mean task reward is not positive at this checkpoint"
        )
    if len(task) > 1:
        sd = float(np.std(task, ddof=1))
        out["sd_task"] = sd
        # An SD at double-precision noise (three identical-looking logged means
        # whose mean rounds off) is zero for this table; the fixture's
        # seed-constant task reward hits exactly that.
        if sd > 1e-12 * max(1.0, abs(mean_task)):
            out["term_over_sd"] = mean_term / sd
        else:
            out["reasons"]["term_over_sd"] = (
                "across-seed SD of the task reward is zero at this checkpoint"
            )
    else:
        out["reasons"]["term_over_sd"] = (
            "fewer than two seeds logged at this checkpoint"
        )
    return out


def _tex_cell(number: Any, digits: str) -> str:
    """A formatted table cell, or an em dash when the number is missing."""
    return f"{number:{digits}}" if number is not None else "---"


def effect_table_tex(
    panels: list[tuple[str, list[list[str]]]], caption: str, notes: list[str]
) -> str:
    """The F25 print layout: one booktabs longtable, a panel per student, exact
    short lambda decimals, em dashes for missing cells with the reasons
    captioned below the table, no scaling box (the PR #107 table rules)."""
    header = [
        r"$\lambda_{\mathrm{AM}}$",
        "Checkpoint",
        r"$r_\mathrm{task}$",
        r"$-\lambda_{\mathrm{AM}}\,\Delta t\,D_H$",
        "Ratio",
        r"Term$/\mathrm{SD}(r_\mathrm{task})$",
    ]
    head_row = " & ".join(header) + r" \\"
    lines = [
        "% generated by scaldp.reporting.thesis.published_figures; do not edit",
        r"\begin{longtable}{llrrrr}",
        r"\caption{" + caption + r"}\label{fig:F25}\\",
        r"\toprule",
        head_row,
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{6}{c}{\tablename\ \thetable{} (continued)}\\",
        r"\toprule",
        head_row,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{6}{r}{\emph{continued on the next page}}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for student, rows in panels:
        lines.append(r"\multicolumn{6}{c}{\emph{" + student + r"}}\\")
        lines.append(r"\midrule")
        lines += [" & ".join(row) + r" \\" for row in rows]
    lines.append(r"\end{longtable}")
    for note in notes:
        lines.append(r"\noindent\emph{Note.} " + note)
    lines.append("")
    return "\n".join(lines)


def am_effect_figure(results: PublishedResults, out_dir: Path) -> list[Path]:
    """F25: the signed task reward against its signed matching contribution
    (-lambda_AM dt D_H) per step over training, one panel per teacher-reward
    weight, both students, seed mean with seed range, symlog y-axis so the
    sign change of the task reward stays visible; plus the checkpoint table
    (onset/middle/last), its CSV twin and the print layout."""
    import numpy as np
    from matplotlib.lines import Line2D

    checks = check_am_teacher_term(results)
    _require(checks)
    data = histories(results, {TEACHER + k for k in AM_EFFECT_TERM_KEYS})
    lambdas = sorted({k[2] for k in data if k[1] == "am"}, key=float)
    plt = mpl()
    fig, axes = plt.subplots(1, len(lambdas), figsize=(TEXT_WIDTH_IN, 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    out_rows, dropped = [], 0
    for ax, lam in zip(axes, lambdas):
        for student in STUDENTS:
            for key, _label, colour in TERM_STYLE:
                series = []
                for seed in ("0", "1", "2"):
                    h = data.get((student, "am", lam, seed, TEACHER + key))
                    if h is not None:
                        series.append(History(h.transitions, list(h.values)))
                if not series:
                    continue
                x, mean = _seed_mean(series)
                per_seed = np.asarray([h.values[: len(x)] for h in series])
                lo, hi = per_seed.min(axis=0), per_seed.max(axis=0)
                smooth = figures.smooth(mean, SMOOTHING)
                keep = np.isfinite(mean) & np.isfinite(lo)
                dropped += int((~keep).sum())
                ax.fill_between(
                    x[keep] / 1e6,
                    lo[keep],
                    hi[keep],
                    color=colour,
                    alpha=0.16,
                    linewidth=0.0,
                    zorder=2,
                )
                ax.plot(
                    x[keep] / 1e6,
                    smooth[keep],
                    color=colour,
                    linestyle=STUDENT_STYLE[student],
                    linewidth=1.6,
                    zorder=3,
                )
                out_rows += [
                    [student, lam, key, int(a), b, c, d, e]
                    for a, b, c, d, e in zip(x, mean, smooth, lo, hi)
                ]
        figures.style_axes_eval(
            ax,
            "transitions (millions)",
            "reward per step" if ax is axes[0] else "",
        )
        ax.axhline(0.0, color=figures.INK_3, linewidth=0.7, alpha=0.6, zorder=1)
        ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
        ax.set_title(
            rf"$\lambda_{{\mathrm{{AM}}}} = {float(lam):g}$",
            fontsize=9,
            color=figures.INK,
            loc="left",
        )
    fig.legend(
        handles=[
            Line2D([], [], color=colour, linestyle="-", label=label)
            for _, label, colour in TERM_STYLE
        ]
        + [
            Line2D([], [], color=figures.INK, linestyle=style, label=STUDENT_LABEL[s])
            for s, style in (("trudi", "-"), ("gaussian", ":"))
        ],
        loc="upper right",
        ncol=2,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(1.0, 1.0),
    )
    written = _save(fig, out_dir, "F25", rect=(0, 0, 1, 0.9))
    written.append(
        _write_csv(
            out_dir / "F25-data.csv",
            [
                "student",
                "lambda",
                "quantity",
                "transitions",
                "seed_mean",
                "seed_mean_smoothed",
                "seed_min",
                "seed_max",
            ],
            out_rows,
        )
    )

    # ---- the checkpoint table, its twin and the print layout
    table_rows, notes = [], []
    panels: dict[str, list[list[str]]] = {student: [] for student in STUDENTS}
    grids: set[tuple[int, ...]] = set()
    for student in STUDENTS:
        for lam in lambdas:
            first = data.get((student, "am", lam, "0", TEACHER + "task_reward_mean"))
            if first is None:
                note = (
                    f"{STUDENT_LABEL[student]} at weight {float(lam):g}: no logged "
                    "teacher-reward history for any seed; its rows are em dashes."
                )
                notes.append(note)
                for which in CHECKPOINT_LABELS:
                    table_rows.append(
                        [student, lam, which, "", "", "", "", "", "", note]
                    )
                    panels[student].append(
                        [f"{float(lam):g}", which, "---", "---", "---", "---"]
                    )
                continue
            grid = first.transitions
            grids.add((grid[0], grid[len(grid) // 2], grid[-1]))
            task_histories = [
                data[(student, "am", lam, seed, TEACHER + "task_reward_mean")]
                for seed in ("0", "1", "2")
                if data.get((student, "am", lam, seed, TEACHER + "task_reward_mean"))
                is not None
            ]
            length = min(len(h.values) for h in task_histories)
            shared = task_histories[0].transitions[:length]
            seed_mean = dict(
                zip(
                    shared,
                    np.mean([h.values[:length] for h in task_histories], axis=0),
                )
            )
            onset, onset_reason = positive_onset(grid, seed_mean)
            points = {"onset": onset, "middle": grid[len(grid) // 2], "last": grid[-1]}
            for which in CHECKPOINT_LABELS:
                point = points[which]
                reasons: dict[str, str] = {}
                if point is None:
                    reasons["all"] = onset_reason
                    numbers: dict[str, Any] = {}
                else:
                    per_seed_task, per_seed_term, missing_seeds = [], [], []
                    for seed in ("0", "1", "2"):
                        h_task = data.get(
                            (student, "am", lam, seed, TEACHER + "task_reward_mean")
                        )
                        h_term = data.get(
                            (student, "am", lam, seed, TEACHER + "matching_reward_mean")
                        )
                        if h_task is None or h_term is None:
                            missing_seeds.append(seed)
                            continue
                        index = h_task.transitions.index(point)
                        per_seed_task.append(h_task.values[index])
                        per_seed_term.append(h_term.values[index])
                    numbers = effect_numbers(per_seed_task, per_seed_term)
                    reasons = dict(numbers["reasons"])
                    if missing_seeds:
                        reasons["seeds"] = (
                            f"seed(s) {' and '.join(missing_seeds)} have no logged "
                            "history at this checkpoint"
                        )
                note = "; ".join(reasons.values())
                if note and note not in notes:
                    notes.append(note)
                table_rows.append(
                    [
                        student,
                        lam,
                        which,
                        "" if point is None else point,
                        numbers.get("mean_task", ""),
                        numbers.get("mean_matching_term", ""),
                        numbers.get("ratio", ""),
                        numbers.get("term_over_sd", ""),
                        numbers.get("sd_task", ""),
                        note,
                    ]
                )
                panels[student].append(
                    [
                        f"{float(lam):g}",
                        which,
                        _tex_cell(numbers.get("mean_task"), ".3f"),
                        _tex_cell(numbers.get("mean_matching_term"), ".4f"),
                        _tex_cell(numbers.get("ratio"), ".3f"),
                        _tex_cell(numbers.get("term_over_sd"), ".2f"),
                    ]
                )
    written.append(
        _write_csv(
            out_dir / "F25-table.csv",
            [
                "student",
                "lambda",
                "checkpoint",
                "transitions",
                "mean_task",
                "mean_matching_term",
                "ratio_term_over_task",
                "term_over_seed_sd_task",
                "seed_sd_task",
                "note",
            ],
            table_rows,
        )
    )
    caption = (
        "Teacher-reward arm: the signed per-step task reward and its signed "
        "matching contribution at three logged checkpoints"
        + (
            " (middle "
            + f"{next(iter(grids))[1]:,}, last {next(iter(grids))[2]:,}; the onset "
            "transition of every row is in the CSV twin)"
            if len(grids) == 1
            else ""
        )
        + (
            ". Mean over seeds of the per-seed logged rollout means, in reward "
            "units per step. Onset is the first logged checkpoint whose "
            "seed-mean task reward is positive (the reward starts negative, "
            "while the robot is falling, and crosses zero once). The matching "
            "contribution is the logged \\texttt{matching\\_reward\\_mean}, i.e. "
            r"$-\lambda_{\mathrm{AM}}\,\Delta t\,D_H$ per step; the ratio divides "
            r"it by the signed $r_\mathrm{task}$ where that mean is positive, "
            "and is an em dash elsewhere; the last column divides the term by "
            r"the across-seed sample SD of $r_\mathrm{task}$. Em dashes mark "
            "missing values; their reasons are captioned below the table."
        )
    )
    tex_path = out_dir / "F25-table.tex"
    tex_path.write_text(
        effect_table_tex(
            [(STUDENT_LABEL[s], panels[s]) for s in STUDENTS if panels[s]],
            caption,
            notes,
        ),
        encoding="utf-8",
    )
    written.append(tex_path)
    checks["non_finite_points_dropped"] = dropped
    written.append(_write_checks(out_dir / "F25-checks.json", checks))
    return written


def kd_family_decomposition(results: PublishedResults) -> dict[str, Any]:
    """How far the logged total KD loss sits from the active-row-weighted mean of the
    per-family losses. Reported, not enforced: the loggers average per minibatch."""
    fams = list(FAMILIES)
    keys = set()
    for student, loss in KD_LOSS.items():
        keys.add(f"{TEACHER}guided_kd/{loss}")
        keys |= {f"{TEACHER}family/{f}/guided_kd/{loss}" for f in fams}
    keys |= {f"{TEACHER}family/{f}/guided_kd/active_rows" for f in fams}
    rows: dict[tuple, dict[str, float]] = {}
    for row in results.stream(HISTORIES, lambda r: r["raw_key"] in keys):
        rows.setdefault((row["student"], row["run_id"], row["transitions"]), {})[
            row["raw_key"]
        ] = float(row["value"])
    worst = {}
    for (student, _, _), v in rows.items():
        loss = KD_LOSS.get(student)
        total = v.get(f"{TEACHER}guided_kd/{loss}") if loss else None
        if total is None:
            continue
        pairs = [
            (
                v.get(f"{TEACHER}family/{f}/guided_kd/active_rows"),
                v.get(f"{TEACHER}family/{f}/guided_kd/{loss}"),
            )
            for f in fams
        ]
        pairs = [(n, x) for n, x in pairs if n and x is not None]
        if not pairs:
            continue
        mean = sum(n * x for n, x in pairs) / sum(n for n, _ in pairs)
        worst[student] = max(
            worst.get(student, 0.0), abs(mean - total) / max(1.0, abs(total))
        )
    return {"worst_relative_gap": worst}


def kd_signal_figure(results: PublishedResults, out_dir: Path) -> list[Path]:
    """F23: per-family KD loss over training per weight (both students); second figure:
    TruDi score error by denoising step at the end of training, projection fraction."""
    import numpy as np
    from matplotlib.lines import Line2D

    fams = list(FAMILIES)
    loss_keys = {
        f"{TEACHER}family/{f}/guided_kd/{KD_LOSS[s]}" for f in fams for s in STUDENTS
    }
    step_keys = {
        f"{TEACHER}guided_kd/score_sq_error_by_timestep/r{r}" for r in range(1, 9)
    }
    proj_key = f"{TEACHER}guided_kd/projection_fraction"
    data = histories(results, loss_keys | step_keys | {proj_key})
    lambdas = sorted({k[2] for k in data if k[1] == "kd"}, key=float)
    plt = mpl()

    fig, axes = plt.subplots(2, len(lambdas), figsize=(TEXT_WIDTH_IN, 4.4), sharex=True)
    out_rows = []
    for r, student in enumerate(STUDENTS[::-1]):  # TruDi on top
        for c, lam in enumerate(lambdas):
            ax = axes[r, c]
            for family in fams:
                key = f"{TEACHER}family/{family}/guided_kd/{KD_LOSS[student]}"
                series = [
                    data[(student, "kd", lam, s, key)]
                    for s in ("0", "1", "2")
                    if (student, "kd", lam, s, key) in data
                ]
                if not series:
                    continue
                x, y = _seed_mean(series)
                smooth = figures.smooth(y, SMOOTHING)
                ax.plot(x / 1e6, smooth, color=figures.CLASS_COLOUR[student], linestyle=("-", "--", ":", "-.")[fams.index(family)], linewidth=1.4)
                out_rows += [[student, lam, family, int(a), b] for a, b in zip(x, y)]
            if student == "gaussian":  # KL spans two decades; the score loss does not
                ax.set_yscale("log")
            figures.style_axes_eval(
                ax,
                "transitions (millions)" if r == 1 else None,
                ("score loss (TruDi)" if student == "trudi" else "KL (Gaussian)") if c == 0 else "",
            )
            if r == 0:
                ax.set_title(
                    rf"$\lambda_{{\mathrm{{KD}}}} = {float(lam):g}$",
                    fontsize=9,
                    color=figures.INK,
                    loc="left",
                )
    fig.legend(
        handles=[
            Line2D([], [], color=figures.INK, linestyle=("-", "--", ":", "-.")[fams.index(f)], linewidth=2, label=f) for f in fams
        ],
        loc="upper center",
        ncol=4,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    written = _save(fig, out_dir, "F23", rect=(0, 0, 1, 0.94))

    fig2, (ax_s, ax_p) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.5))
    shades = [figures.PALETTE[0]] * len(lambdas)
    step_rows, proj_rows = [], []
    for weight_index, (shade, lam) in enumerate(zip(shades, lambdas)):
        finals = []
        for seed in ("0", "1", "2"):
            per_step = []
            for step in range(1, 9):
                h = data.get(
                    (
                        "trudi",
                        "kd",
                        lam,
                        seed,
                        f"{TEACHER}guided_kd/score_sq_error_by_timestep/r{step}",
                    )
                )
                per_step.append(float(np.mean(h.values[-20:])) if h else np.nan)
            finals.append(per_step)
        finals = np.asarray(finals)
        centre = [iqm([v for v in finals[:, j] if np.isfinite(v)]) for j in range(8)]
        ax_s.plot(
            range(1, 9),
            centre,
            color=figures.PALETTE[0],
            linestyle=("-", "--", ":")[weight_index],
            marker=("o", "s", "^")[weight_index],
            markersize=3.5,
            linewidth=1.6,
            label=rf"$\lambda={float(lam):g}$",
        )
        step_rows += [[lam, j + 1, centre[j]] for j in range(8)]
        for student in STUDENTS:
            series = [
                data[(student, "kd", lam, s, proj_key)]
                for s in ("0", "1", "2")
                if (student, "kd", lam, s, proj_key) in data
            ]
            if not series:
                continue
            x, y = _seed_mean(series)
            ax_p.plot(
                x / 1e6,
                figures.smooth(y, SMOOTHING),
                color=figures.CLASS_COLOUR[student],
                linestyle=("-", "--", ":")[weight_index],
                marker=("o", "s", "^")[weight_index], markevery=max(1, len(x)//10), markersize=2,
                linewidth=1.4,
            )
            proj_rows += [[student, lam, int(a), b] for a, b in zip(x, y)]
    ax_s.set_yscale("log")
    figures.style_axes_eval(
        ax_s, "corruption step $r$ (clean end $r=1$)", "TruDi score error (final)"
    )
    ax_s.set_xticks(range(1, 9))
    ax_s.set_title("(a)", loc="left", fontsize=9, color=figures.INK)
    ax_s.legend(fontsize=7, frameon=False)
    figures.style_axes_eval(ax_p, "transitions (millions)", "projection fraction")
    ax_p.set_title("(b)", loc="left", fontsize=9, color=figures.INK)
    ax_p.legend(
        handles=[
            Line2D([], [], color=figures.PALETTE[0], linestyle="-", label="TruDi"),
            Line2D([], [], color=figures.INK, linestyle="-", label="Gaussian"),
        ],
        fontsize=7,
        frameon=False,
    )
    written += _save(fig2, out_dir, "F23_2")
    written.append(
        _write_csv(
            out_dir / "F23-data.csv",
            ["student", "lambda", "family", "transitions", "loss"],
            out_rows,
        )
    )
    written.append(
        _write_csv(
            out_dir / "F23_2-data.csv", ["lambda", "step", "score_error_iqm"], step_rows
        )
    )
    checks = {
        "check": "F23 has no plan check of its own (P7's check is F22's decomposition); "
        "recorded: the per-family KD decomposition gap",
        **kd_family_decomposition(results),
        "passed": True,
        "failures": [],
    }
    written.append(_write_checks(out_dir / "F23-checks.json", checks))
    return written


# ---------------------------------------------------------------- T6, F24 efficiency


def normalized_auc(transitions: list[float], values: list[float]) -> float:
    """Trapezoids between observed checkpoints divided by the span: the mean return
    over the observed window. No extrapolation to t = 0 (the pages' method)."""
    if len(transitions) < 2:
        raise ValueError("an AUC needs at least two checkpoints")
    area = 0.0
    for (t0, v0), (t1, v1) in zip(
        zip(transitions, values), zip(transitions[1:], values[1:])
    ):
        if t1 <= t0:
            raise ValueError("checkpoints must increase")
        area += 0.5 * (v0 + v1) * (t1 - t0)
    return area / (transitions[-1] - transitions[0])


def check_auc(results: PublishedResults, tolerance: float = 1e-9) -> dict[str, Any]:
    """P8 check: the AUC of a constant curve is that constant, and normalized_auc
    over curves.csv reproduces every published per-run normalized_auc in auc.csv."""
    failures = []
    for constant in (0.0, 1.0, 37.5, -4.0):
        got = normalized_auc([1.0, 2.0, 5.0, 9.0], [constant] * 4)
        if not _close(got, constant, tolerance):
            failures.append(f"constant {constant}: AUC {got}")
    curves: dict[str, list[tuple[float, float]]] = {}
    for row in results.rows("curves.csv"):
        curves.setdefault(row["run_id"], []).append(
            (float(row["transitions"]), float(row["value"]))
        )
    worst, compared = 0.0, 0
    for row in results.rows("auc.csv"):
        published = _float(row["normalized_auc"])
        if published is None:
            continue
        points = sorted(
            p
            for p in curves.get(row["run_id"], [])
            if float(row["first_transitions"]) <= p[0] <= float(row["last_transitions"])
        )
        ours = normalized_auc([p[0] for p in points], [p[1] for p in points])
        compared += 1
        worst = max(worst, abs(ours - published))
        if not _close(ours, published, tolerance):
            failures.append(f"{row['run_id']}: {ours} != published {published}")
    return {
        "check": "AUC of a constant curve equals the constant; normalized_auc over curves.csv "
        "reproduces auc.csv for every run with a published value",
        "tolerance": tolerance,
        "runs_compared": compared,
        "worst_abs_diff": worst,
        "failures": failures,
        "passed": not failures and compared > 0,
    }


def auc_table(results: PublishedResults, out_dir: Path) -> list[Path]:
    """T6: normalized AUC of the seed-IQM return curve, full span and common window,
    exactly as published (Gaussian only: the pages mark AUC exploratory, H-E182)."""
    checks = check_auc(results)
    _require(checks)
    common = {
        (r["student"], r["arm"], _lambda_key(r["weight"])): r
        for r in results.rows("common-window-auc-summaries.csv")
    }
    labels = group_labels(results)

    def cell(row: dict[str, str] | None) -> str:
        if row is None or _float(row["iqm"]) is None:
            return "n/a"
        return f"{float(row['iqm']):.1f} [{float(row['ci95_low']):.1f}, {float(row['ci95_high']):.1f}]"

    rows = []
    for row in results.rows("auc-summaries.csv"):
        key = (row["student"], row["arm"], _lambda_key(row["weight"]))
        status = row.get("status", "")
        rows.append(
            [
                labels.get(key, "/".join(key)),
                cell(row),
                cell(common.get(key)),
                "" if status == "available" else status,
            ]
        )
    written = [
        _write_csv(
            out_dir / "T6.csv",
            [
                "group",
                "full-span AUC (seed IQM [95% CI])",
                "common-window AUC (seed IQM [95% CI])",
                "note",
            ],
            rows,
        )
    ]
    written.append(_write_checks(out_dir / "T6-checks.json", checks))
    return written


def check_compute(results: PublishedResults, tolerance: float = 1e-9) -> dict[str, Any]:
    """F24 inputs: every run in compute.csv has one final mixed return, and its
    component seconds are collection plus learning seconds."""
    final = {
        r["run_id"]: r
        for r in results.rows("seed-values.csv")
        if r["condition"] == "mixed" and r["metric"] == RETURN
    }
    failures, worst = [], 0.0
    rows = results.rows("compute.csv")
    for row in rows:
        if row["run_id"] not in final:
            failures.append(f"{row['run_id']}: no final mixed return")
        parts = float(row["collection_seconds"]) + float(row["learning_seconds"])
        gap = abs(float(row["component_seconds"]) - parts)
        worst = max(worst, gap)
        if not _close(float(row["component_seconds"]), parts, tolerance):
            failures.append(
                f"{row['run_id']}: component {row['component_seconds']} != {parts}"
            )
    return {
        "check": "compute.csv runs join one final mixed return each; component = "
        "collection + learning seconds",
        "tolerance": tolerance,
        "runs": len(rows),
        "joined": sum(r["run_id"] in final for r in rows),
        "worst_abs_diff_seconds": worst,
        "failures": failures,
        "passed": not failures and bool(rows),
    }


def cost_return_figure(results: PublishedResults, out_dir: Path) -> list[Path]:
    """F24: training compute (collection + learning hours) against final mixed return,
    one point per run, one panel per GPU type (hours do not compare across GPUs)."""
    from matplotlib.lines import Line2D

    checks = check_compute(results)
    _require(checks)
    final = {
        r["run_id"]: float(r["value"])
        for r in results.rows("seed-values.csv")
        if r["condition"] == "mixed"
        and r["metric"] == RETURN
        and _float(r["value"]) is not None
    }
    rows = results.rows("compute.csv")
    gpus = sorted({r["gpu"] for r in rows})
    plt = mpl()
    fig, axes = plt.subplots(1, len(gpus), figsize=(TEXT_WIDTH_IN, 2.8), sharey=True)
    axes = list(axes) if len(gpus) > 1 else [axes]
    markers = {"trudi": "o", "gaussian": "s"}
    out_rows = []
    for ax, gpu in zip(axes, gpus):
        for row in rows:
            if row["gpu"] != gpu or row["run_id"] not in final:
                continue
            hours = float(row["component_seconds"]) / 3600.0
            ax.scatter(
                hours,
                final[row["run_id"]],
                s=26,
                marker=markers[row["student"]],
                facecolors="none" if row["student"] == "gaussian" else figures.PALETTE[0],
                edgecolors=figures.CLASS_COLOUR[row["student"]],
                linewidths=0.8,
                alpha=0.9,
                zorder=3,
            )
            out_rows.append(
                [
                    row["run_id"],
                    row["student"],
                    row["arm"],
                    row["weight"],
                    row["seed"],
                    gpu,
                    hours,
                    final[row["run_id"]],
                ]
            )
        figures.style_axes_eval(
            ax,
            "collection + learning hours",
            "final mixed return" if ax is axes[0] else "",
        )
        ax.set_title(
            gpu.replace("NVIDIA ", ""), fontsize=9, color=figures.INK, loc="left"
        )
    handles = [
        Line2D(
            [], [], color=figures.CLASS_COLOUR[s], marker=markers[s], markerfacecolor="none" if s == "gaussian" else figures.PALETTE[0], lw=0, label=STUDENT_LABEL[s]
        )
        for s in STUDENTS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    written = _save(fig, out_dir, "F24", rect=(0, 0, 1, 0.9))
    written.append(
        _write_csv(
            out_dir / "F24-data.csv",
            [
                "run_id",
                "student",
                "arm",
                "weight",
                "seed",
                "gpu",
                "hours",
                "final_mixed_return",
            ],
            out_rows,
        )
    )
    written.append(_write_checks(out_dir / "F24-checks.json", checks))
    return written


# ---------------------------------------------------------------- F4 / F9 / F5


def _complete_rows(rows, keys, expected, numeric):
    """Refuse duplicate/missing cells or invalid intervals before plotting."""
    failures, seen = [], set()
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in seen:
            failures.append(f"duplicate {key}")
        seen.add(key)
        if any(_float(row.get(k)) is None for k in numeric):
            failures.append(f"non-finite value at {key}")
        elif {"estimate", "ci95_low", "ci95_high"} <= set(numeric):
            if not float(row["ci95_low"]) <= float(row["estimate"]) <= float(row["ci95_high"]):
                failures.append(f"interval does not contain estimate at {key}")
    if seen != expected:
        failures.append(f"missing {sorted(expected - seen)}; extra {sorted(seen - expected)}")
    return failures


def _scope_families(results):
    return tuple(f for f in FAMILIES if f != "slopes" or results.scope_id != "no-slopes")


def h1a1_rows(results, metric=RETURN):
    return [r for r in results.rows("headline-contrasts.csv")
            if r["question"] == "H1a.1" and r["metric"] == metric]


def check_h1a1(results, metric=RETURN):
    rows = h1a1_rows(results, metric)
    expected = {(f"{s} {a}: four-terrain − single-terrain", f)
                for s in STUDENTS for a in ARMS for f in _scope_families(results)}
    failures = _complete_rows(rows, ("comparison", "condition"), expected,
                              ("estimate", "ci95_low", "ci95_high"))
    failures += [f"unavailable {r['comparison']}/{r['condition']}" for r in rows
                 if r["status"] != "available" or not r["a_run_ids"] or not r["b_run_ids"]]
    return dict(check="H1a.1 complete published student × arm × family contrasts; finite intervals and run identities",
                rows=len(rows), failures=failures, passed=not failures)


def _published_csv(out_dir, register_id, rows):
    """Keep the CSV's original decimal strings in the plotted-data export."""
    return _write_csv(out_dir / f"{register_id}-data.csv", list(rows[0]),
                      [[r[k] for k in rows[0]] for r in rows])


H1A1_ARM_LABEL = {"zero": "Base (λ = 0)", "kd": "teacher loss", "am": "teacher reward"}


def _draw_h1a1(ax, rows, student, families, scale=1.0):
    """F4's encoding for one student: per family, the three arms' contrasts with sign-coloured CIs."""
    from matplotlib import rcParams
    for arm, offset in zip(ARMS, (-0.22, 0, 0.22)):
        own = {r["condition"]: r for r in rows if r["comparison"].startswith(f"{student} {arm}:")}
        for i, family in enumerate(families):
            r = own[family]
            mean, low, high = (float(r[k]) for k in ("estimate", "ci95_low", "ci95_high"))
            colour = figures.interval_colour((low, high))
            ax.errorbar(mean, i + offset, xerr=[[mean-low], [high-mean]], fmt="s" if student == "gaussian" else "o", ms=3 * scale,
                        markerfacecolor="none" if student == "gaussian" else colour,
                        elinewidth=rcParams["lines.linewidth"] * scale, capthick=rcParams["lines.markeredgewidth"] * scale,
                        color=colour, capsize=2 * scale, label=H1A1_ARM_LABEL[arm] if i == 0 else None)
    ax.axvline(0, color=figures.INK_3, lw=0.8 * scale, ls="--")
    ax.set_yticks(range(len(families)), families)


def h1a1_figure(results, out_dir):
    """F4: four minus single-terrain native return, separately per arm."""
    checks = check_h1a1(results)
    _require(checks)
    rows, families = h1a1_rows(results), _scope_families(results)
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.2), sharex=True, sharey=True)
    for ax, student in zip(axes, STUDENTS):
        _draw_h1a1(ax, rows, student, families)
        ax.set_title(STUDENT_LABEL[student], loc="left", fontsize=9)
        figures.style_axes_eval(ax, "four-terrain − single-terrain return", "")
    axes[0].invert_yaxis()
    fig.legend(handles=figures.interval_legend(), loc="upper center", ncol=3, frameon=False, fontsize=6.5,
               title="Per family, top to bottom: Base / teacher loss / teacher reward", title_fontsize=6.5)
    files = _save(fig, out_dir, "F4", rect=(0, 0, 1, 0.88))
    return files + [_published_csv(out_dir, "F4", rows), _write_checks(out_dir / "F4-checks.json", checks)]


def teacher_reference_rows(results):
    return [r for r in results.rows("teacher-reference.csv")
            if r["role"] == "routed_teacher_reference" and r["metric"] == RETURN]


def check_teacher_reference(results, tolerance=1e-9):
    rows = teacher_reference_rows(results)
    conditions = _scope_families(results) + (("mixed-noslopes" if results.scope_id == "no-slopes" else "mixed"),)
    expected = {(f, row) for f in conditions for row in ("0", "3", "6", "9", "equal-row mean")}
    failures = _complete_rows(rows, ("condition", "terrain_row"), expected, ("value", "trial_se"))
    worst = 0.0
    for condition in conditions:
        own = {r["terrain_row"]: r for r in rows if r["condition"] == condition}
        if set(own) != {"0", "3", "6", "9", "equal-row mean"}:
            continue
        mean = sum(float(own[k]["value"]) for k in ("0", "3", "6", "9")) / 4
        se = math.sqrt(sum(float(own[k]["trial_se"]) ** 2 for k in ("0", "3", "6", "9"))) / 4
        for key, value in (("value", mean), ("trial_se", se)):
            observed = float(own["equal-row mean"][key])
            worst = max(worst, abs(observed-value))
            if not _close(observed, value, tolerance):
                failures.append(f"{condition}: equal-row {key} {observed} != {value}")
    return dict(check="Routed teacher equal-row return and trial SE reproduce the four published rows",
                tolerance=tolerance, rows=len(rows), worst_abs_diff=worst, failures=failures, passed=not failures)


def teacher_reference_figure(results, out_dir):
    """F9: teacher returns across difficulty, band is ± one trial standard error."""
    checks = check_teacher_reference(results)
    _require(checks)
    rows = teacher_reference_rows(results)
    conditions = _scope_families(results) + (("mixed-noslopes" if results.scope_id == "no-slopes" else "mixed"),)
    plt = mpl()
    fig, axes = plt.subplots(1, len(conditions), figsize=(TEXT_WIDTH_IN, 2.5), sharey=True)
    for ax, condition in zip(axes, conditions):
        own = {r["terrain_row"]: r for r in rows if r["condition"] == condition}
        x = [0, 3, 6, 9]
        y = [float(own[str(k)]["value"]) for k in x]
        se = [float(own[str(k)]["trial_se"]) for k in x]
        ax.plot(x, y, "o-", ms=3, color=figures.REFERENCE, lw=1)
        ax.fill_between(x, [v-e for v,e in zip(y,se)], [v+e for v,e in zip(y,se)],
                        color=figures.LIGHT_FILL, alpha=0.2)
        ax.axhline(float(own["equal-row mean"]["value"]), ls="--", color=figures.REFERENCE, lw=0.8)
        ax.set_xticks(x)
        ax.set_title(condition, fontsize=8, loc="left")
        figures.style_axes_eval(ax, "difficulty row", "teacher return" if ax is axes[0] else "")
    files = _save(fig, out_dir, "F9")
    return files + [_published_csv(out_dir, "F9", rows), _write_checks(out_dir / "F9-checks.json", checks)]


def check_disagreement_points(results, tolerance=1e-9):
    points = results.rows("h1a2-points.csv")
    variants = ("H1a.2", "H1a.2 single-terrain")
    expected = {(q, s, f) for q in variants for s in STUDENTS for f in _scope_families(results)}
    failures = _complete_rows(points, ("question", "student", "family"), expected,
                              ("disagreement", "estimate", "ci95_low", "ci95_high"))
    contrasts = results.rows("headline-contrasts.csv")
    worst = 0.0
    for point in points:
        candidates = [r for r in contrasts if r["question"] == point["question"]
                      and r["condition"] == point["family"] and r["metric"] == RETURN
                      and r["a_run_ids"] == point["a_run_ids"] and r["b_run_ids"] == point["b_run_ids"]]
        if len(candidates) != 1:
            failures.append(f"no unique contrast for {point['student']}/{point['family']}/{point['question']}")
            continue
        for key in ("estimate", "ci95_low", "ci95_high"):
            a,b = float(point[key]), float(candidates[0][key])
            worst = max(worst, abs(a-b))
            if not _close(a,b,tolerance):
                failures.append(f"{point['student']}/{point['family']}: {key} differs from headline contrast")
    panels = {(p["panel_id"], p["panel_fingerprint"]) for p in points}
    if len(panels) != 1:
        failures.append("points do not share one pinned disagreement panel")
    return dict(check="Every disagreement gain and seed interval reproduces its published headline contrast",
                tolerance=tolerance, rows=len(points), worst_abs_diff=worst, failures=failures, passed=not failures)


H1A2_VARIANTS = (("H1a.2", "four-terrain"), ("H1a.2 single-terrain", "single-terrain"))


def disagreement_points(results, metric=RETURN):
    """F5's points for one metric. Return: the published h1a2-points rows, after their check.
    Another metric: each point keeps its published D_f and run identities; the gain and interval
    are that metric's published headline contrast for the same question, family and run ids."""
    checks = check_disagreement_points(results)
    _require(checks)
    points = results.rows("h1a2-points.csv")
    if metric == RETURN:
        return points
    contrasts = [r for r in results.rows("headline-contrasts.csv") if r["metric"] == metric]
    rows = []
    for point in points:
        matches = [r for r in contrasts if r["question"] == point["question"]
                   and r["condition"] == point["family"] and r["a_run_ids"] == point["a_run_ids"]
                   and r["b_run_ids"] == point["b_run_ids"]]
        if len(matches) != 1 or matches[0]["status"] != "available":
            raise CheckFailed(f"no unique available {metric} contrast for "
                              f"{point['student']}/{point['family']}/{point['question']}")
        r = matches[0]
        rows.append({**{k: point[k] for k in ("scope_id", "question", "student", "family", "disagreement")},
                     "metric": metric, **{k: r[k] for k in ("estimate", "ci95_low", "ci95_high")},
                     **{k: point[k] for k in ("a_run_ids", "b_run_ids", "panel_id", "panel_fingerprint")}})
    return rows


def _draw_disagreement(ax, rows, student, question, scale=1.0):
    """F5's encoding for one student and training variant: D_f against the gain, with CIs."""
    from matplotlib import rcParams
    for point in rows:
        if point["question"] != question or point["student"] != student:
            continue
        x,y,low,high = (float(point[k]) for k in ("disagreement", "estimate", "ci95_low", "ci95_high"))
        ax.errorbar(x,y,yerr=[[y-low],[high-y]], fmt="s" if student == "gaussian" else "o", ms=3.5 * scale,
                    markerfacecolor="none" if student == "gaussian" else figures.PALETTE[0],
                    elinewidth=rcParams["lines.linewidth"] * scale, capthick=rcParams["lines.markeredgewidth"] * scale,
                    color=figures.PALETTE[0], capsize=2 * scale)
        offset = (-5 * scale, 5 * scale) if point["family"] == "waves" else (5 * scale, 5 * scale)
        ax.annotate(point["family"], (x,y), xytext=offset, textcoords="offset points",
                    ha="right" if point["family"] == "waves" else "left", fontsize=7 * scale)
    ax.axhline(0, ls="--", lw=0.8 * scale, color=figures.INK_3)
    ax.margins(x=0.3, y=0.2)


def disagreement_figure(results, out_dir):
    """F5: saved family points; no fitted trend or new inference."""
    checks = check_disagreement_points(results)
    _require(checks)
    rows = results.rows("h1a2-points.csv")
    plt = mpl()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 4.8), sharex=True)
    for column, student in enumerate(STUDENTS):
        for row, (question, training) in enumerate(H1A2_VARIANTS):
            ax = axes[row, column]
            _draw_disagreement(ax, rows, student, question)
            ax.set_title(f"{STUDENT_LABEL[student]} · {training}", loc="left", fontsize=9)
            figures.style_axes_eval(ax, r"expert disagreement $D_f$" if row == 1 else "",
                                    "teacher-loss gain" if column == 0 else "")
    files = _save(fig, out_dir, "F5")
    return files + [_published_csv(out_dir, "F5", rows), _write_checks(out_dir / "F5-checks.json", checks)]


# ---------------------------------------------------------------- F1 / F2 / F3 / F6 / F7 / F8


def _mixed_condition(results):
    return "mixed-noslopes" if results.scope_id == "no-slopes" else "mixed"


def _selected_weights(results):
    """D7.3 automatic selection, not the separately declared headline weights."""
    chosen = {(s, "zero"): 0.0 for s in STUDENTS}
    for row in results.rows("lambda-selection.csv"):
        if row["condition"] == _mixed_condition(results) and row["metric"] == RETURN:
            if row["status"] != "available" or _float(row["selected_lambda"]) is None:
                raise CheckFailed(f"selection unavailable for {row['student']}/{row['arm']}")
            chosen[(row["student"], row["arm"])] = float(row["selected_lambda"])
    if set(chosen) != {(s, a) for s in STUDENTS for a in ARMS}:
        raise CheckFailed("incomplete D7.3 selection")
    return chosen


def _mixed_summaries(results, metric=RETURN):
    rows = [r for r in results.rows("summaries.csv")
            if r["condition"] == _mixed_condition(results) and r["metric"] == metric]
    expected = {(r["student"], r["arm"], float(r["lambda"]))
                for r in results.rows("seed-values.csv")
                if r["condition"] == _mixed_condition(results) and r["metric"] == metric}
    expected |= {(s, "zero", 0.0) for s in STUDENTS}
    normalized = [{**r, "lambda": float(r["lambda"]), "estimate": r["iqm"]} for r in rows]
    failures = _complete_rows(normalized, ("student", "arm", "lambda"), expected,
                              ("estimate", "ci95_low", "ci95_high", "seed0", "seed1", "seed2"))
    for r in rows:
        values = [float(r[f"seed{i}"]) for i in range(3)]
        if int(r["n"]) != 3 or not _close(iqm(values), float(r["iqm"]), 1e-9):
            failures.append(f"{r['group']}: seed count or IQM differs")
    if failures:
        raise CheckFailed(str(failures))
    return sorted(rows, key=lambda r: (STUDENTS.index(r["student"]), ARMS.index(r["arm"]),
                                       float(r["lambda"])))


def _interval(row):
    return float(row["ci95_low"]), float(row["ci95_high"])


def _core_outputs(out_dir, register_id, rows, draw, protocol):
    written = []
    for suffix in ("png", "pdf"):
        path = out_dir / f"{register_id}.{suffix}"
        draw(path)
        written.append(path)
    checks = dict(check=protocol, rows=len(rows), passed=True, failures=[])
    return written + [_published_csv(out_dir, register_id, rows),
                      _write_checks(out_dir / f"{register_id}-checks.json", checks)]


def final_categories(results, metric=RETURN):
    """F1's cells for one metric: the declared headline weights' mixed summaries and their
    plotted categories (seeds, seed IQM, 95% seed-bootstrap CI)."""
    headline = headline_lambdas(results)
    rows = [r for r in _mixed_summaries(results, metric)
            if _lambda_key(r["lambda"]) == headline[(r["student"], r["arm"])]]
    categories = [dict(label=r["group"], values=[float(r[f"seed{i}"]) for i in range(3)],
                       iqm=float(r["iqm"]), ci=_interval(r), colour_key=r["arm"], student=r["student"])
                  for r in rows]
    return rows, categories


def final_return_figure(results, out_dir):
    rows, categories = final_categories(results)
    return _core_outputs(out_dir, "F1", rows,
        lambda path: interval_points_figure(
            categories, ARM_COLOUR,
            ylabel="final task return (native reward)",
            suptitle=f"Final return · {results.scope_id}",
            caption="Declared headline weights. Seed IQM, 95% seed-bootstrap CI and seeds.",
            out=path),
        "Published last-checkpoint mixed return; three seeds reproduce IQM; declared headline weights")


def _require_shared_cpe_weights(results):
    """The CPE twins draw the return headline cells; refuse if CPE declares other weights."""
    if headline_lambdas(results, CPE) != headline_lambdas(results):
        raise CheckFailed("CPE declared weights differ from the return declared weights")


def final_cpe_figure(results, out_dir):
    """F27: F1's cells and encoding on the second headline result, CPE."""
    _require_shared_cpe_weights(results)
    rows, categories = final_categories(results, CPE)
    return _core_outputs(out_dir, "F27", rows,
        lambda path: interval_points_figure(
            categories, ARM_COLOUR,
            ylabel="command-progress efficiency",
            suptitle=f"Final CPE · {results.scope_id}",
            caption="Declared headline weights. Seed IQM, 95% seed-bootstrap CI and seeds.",
            out=path),
        "Published last-checkpoint mixed CPE; three seeds reproduce IQM; declared headline weights equal for return and CPE")


def sweep_figure(results, out_dir):
    rows, selected = _mixed_summaries(results), _selected_weights(results)
    panels = []
    for student in STUDENTS:
        zero = next(r for r in rows if r["student"] == student and r["arm"] == "zero")
        for arm in ("kd", "am"):
            own = [r for r in rows if r["student"] == student and r["arm"] == arm]
            panels.append(dict(
                title=f"{STUDENT_LABEL[student]} · {ARM_LABEL[arm]}",
                student=student, arm=arm,
                points=[(float(r["lambda"]), [float(r[f"seed{i}"]) for i in range(3)],
                         float(r["iqm"]), _interval(r)) for r in own],
                control=(float(zero["iqm"]), _interval(zero)),
                selected=selected[(student, arm)], note="Supporting: D7.3 selection (same seeds)"))
    return _core_outputs(out_dir, "F6", rows,
        lambda path: core_figures.sweep_figure(panels, suptitle=f"Supporting weight sweep · {results.scope_id}",
            caption="Seed IQM and 95% seed-bootstrap CI; dots: seeds; band: zero control; rings: supporting D7.3 selection, not headlines.",
            out=path),
        "Supporting sweep: every published mixed-return weight, zero controls and D7.3-selected rings")


INTERACTION_SOURCE_METRIC = f"metric={RETURN}"
# The publisher writes one supporting-interaction table per metric (results_contrasts).
INTERACTION_TABLE = {RETURN: "fixed-weight-interactions.csv", CPE: "fixed-weight-interactions-cpe.csv"}


def declared_interaction(results, metric=RETURN):
    """The supporting (T-KD − T-0) − (G-KD − G-0) row at the declared KD weights, read from
    the metric's own published table; refuses rows of another metric or ambiguous matches."""
    headline, condition = headline_lambdas(results), _mixed_condition(results)
    trudi, gaussian = headline[("trudi", "kd")], headline[("gaussian", "kd")]
    name = INTERACTION_TABLE[metric]
    interactions = results.rows(name)
    if metric != RETURN and any(not r["source"].endswith(f"metric={metric}") for r in interactions):
        raise CheckFailed(f"{name} holds a row of another metric")
    matches = [r for r in interactions
               if r["condition"] == condition
               and _lambda_key(r["trudi_weight"]) == trudi
               and _lambda_key(r["gaussian_weight"]) == gaussian]
    if len(matches) != 1:
        raise CheckFailed("no unique declared-weight interaction")
    r = matches[0]
    return dict(contrast=r["contrast"] + " (supporting)",
                estimate=float(r["estimate"]),
                ci95_low=float(r["ci95_low"]), ci95_high=float(r["ci95_high"]),
                source_comparison=r["contrast"], source=name,
                a_lambda=trudi, b_lambda=gaussian, a_run_ids="", b_run_ids="",
                role="supporting interaction", weight_sensitive=False,
                weight_sensitive_reason="", sweep_href="")


def _headline_contrasts(results, register_id, metric=RETURN):
    """F7/F8 rows for one metric. Return carries the published H1b weight-sensitivity
    annotation and F8's supporting interaction. The publisher writes both for return only,
    so another metric gets no annotation (weight_sensitive None) and no interaction row."""
    headline, condition = headline_lambdas(results), _mixed_condition(results)
    published = [r for r in results.rows("headline-contrasts.csv")
                 if r["condition"] == condition and r["metric"] == metric]

    def headline_row(question, comparison, label, a_lambda, b_lambda):
        matches = [r for r in published
                   if r["question"] == question and r["comparison"] == comparison]
        if len(matches) != 1 or matches[0]["status"] != "available":
            raise CheckFailed(f"no unique available headline contrast: {comparison}")
        r = matches[0]
        return dict(contrast=label, estimate=float(r["estimate"]),
                    ci95_low=float(r["ci95_low"]), ci95_high=float(r["ci95_high"]),
                    source_comparison=comparison, source="headline-contrasts.csv",
                    a_lambda=a_lambda, b_lambda=b_lambda,
                    a_run_ids=r["a_run_ids"], b_run_ids=r["b_run_ids"],
                    role="declared headline", weight_sensitive=False,
                    weight_sensitive_reason="", sweep_href="")

    if register_id == "F7":
        rows = []
        answers = results.rows("hypothesis-answers.csv")
        for student in STUDENTS:
            kd, am = headline[(student, "kd")], headline[(student, "am")]
            comparison = f"{student} KD − AM"
            # The publisher's raw question key predates the declared/headline distinction.
            row = headline_row("H1b selected weights", comparison,
                f"{STUDENT_LABEL[student]}: KD {float(kd):g} − AM {float(am):g}", kd, am)
            if metric != RETURN:
                row.update(weight_sensitive=None,
                           weight_sensitive_reason="no published H1b annotation for this metric")
                rows.append(row)
                continue
            matches = [r for r in answers if r["question"] == "H1b selected weights"
                       and r["contrast"] == comparison and r["conditions"] == condition
                       and r["metric"] == RETURN]
            if len(matches) != 1:
                raise CheckFailed(f"no unique published H1b annotation: {comparison}")
            answer = matches[0]
            row.update(weight_sensitive=answer["weight_sensitive"] == "True",
                       weight_sensitive_reason=answer["weight_sensitive_reason"],
                       sweep_href=answer["sweep_href"])
            if row["weight_sensitive"] and not row["weight_sensitive_reason"]:
                raise CheckFailed(f"missing weight-sensitivity reason: {comparison}")
            rows.append(row)
    else:
        trudi, gaussian = headline[("trudi", "kd")], headline[("gaussian", "kd")]
        rows = [headline_row("H2 headline mixed", "TruDi KD − Gaussian KD",
            f"KD: TruDi {float(trudi):g} − Gaussian {float(gaussian):g}", trudi, gaussian)]
        if metric != RETURN:
            interactions = results.rows("fixed-weight-interactions.csv")
            if any(not r["source"].endswith(INTERACTION_SOURCE_METRIC) for r in interactions):
                raise CheckFailed("fixed-weight-interactions.csv holds a non-return row")
            return rows
        rows.append(declared_interaction(results))
    failures = _complete_rows(rows, ("contrast",), {(r["contrast"],) for r in rows},
                              ("estimate", "ci95_low", "ci95_high"))
    if failures:
        raise CheckFailed(str(failures))
    return rows


# The CPE twin of a return contrast figure: register id -> the return figure it mirrors.
CPE_CONTRASTS = {"F28": "F7", "F29": "F8"}


def headline_contrast_figure(results, out_dir, register_id, metric=RETURN):
    """F7/F8 on return; their CPE twins F28/F29 (CPE_CONTRASTS) on CPE. The CPE twins carry
    no H1b weight annotation and no interaction row, which the publisher writes for return only."""
    import textwrap

    source_id = CPE_CONTRASTS.get(register_id, register_id)
    if metric != RETURN:
        _require_shared_cpe_weights(results)
    rows = _headline_contrasts(results, source_id, metric)
    unit = "task return" if metric == RETURN else "CPE"
    caption = "Declared headline weights; 95% unpaired seed-bootstrap CI."
    for row in rows:
        if row["weight_sensitive"]:
            caption += "\n" + textwrap.fill(
                "Published TruDi weight sensitivity: " + row["weight_sensitive_reason"], width=105)
    protocol = ("Manifest-verified declared headline contrasts; published H1b annotations; interaction at declared KD weights"
                if metric == RETURN else
                f"Manifest-verified declared headline {unit} contrasts; no {unit} H1b annotation or interaction is published")
    return _core_outputs(out_dir, register_id, rows,
        lambda path: contrast_figure(
            [(r["contrast"], r["estimate"], _interval(r), None) for r in rows],
            xlabel=f"difference in final {unit} (KD − AM)" if source_id == "F7"
                   else f"difference in final {unit}",
            suptitle=f"{register_id} · declared headline weights · {results.scope_id}",
            caption=caption,
            out=path),
        protocol)


def _seed_curves(records):
    """Common recorded checkpoints only; never interpolate across seeds."""
    from scaldp.analysis.analyses.thesis_common import seed_iqm_curve

    seeds = []
    for run_id in sorted({r["run_id"] for r in records}):
        own = sorted((float(r["transitions"]), float(r["value"]))
                     for r in records if r["run_id"] == run_id)
        seeds.append((run_id, [x / 1e6 for x, _ in own], [y for _, y in own]))
    x, y, _ = seed_iqm_curve([(xs, ys) for _, xs, ys in seeds])
    return seeds, (x, y)


def crossing_figures(results, out_dir):
    marks = results.rows("crossings.csv")
    curves = results.rows("curves.csv")
    identities = {r["run_id"]: r for r in marks if r["headline"] == "True"}
    if not identities or {r["run_id"] for r in curves} != set(identities):
        raise CheckFailed("crossing identities do not match published curves")
    failures = []
    for r in marks:
        own = sorted((float(p["transitions"]), float(p["value"]))
                     for p in curves if p["run_id"] == r["run_id"])
        at = next((x for x, y in own if y >= float(r["threshold"])), None)
        censored = r["censored"] == "True"
        if censored != (at is None) or (not censored and at != float(r["crossing_transitions"])):
            failures.append(f"{r['run_id']}: crossing differs")
        if censored and float(r["censored_at"]) != own[-1][0]:
            failures.append(f"{r['run_id']}: censoring window differs")
    if failures:
        raise CheckFailed(str(failures))
    written = []
    for student in STUDENTS:
        own_marks = [r for r in marks if r["student"] == student]
        groups = sorted({r["group"] for r in own_marks})
        series = []
        for group in groups:
            ids = {r["run_id"] for r in own_marks if r["group"] == group}
            seeds, aggregate = _seed_curves([r for r in curves if r["run_id"] in ids])
            series.append(dict(group=group, student=student, seeds=seeds, aggregate=aggregate))
        parsed = [{**r, "censored": r["censored"] == "True",
                   "censored_at": _float(r["censored_at"]),
                   "crossing_transitions": _float(r["crossing_transitions"])}
                  for r in own_marks if r["headline"] == "True"]
        thresholds = sorted({(float(r["fraction"]), float(r["threshold"]), r["headline"] == "True")
                             for r in own_marks})
        for suffix in ("png", "pdf"):
            path = out_dir / f"F2{'_2' if student == 'trudi' else ''}.{suffix}"
            crossing_figure(series, parsed, thresholds, figures.stable_colours(groups),
                suptitle=f"{STUDENT_LABEL[student]} · {results.scope_id}",
                caption="Observed checkpoint grid, no interpolation. 70/80/90% teacher return; 80% headline. Open: censored.",
                out=path)
            written.append(path)
    return written + [_published_csv(out_dir, "F2", marks),
        _write_checks(out_dir / "F2-checks.json", dict(
            check="All published first crossings and right-censoring windows reproduce curves.csv",
            passed=True, failures=[], rows=len(marks)))]


def wall_clock_figure(results, out_dir):
    keys = ("Perf/collection_time", "Perf/learning_time")
    timers = {}
    for r in results.stream("diagnostic-histories.csv.gz", lambda r: r["raw_key"] in keys):
        point = timers.setdefault(r["run_id"], {}).setdefault(float(r["transitions"]), {})
        if r["raw_key"] in point:
            raise CheckFailed(f"duplicate timer {r['run_id']}/{r['transitions']}/{r['raw_key']}")
        point[r["raw_key"]] = float(r["value"])
    compute = results.rows("compute.csv")
    if set(timers) != {r["run_id"] for r in compute}:
        raise CheckFailed("timer run set differs from compute.csv")
    rows = []
    for r in compute:
        total = 0.0
        for x, point in sorted(timers[r["run_id"]].items()):
            if set(point) != set(keys) or any(not math.isfinite(v) or v < 0 for v in point.values()):
                raise CheckFailed(f"incomplete or invalid timers at {r['run_id']}/{x}")
            total += sum(point.values())
            rows.append(dict(run_id=r["run_id"], student=r["student"], arm=r["arm"],
                             weight=r["weight"], seed=r["seed"], gpu=r["gpu"],
                             transitions=x, value=total / 3600))
        if not _close(total, float(r["component_seconds"]), 1e-9):
            raise CheckFailed(f"cumulative timers differ from compute.csv for {r['run_id']}")
    labels = group_labels(results)
    panels, colours = [], {}
    colour_keys = sorted({(r["arm"], float(r["weight"])) for r in rows})
    for student, gpu in sorted({(r["student"], r["gpu"]) for r in rows}):
        own = [r for r in rows if r["student"] == student and r["gpu"] == gpu]
        curves = []
        for arm, weight in sorted({(r["arm"], r["weight"]) for r in own}):
            group = labels[(student, arm, _lambda_key(weight))]
            seeds, aggregate = _seed_curves([r for r in own if (r["arm"], r["weight"]) == (arm, weight)])
            curves.append(dict(group=group, student=student, seeds=seeds, aggregate=aggregate))
            colours[group] = ARM_COLOUR[arm]
        panels.append(dict(title=f"{STUDENT_LABEL[student]} · {gpu}", unit="cumulative hours", groups=curves))
    return _core_outputs(out_dir, "F3", rows,
        lambda path: seed_group_curves_figure(
            panels, colours, suptitle="Cumulative training compute time",
            caption="Collection + learning timers per iteration; excludes startup, checkpointing and evaluation. GPUs named, not pooled.",
            out=path),
        "Cumulative paired iteration timers; every final total matches published compute.csv")


# ---------------------------------------------------------------- deck: final return | final CPE


# Chris, 2026-11-24: task return and CPE are the two headline results. The publisher has no
# multiplicity-adjusted interval for CPE, and the caption says so.
CPE_LABEL = "Task return and CPE are the two headline results. CPE intervals carry no multiplicity adjustment."
DECK_SCALE = 1.6
DECK_WIDTH_IN = 12.8
METRIC_TITLE = {RETURN: "Final task return", CPE: "Final CPE"}
METRIC_SHORT = {RETURN: "return", CPE: "CPE"}
PANEL_LABEL = {RETURN: "Return", CPE: "CPE"}


def _deck_csv(path, rows):
    header = list(dict.fromkeys(k for r in rows for k in r))
    return _write_csv(path, header, [[r.get(k, "") for k in header] for r in rows])


def _deck_outputs(out_dir, stem, rows, draw, checks):
    written = []
    for suffix in ("png", "pdf"):
        path = out_dir / f"{stem}.{suffix}"
        draw(path)
        written.append(path)
    return written + [_deck_csv(out_dir / f"{stem}-data.csv", rows),
                      _write_checks(out_dir / f"{stem}-checks.json", checks)]


def _wrapped(text, width):
    import textwrap
    return textwrap.fill(text, width=width)


def return_cpe_figures(results, out_dir):
    """Deck pairs, final task return | final CPE, on the cells and encoding of F1, F7, F8, F4
    and F5. Every number is a published row of the scope; CPE uses the declared return
    weights, which lambda-selection.csv also declares for CPE (checked). Writes
    <ID>-return-cpe.{png,pdf}, the plotted rows with their metric, and a checks record."""
    import textwrap

    from matplotlib.ticker import MaxNLocator

    from .core_figures import draw_contrasts, draw_interval_points, interval_points_handles, paired_panels_figure

    if headline_lambdas(results, CPE) != headline_lambdas(results):
        raise CheckFailed("CPE declared weights differ from the return declared weights")
    s, metrics, written = DECK_SCALE, (RETURN, CPE), []
    footer = lambda *lines: "\n".join(textwrap.fill(line, width=118) for line in (*lines, CPE_LABEL))

    # H1 (F1): seed dots, seed IQM, 95% seed-bootstrap CI per declared-weight cell.
    cells = {m: final_categories(results, m) for m in metrics}
    ylabels = {RETURN: "final task return (native reward)", CPE: "command-progress efficiency"}
    written += _deck_outputs(out_dir, "F1-return-cpe",
        [{**r, "metric": m} for m in metrics for r in cells[m][0]],
        lambda path: paired_panels_figure(
            [(METRIC_TITLE[m], lambda ax, m=m: draw_interval_points(
                ax, cells[m][1], ARM_COLOUR, ylabel=ylabels[m], scale=s, legend=False))
             for m in metrics],
            nrows=1, ncols=2, figsize=(DECK_WIDTH_IN, 5.8), scale=s, out=path, legend=interval_points_handles(s),
            caption=footer("Mixed terrain, declared headline weights. Seed IQM with 95% seed-bootstrap CI; dots: seeds.")),
        dict(check="F1 cells per metric: three seeds reproduce the published IQM; declared weights equal for return and CPE",
             rows={METRIC_SHORT[m]: len(cells[m][0]) for m in metrics}, passed=True, failures=[]))

    # H1b (F7) and H2 (F8): declared-weight contrasts with sign-coloured 95% CIs.
    for register_id, xlabel in (("F7", "difference in final {} (KD − AM)"), ("F8", "difference in final {}")):
        rows = {m: _headline_contrasts(results, register_id, m) for m in metrics}
        drawn = {m: [(_wrapped(r["contrast"], 34), r["estimate"], _interval(r), None) for r in rows[m]]
                 for m in metrics}
        notes = []
        if register_id == "F8":
            missing = [r for r in rows[RETURN] if r["role"] == "supporting interaction"]
            drawn[CPE] += [(r["contrast"], None, None, "published for return only") for r in missing]
            notes.append("The supporting interaction is published for return only "
                         "(fixed-weight-interactions.csv); the CPE panel leaves its row empty.")
        notes += ["Return: published " + STUDENT_LABEL[r["source_comparison"].split()[0]] + " weight sensitivity: "
                  + r["weight_sensitive_reason"] for r in rows[RETURN] if r["weight_sensitive"]]
        units = {RETURN: "task return", CPE: "CPE"}
        written += _deck_outputs(out_dir, f"{register_id}-return-cpe",
            [{**r, "metric": m} for m in metrics for r in rows[m]],
            lambda path, drawn=drawn, notes=notes, xlabel=xlabel: paired_panels_figure(
                [(METRIC_TITLE[m], lambda ax, m=m: (draw_contrasts(
                    ax, drawn[m], xlabel=xlabel.format(units[m]), scale=s, legend=False, labels=m == RETURN),
                    ax.xaxis.set_major_locator(MaxNLocator(5))))
                 for m in metrics],
                nrows=1, ncols=2, figsize=(DECK_WIDTH_IN, 4.6), scale=s, out=path, legend=figures.interval_legend(s),
                caption=footer("Mixed terrain, declared headline weights; 95% unpaired seed-bootstrap CI.", *notes)),
            dict(check=f"{register_id} published declared-weight contrasts per metric",
                 rows={METRIC_SHORT[m]: len(rows[m]) for m in metrics}, notes=notes, passed=True, failures=[]))

    # H1a (F4): four minus single-terrain per family, student and arm.
    families = _scope_families(results)
    h1a1 = {}
    for m in metrics:
        checks = check_h1a1(results, m)
        _require(checks)
        h1a1[m] = h1a1_rows(results, m)

    def h1a1_panel(m, student, first):
        def draw(ax):
            _draw_h1a1(ax, h1a1[m], student, families, scale=s)
            figures.style_axes_eval(ax, "four − single", "", scale=s)
            ax.invert_yaxis()
            if not first:
                ax.tick_params(axis="y", labelleft=False)
        return f"{PANEL_LABEL[m]} · {STUDENT_LABEL[student]}", draw

    written += _deck_outputs(out_dir, "F4-return-cpe",
        [{**r, "metric": m} for m in metrics for r in h1a1[m]],
        lambda path: paired_panels_figure(
            [h1a1_panel(m, student, i == 0) for i, (m, student) in
             enumerate((m, st) for m in metrics for st in STUDENTS)],
            nrows=1, ncols=4, figsize=(DECK_WIDTH_IN, 4.8), scale=s, out=path, legend=figures.interval_legend(s),
            caption=footer("Four-terrain minus single-terrain training. Per family, top to bottom: Base / teacher loss / "
                           "teacher reward; 95% seed-bootstrap CI.")),
        dict(check="H1a.1 complete published student × arm × family contrasts per metric",
             rows={METRIC_SHORT[m]: len(h1a1[m]) for m in metrics}, passed=True, failures=[]))

    # H1a (F5): published D_f against the teacher-loss gain, per student and training variant.
    points = {m: disagreement_points(results, m) for m in metrics}

    def h1a2_panel(m, student, question, training, row, column):
        def draw(ax):
            _draw_disagreement(ax, points[m], student, question, scale=s)
            figures.style_axes_eval(ax, r"expert disagreement $D_f$" if row == 1 else "",
                                    f"gain ({METRIC_SHORT[m]})" if column in (0, 2) else "", scale=s)
        return f"{PANEL_LABEL[m]} · {STUDENT_LABEL[student]}\n{training}", draw

    written += _deck_outputs(out_dir, "F5-return-cpe",
        [{"metric": m, **r} for m in metrics for r in points[m]],
        lambda path: paired_panels_figure(
            [h1a2_panel(m, student, question, training, row, 2 * mi + si)
             for row, (question, training) in enumerate(H1A2_VARIANTS)
             for mi, m in enumerate(metrics) for si, student in enumerate(STUDENTS)],
            nrows=2, ncols=4, figsize=(DECK_WIDTH_IN, 7.6), scale=s, out=path,
            caption=footer("Published expert disagreement D_f and teacher-loss gain with 95% seed-bootstrap CI; no fitted trend. "
                           "CPE gains are the published H1a.2 CPE contrasts on the same runs.")),
        dict(check="F5 points per metric: return points pass the F5 check; each CPE gain is the unique available "
                   "published H1a.2 CPE contrast with the point's question, family and run ids",
             rows={METRIC_SHORT[m]: len(points[m]) for m in metrics}, passed=True, failures=[]))
    return written


# ---------------------------------------------------------------- dispatch


FIGURES: dict[str, Callable[[PublishedResults, Path], list[Path]]] = {
    "F1": final_return_figure,
    "F2": crossing_figures,
    "F3": wall_clock_figure,
    "F6": sweep_figure,
    "F7": lambda results, out: headline_contrast_figure(results, out, "F7"),
    "F8": lambda results, out: headline_contrast_figure(results, out, "F8"),
    "F27": final_cpe_figure,
    "F28": lambda results, out: headline_contrast_figure(results, out, "F28", CPE),
    "F29": lambda results, out: headline_contrast_figure(results, out, "F29", CPE),
    "F4": h1a1_figure,
    "F9": teacher_reference_figure,
    "F5": disagreement_figure,
    "F19": family_matrix_figure,
    "F20": failure_modes_figure,
    "F21": difficulty_rows_figure,
    "F22": am_share_figure,
    "F23": kd_signal_figure,
    "F25": am_effect_figure,
    "T6": auc_table,
    "F24": cost_return_figure,
}


def render(register_id: str, results: PublishedResults, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with figures.scope(results.scope_id):
        return FIGURES[register_id](results, out_dir)
