"""Published file names for the results folder and their 10-27 counterparts.

P1 writes every artifact under `published_name`; `LEGACY_NAMES` feeds the
manifest's `legacy_names`. Names derive from the artifact id, never from
content or time.
"""

from __future__ import annotations

COLLECTION = "2026-10-27-results-collection"
GZIP_ARTIFACTS = frozenset({"diagnostic-histories"})


def published_name(artifact_id: str, media: str, suffix: str | None = None) -> str:
    """`<artifact_id>[-<suffix>].<media>`; gzip CSVs end in `.csv.gz`.

    `suffix` is the per-student figure suffix of `results_curves` (§3.4).
    """
    if media not in ("json", "csv", "png", "svg"):
        raise ValueError(f"unknown media {media!r}")
    stem = artifact_id if suffix is None else f"{artifact_id}-{suffix}"
    if media == "csv" and artifact_id in GZIP_ARTIFACTS:
        return f"{stem}.csv.gz"
    return f"{stem}.{media}"


def _c(*names: str) -> tuple[str, ...]:
    return tuple(f"{COLLECTION}/{name}" for name in names)


# Published CSV/JSON -> the 10-27 file(s) it replaces. Per-student files merge
# into one artifact with a `student` column, so some entries name two files.
LEGACY_NAMES: dict[str, tuple[str, ...]] = {
    "seed-values.csv": _c("seed-values.csv"),
    "summaries.csv": _c("summaries.csv"),
    "row-metrics.csv": _c("row-metrics.csv"),
    "difficulty-matrix.csv": _c("difficulty-matrix.csv"),
    "combination-matrix.csv": _c("combination-matrix.csv"),
    "statistics-settings.json": _c("statistics-settings.json"),
    "contrasts.csv": _c("contrasts.csv", "pairwise-comparisons.csv"),
    "all-pairs.csv": _c("all-pairs-native-return.csv"),
    "fixed-weight-interactions.csv": _c("fixed-weight-interactions.csv"),
    "difficulty-differences.csv": _c("difficulty-differences.csv"),
    "quality-differences.csv": _c("quality-differences.csv"),
    "difficulty-effects.png": _c("difficulty-effects.png"),
    "hypothesis-answers.csv": _c("hypothesis-answers.csv", "hypothesis-answers-cpe.csv"),
    "pending.csv": _c("pending.csv"),
    "curve-rows.csv": _c("gaussian-curve-rows.csv", "trudi-curve-rows.csv"),
    "curves-gaussian.png": _c("gaussian-curves.png"),
    "curves-trudi.png": _c("trudi-curves.png"),
    "curves.csv": _c("gaussian-curves.csv", "trudi-curves.csv"),
    "curve-comparability.json": _c("curve-comparability.json"),
    "auc.csv": _c("gaussian-auc.csv"),
    "auc-summaries.csv": _c("gaussian-auc-summaries.csv"),
    "common-window-auc.csv": _c("gaussian-common-window-auc.csv"),
    "common-window-auc-summaries.csv": _c("gaussian-common-window-auc-summaries.csv"),
    "teacher-reference.csv": _c("teacher-reference.csv"),
    "crossings.csv": _c("sample-efficiency/crossings.csv"),
    "headline-crossings.csv": _c("sample-efficiency/headline-crossings.csv"),
    "group-summaries.csv": _c("sample-efficiency/group-summaries.csv"),
    "compute.csv": _c("compute.csv"),
    "diagnostic-histories.csv.gz": _c("diagnostic-histories.csv.gz"),
    "logged-final-diagnostics.csv": _c("pipeline/readiness/logged-final-diagnostics.csv"),
    "telemetry-sources.csv": _c("telemetry-sources.json"),
    "run-inventory.csv": _c("run-inventory.csv"),
    "historical-critical-results.csv": _c("historical-critical-results.csv"),
    "historical-milestones.csv": _c("historical-milestones.csv"),
    "historical-owner-values.csv": _c("historical-owner-values.csv"),
    "historical-result-tables.csv": _c("historical-result-tables.csv"),
    "historical-run-register.csv": _c("historical-run-register.csv"),
    "selected-experts.csv": _c("selected-experts.csv"),
    "other-results.csv": _c("other-results.csv"),
    "catalogue-map.csv": _c("catalogue-map.csv"),
    "input-proof.csv": _c(
        "reader-proof.json", "curve-reader-proof.json", "trudi-curve-reader-proof.json"
    ),
}
