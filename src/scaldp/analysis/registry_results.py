"""The `results_*` spec table (H-R2 plan §3.4), merged into REGISTRY by registry.py.

Every spec reads the scoped run table (capability "run_table"); parameters
never carry terrain, λ or seed lists, which come from the scope and the table.
Each analysis dispatches lazily to one module, `RESULTS_MODULES[name]`; a
declared name whose module is missing raises "declared, not implemented".
"""

from __future__ import annotations

from typing import Any

# The selection path (registry, request, runner) imports this module, never
# the results/ package, so these constants live here; results.schema re-exports them.
RUN_TABLE_CAPABILITY = "run_table"
RUN_TABLE_KEY = "__run_table__"  # ctx.prepared[RUN_TABLE_KEY] holds the ScopedTable
NATIVE_RETURN = "task_return_v1"  # logging-authority keys (docs/reference/logging-authority.md)
CPE = "travel_v1/command_progress_efficiency"
RESULTS_PROFILES = ("go2_depth_velocity", "go2_depth_velocity_v2")
METRICS = "analysis-metrics/v1"
TWO_METRICS = [NATIVE_RETURN, CPE]
HISTORICAL = (
    "historical-critical-results",
    "historical-milestones",
    "historical-owner-values",
    "historical-result-tables",
    "historical-run-register",
)

# Analysis name -> the one module that implements it (analyses/<module>.py), in suite order.
RESULTS_MODULES: dict[str, str] = {
    name: name
    for name in (
        "results_final_rows",
        "results_matrix_views",
        "results_contrasts",
        "results_verdicts",
        "results_curves",
        "results_teacher_reference",
        "results_threshold_crossings",
        "results_lambda_selection",
        "results_clip_selection",
        "results_telemetry",
        "results_inventory",
    )
}

# registry.py imports this module to merge the specs and passes its spec
# classes in, so this module never imports registry (no import cycle).


def _table(artifact: Any, artifact_id: str, role: str, *, csv: bool = True) -> tuple[Any, ...]:
    # Every table is JSON (analysis-metrics/v1) plus CSV, both required;
    # JSON-only tables (settings, comparability) set csv=False.
    json_spec = artifact(artifact_id, "json", METRICS, True, role)
    return (json_spec, artifact(artifact_id, "csv", None, True, role)) if csv else (json_spec,)


def _figure(artifact: Any, artifact_id: str, role: str) -> tuple[Any, ...]:
    return (
        artifact(artifact_id, "png", None, False, role),
        artifact(artifact_id, "svg", None, False, role),
    )


def _spec(analysis: Any, name: str, parameters: dict[str, Any], outputs: tuple[Any, ...], role: str) -> Any:
    return analysis(
        name=name,
        version=1,
        required_capabilities=(RUN_TABLE_CAPABILITY,),
        optional_capabilities=(),
        environment_profiles=RESULTS_PROFILES,
        parameters=parameters,
        outputs=outputs,
        evidence_role=role,
    )


def results_specs(analysis_spec: Any, artifact_spec: Any) -> tuple[Any, ...]:
    """The eleven specs in RESULTS_MODULES order, built from registry's
    AnalysisSpec and ArtifactSpec classes."""

    def spec(*args: Any) -> Any:
        return _spec(analysis_spec, *args)

    def table(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return _table(artifact_spec, *args, **kwargs)

    def tables(role: str, *ids: str) -> tuple[Any, ...]:
        return tuple(item for artifact_id in ids for item in table(artifact_id, role))

    def figure(*args: Any) -> tuple[Any, ...]:
        return _figure(artifact_spec, *args)

    return (
        spec(
            "results_final_rows",
            {"metrics": None},
            tables("evaluation", "seed-values", "summaries", "row-metrics", "difficulty-matrix", "combination-matrix")
            + table("statistics-settings", "evaluation", csv=False),
            "evaluation",
        ),
        spec(
            "results_matrix_views",
            {"metrics": TWO_METRICS},
            tables("evaluation", "matrix-cells", "sweep-tables", "agreement", "kd-vs-base"),
            "evaluation",
        ),
        spec(
            "results_contrasts",
            {"contrasts_file": "configs/results/contrasts.yaml", "quality_metrics": None},
            tables(
                "exploratory",
                "contrasts",
                "all-pairs",
                "all-pairs-cpe",
                "fixed-weight-interactions",
                "fixed-weight-interactions-cpe",
                "difficulty-differences",
                "quality-differences",
            )
            + figure("difficulty-effects", "exploratory"),
            "exploratory",
        ),
        spec(
            "results_verdicts",
            {"hypotheses_file": "configs/results/hypotheses.yaml", "status_file": "configs/results/status.yaml", "selection_file": "configs/results/selection.yaml",
             "disagreement_file": "configs/results/disagreement.yaml", "hub_root": None},
            tables("evaluation", "hypothesis-answers", "pending", "headline-contrasts", "h1a2-points"),
            "evaluation",
        ),
        spec(
            "results_curves",
            {"metric": NATIVE_RETURN},
            tables("evaluation", "curve-rows", "curves")
            + table("curve-comparability", "evaluation", csv=False)
            + tables("evaluation", "auc", "auc-summaries", "common-window-auc", "common-window-auc-summaries")
            # One figure per student: artifact id `curves-<student>`, run_id None.
            + figure("curves-trudi", "evaluation")
            + figure("curves-gaussian", "evaluation"),
            "evaluation",
        ),
        spec(
            "results_teacher_reference",
            {"metrics": TWO_METRICS},
            tables("evaluation_context", "teacher-reference"),
            "evaluation_context",
        ),
        spec(
            "results_threshold_crossings",
            {"fractions": [0.7, 0.8, 0.9], "headline_fraction": 0.8},
            tables("evaluation", "crossings", "headline-crossings", "group-summaries"),
            "evaluation",
        ),
        spec(
            "results_lambda_selection",
            {"metrics": TWO_METRICS, "selection_file": "configs/results/selection.yaml"},
            tables("evaluation", "lambda-selection"),
            "evaluation",
        ),
        spec(
            "results_clip_selection",
            # Hub-relative; resolved against the publish CLI's --hub-root.
            {"clips_dir": "planning/reports/2026-10-28-variant-clips"},
            tables("descriptive", "clip-selection"),
            "descriptive",
        ),
        spec(
            "results_telemetry",
            {"keys": None},
            tables(
                "diagnostic",
                "compute",
                "diagnostic-histories",
                "training-series",
                "logged-final-diagnostics",
                "telemetry-sources",
            ),
            "diagnostic",
        ),
        spec(
            "results_inventory",
            {"owner_root": "docs"},
            tables(
                "descriptive",
                "run-inventory",
                *HISTORICAL,
                "selected-experts",
                "other-results",
                "owner-results",
                "catalogue-map",
                "input-proof",
            ),
            "descriptive",
        ),
    )
