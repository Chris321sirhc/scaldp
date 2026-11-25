"""analysis-registry/v1: the five required analyses, retained occupancy, and
the two environment profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import RequestError
from . import ENVIRONMENT_PROFILE_SCHEMA, REGISTRY_SCHEMA


@dataclass(frozen=True)
class ArtifactSpec:
    artifact_id: str
    media: str  # "json" | "csv" | "png" | "svg"
    schema_version: str | None
    required: bool
    role: str


@dataclass(frozen=True)
class AnalysisSpec:
    name: str
    version: int
    required_capabilities: tuple[str, ...]
    optional_capabilities: tuple[str, ...]
    environment_profiles: tuple[str, ...]
    parameters: dict[str, Any]  # declared parameters with defaults
    outputs: tuple[ArtifactSpec, ...]
    evidence_role: str


@dataclass(frozen=True)
class EnvironmentProfile:
    profile_id: str
    action_dim: int
    actor_obs_dim: int
    critic_obs_dim: int
    terrain_grid: tuple[int, int] | None
    terrain_families: tuple[str, ...]
    control_dt: float
    observation_contract: str


ENVIRONMENT_PROFILES: dict[str, EnvironmentProfile] = {
    "g1_velocity": EnvironmentProfile(
        profile_id="g1_velocity",
        action_dim=29,
        actor_obs_dim=285,
        critic_obs_dim=300,
        terrain_grid=(10, 20),
        terrain_families=("stairs", "slopes", "rough", "waves"),
        control_dt=0.02,
        observation_contract="privileged_285_300",
    ),
    "ant_flat": EnvironmentProfile(
        profile_id="ant_flat",
        action_dim=8,
        actor_obs_dim=48,
        critic_obs_dim=48,
        terrain_grid=None,
        terrain_families=(),
        control_dt=1 / 60,
        observation_contract="flat_48",
    ),
    # H-E27 Phase D. Dims are the MEASURED contract (build+reset in the image,
    # identical for both Go2 recipes and both modes); the grid and dt are the
    # shared base generator's. One profile for the robot: the recipe axis
    # (upstream vs G1Cmd) changes commands and curriculum, not dims.
    "go2_velocity": EnvironmentProfile(
        profile_id="go2_velocity",
        action_dim=12,
        actor_obs_dim=234,
        critic_obs_dim=261,
        terrain_grid=(10, 20),
        terrain_families=("stairs",),
        control_dt=0.02,
        observation_contract="privileged_234_261",
    ),
    "go2_fwdscan_velocity": EnvironmentProfile(
        profile_id="go2_fwdscan_velocity",
        action_dim=12,
        actor_obs_dim=388,
        critic_obs_dim=415,
        terrain_grid=(10, 20),
        terrain_families=("stairs", "slopes", "rough", "waves"),
        control_dt=0.02,
        observation_contract="proprio47_forward341_priv415",
    ),
    # Composite depth observations require task/camera metadata; the flat dims
    # are intentionally excluded from manifest inference by dimensions alone.
    "go2_depth_velocity": EnvironmentProfile(
        profile_id="go2_depth_velocity",
        action_dim=12,
        actor_obs_dim=47,
        critic_obs_dim=261,
        terrain_grid=(10, 20),
        terrain_families=("stairs", "slopes", "rough", "waves"),
        control_dt=0.02,
        observation_contract="proprio47_depth1x58x87_priv261",
    ),
    # CW-46-03: the schema-2 depth contract — noisy delayed camera actor, clean
    # 1222 critic (261 terms + 961 forward-scan rays), packed 5093 teacher.
    "go2_depth_velocity_v2": EnvironmentProfile(
        profile_id="go2_depth_velocity_v2",
        action_dim=12,
        actor_obs_dim=47,
        critic_obs_dim=1222,
        terrain_grid=(10, 20),
        terrain_families=("stairs", "slopes", "rough", "waves"),
        control_dt=0.02,
        observation_contract="proprio47_depth1x58x87_priv1222_schema2",
    ),
}

# Policy profiles known to the runner. Observed metadata must agree; an
# override may fill a missing value only without contradiction.
POLICY_PROFILES: tuple[str, ...] = (
    "canonical_reverse_base",
    "forward_trajectory_kl_base",
    "action_matching_student",
    "ppo_reference",
    # H-E70 Gaussian student arm; managed depth grids stamp it (EF6b).
    "gaussian_reverse_base",
)


def _spec(
    name: str,
    *,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
    parameters: dict[str, Any] | None = None,
    outputs: tuple[ArtifactSpec, ...] = (),
    role: str = "descriptive",
    profiles: tuple[str, ...] = ("g1_velocity", "ant_flat"),
) -> AnalysisSpec:
    return AnalysisSpec(
        name=name,
        version=1,
        required_capabilities=required,
        optional_capabilities=optional,
        environment_profiles=profiles,
        parameters={} if parameters is None else parameters,
        outputs=outputs,
        evidence_role=role,
    )


# The final suite's declared λ per guided arm (docs/reference/go2-depth-mixed-recipes.md);
# the thesis result analyses show a missing λ as "selection pending".
FINAL_LAMBDAS = {"kd": [0.005, 0.01, 0.02], "am": [0.1, 1.0, 10.0]}

REGISTRY: dict[str, AnalysisSpec] = {
    entry.name: entry
    for entry in (
        _spec(
            "reward_composition",
            required=(
                "reward_terms_weighted",
                "term_units",
                "term_sign",
                "time_normalization",
            ),
            optional=("episode_scope",),
            parameters={
                "milestones": None,  # null -> terminal recorded step only
                "milestone_policy": "recorded_step_at_or_after",
                "normalization": "per_step",  # declared time normalization
                "share_mode": "absolute_gross",
            },
            outputs=(
                ArtifactSpec(
                    "reward-terms", "json", "analysis-metrics/v1", True, "descriptive"
                ),
                ArtifactSpec("reward-terms", "csv", None, False, "descriptive"),
                ArtifactSpec("reward-panels", "png", None, False, "descriptive"),
            ),
        ),
        _spec(
            "term_sizes",
            required=("training_scalar_history", "term_identity"),
            optional=("exact_term_logging",),
            parameters={
                "milestones": None,
                "milestone_policy": "recorded_step_at_or_after",
                "smoothing": 9,
                "keys": None,  # null -> declared default key set
            },
            outputs=(
                ArtifactSpec(
                    "term-sizes", "json", "analysis-metrics/v1", True, "diagnostic"
                ),
                ArtifactSpec("term-sizes", "csv", None, False, "diagnostic"),
                ArtifactSpec("term-curves", "png", None, False, "diagnostic"),
            ),
        ),
        _spec(
            "eval_curves",
            required=("eval_adapter", "axis_transitions", "named_condition"),
            optional=("episodes_detail",),
            parameters={
                "condition": "play_headline",
                "milestone_policy": "recorded_step_at_or_after",
            },
            outputs=(
                ArtifactSpec(
                    "eval-curves", "json", "analysis-metrics/v1", True, "evaluation"
                ),
                ArtifactSpec("eval-curves", "png", None, True, "evaluation"),
                ArtifactSpec("final-distribution", "png", None, False, "evaluation"),
            ),
        ),
        _spec(
            "run_comparison",
            required=("at_least_two_runs", "one_environment", "common_metric_units"),
            optional=("labels",),
            parameters={
                "condition": "play_headline",
                "metric": "return_mean",
                "protocol": None,
                "unit_policy": "refuse_mismatch",
            },
            outputs=(
                ArtifactSpec(
                    "run-comparison", "json", "analysis-metrics/v1", True, "exploratory"
                ),
                ArtifactSpec("run-comparison", "png", None, True, "exploratory"),
            ),
            role="exploratory",
        ),
        _spec(
            "action_distributions",
            required=("typed_action_asset",),
            optional=("raw_samples", "episode_details"),
            parameters={
                "stage": "post_clip",
                "joints": None,  # null -> all observed joints
                "milestone_policy": "recorded_step_at_or_after",
            },
            outputs=(
                ArtifactSpec(
                    "action-distributions",
                    "json",
                    "analysis-metrics/v1",
                    True,
                    "mechanism",
                ),
                ArtifactSpec("action-distributions", "csv", None, False, "mechanism"),
                ArtifactSpec("action-violins", "png", None, False, "mechanism"),
            ),
            role="mechanism_diagnostic",
            profiles=("g1_velocity", "ant_flat", "go2_depth_velocity_v2"),
        ),
        _spec(
            "g1_monitor_occupancy",
            required=("monitor_current_record",),
            outputs=(
                ArtifactSpec(
                    "monitor-occupancy",
                    "json",
                    "analysis-metrics/v1",
                    True,
                    "monitoring",
                ),
                ArtifactSpec("monitor-occupancy", "png", None, False, "monitoring"),
            ),
            role="monitoring_only",
            profiles=("g1_velocity",),
        ),
        _spec(
            "shared_metrics",
            required=("eval_adapter", "canonical_metric_vocabulary"),
            optional=("stratified_rows",),
            parameters={},
            outputs=(
                ArtifactSpec(
                    "shared-metrics", "json", "analysis-metrics/v1", True, "exploratory"
                ),
                ArtifactSpec("shared-metrics", "csv", None, False, "exploratory"),
                ArtifactSpec("shared-metrics-final", "png", None, True, "exploratory"),
                ArtifactSpec(
                    "shared-metrics-curves", "png", None, False, "exploratory"
                ),
            ),
            role="exploratory",
            profiles=(
                "g1_velocity",
                "ant_flat",
                "go2_velocity",
                "go2_depth_velocity",
                "go2_depth_velocity_v2",
            ),
        ),
        _spec(
            "managed_grid_tables",
            required=("managed_grid_source", "verified_attempts"),
            parameters={},
            outputs=(
                ArtifactSpec(
                    "managed-grid-rows",
                    "json",
                    "analysis-metrics/v1",
                    True,
                    "evaluation",
                ),
                ArtifactSpec("managed-grid-rows", "csv", None, True, "evaluation"),
                ArtifactSpec(
                    "managed-grid-aggregate",
                    "json",
                    "analysis-metrics/v1",
                    True,
                    "evaluation",
                ),
                ArtifactSpec(
                    "managed-grid-aggregate", "csv", None, True, "evaluation"
                ),
            ),
            role="evaluation",
            profiles=("go2_velocity", "go2_depth_velocity", "go2_depth_velocity_v2"),
        ),
        _spec(
            "ppo_training_curves",
            required=("series_source", "axis_step"),
            parameters={},
            outputs=(
                ArtifactSpec(
                    "ppo-training-curves",
                    "json",
                    "analysis-metrics/v1",
                    True,
                    "diagnostic",
                ),
                ArtifactSpec("ppo-training-curves", "png", None, True, "diagnostic"),
            ),
            role="diagnostic",
            profiles=("g1_velocity", "ant_flat", "go2_velocity"),
        ),
        # H-E148 result figures over verified grids (thesis_results.py).
        *(
            _spec(
                name,
                required=("managed_grid_source", "verified_attempts", "thesis_cell"),
                parameters=parameters,
                outputs=(
                    ArtifactSpec(table, "json", "analysis-metrics/v1", True, "evaluation"),
                    ArtifactSpec(table, "csv", None, True, "evaluation"),
                    *(
                        spec
                        for figure in figures_
                        for spec in (
                            ArtifactSpec(figure, "png", None, False, "evaluation"),
                            ArtifactSpec(figure, "svg", None, False, "evaluation"),
                        )
                    ),
                ),
                role="evaluation",
                profiles=("go2_depth_velocity", "go2_depth_velocity_v2"),
            )
            for name, table, figures_, parameters in (
                ("final_return_intervals", "final-returns", ("final-returns",), {"lambdas": FINAL_LAMBDAS}),
                ("sweep_curves", "lambda-sweep", ("lambda-sweep",), {"lambdas": FINAL_LAMBDAS}),
                ("arm_contrasts", "arm-contrasts", ("contrast-h1b", "contrast-h2"), {"lambdas": FINAL_LAMBDAS}),
                (
                    "threshold_crossings",
                    "crossings",
                    ("crossings",),
                    {"reference_file": None, "fractions": [0.7, 0.8, 0.9], "headline_fraction": 0.8},
                ),
            )
        ),
        # H-E148 renderings: raster contact sheets, PNG only (an SVG of raster
        # frames adds no resolution).
        _spec(
            "rendering_stills",
            required=("clip_stills_source",),
            parameters={"crop_top_px": 0},
            outputs=(
                ArtifactSpec("stills", "json", "analysis-metrics/v1", True, "descriptive"),
                ArtifactSpec("stills", "csv", None, True, "descriptive"),
                ArtifactSpec("stills-pair", "png", None, False, "descriptive"),
                ArtifactSpec("stills-progress", "png", None, False, "descriptive"),
                ArtifactSpec("stills-perturbed", "png", None, False, "descriptive"),
            ),
            profiles=("go2_depth_velocity", "go2_depth_velocity_v2"),
        ),
        # H-E148 thesis figures. Each figure is a PNG plus its salted SVG twin
        # (decision 2026-10-21 Q1); runs carry a thesis_cell in the manifest.
        *(
            _spec(
                name,
                required=required,
                parameters=parameters,
                outputs=(
                    ArtifactSpec(artifact, "json", "analysis-metrics/v1", True, role),
                    ArtifactSpec(artifact, "csv", None, True, role),
                    ArtifactSpec(figure, "png", None, True, role),
                    ArtifactSpec(figure, "svg", None, False, role),
                ),
                role=role,
                profiles=("go2_depth_velocity", "go2_depth_velocity_v2"),
            )
            for name, required, parameters, artifact, figure, role in (
                (
                    "managed_grid_curves",
                    ("managed_grid_source", "verified_attempts", "thesis_cell"),
                    {"condition": "mixed"},
                    "grid-curves",
                    "grid-curves",
                    "evaluation_context",
                ),
                (
                    "training_diagnostics",
                    ("series_source", "axis_transitions", "thesis_cell"),
                    {"milestone_every": 15_000_000, "smoothing": 9},
                    "training-diagnostics",
                    "training-diagnostics",
                    "diagnostic",
                ),
                (
                    "reward_terms_logged",
                    ("series_source", "axis_transitions", "thesis_cell"),
                    {"milestone_every": 15_000_000, "smoothing": 9},
                    "reward-terms-logged",
                    "reward-terms-logged",
                    "diagnostic",
                ),
                (
                    "wall_clock",
                    ("series_source", "perf_timers", "thesis_cell"),
                    {"milestone_every": 15_000_000},
                    "wall-clock",
                    "wall-clock",
                    "cost",
                ),
            )
        ),
    )
}

# H-R2 results pipeline: the run-table analyses live in their own spec table.
from .registry_results import results_specs  # noqa: E402

REGISTRY.update((spec.name, spec) for spec in results_specs(AnalysisSpec, ArtifactSpec))

RETAINED_NOT_REQUIRED = ("g1_monitor_occupancy",)


def get_spec(name: str) -> AnalysisSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        raise RequestError(
            f"unknown analysis {name!r}; known: {', '.join(sorted(REGISTRY))}"
        ) from None


def validate_parameters(name: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Merge declared defaults with the request parameters; reject unknown
    parameter names. Returns the effective parameter mapping."""
    spec = get_spec(name)
    unknown = sorted(set(parameters) - set(spec.parameters))
    if unknown:
        raise RequestError(f"unknown parameters for {name}: {', '.join(unknown)}")
    effective = dict(spec.parameters)
    effective.update(parameters)
    return effective


def registry_record() -> dict[str, Any]:
    """The analysis-registry/v1 record used by --list-analyses and the bundle."""
    return {
        "schema_version": REGISTRY_SCHEMA,
        "analyses": [
            {
                "name": spec.name,
                "version": spec.version,
                "required_capabilities": list(spec.required_capabilities),
                "optional_capabilities": list(spec.optional_capabilities),
                "environment_profiles": list(spec.environment_profiles),
                "parameters": dict(spec.parameters),
                "outputs": [
                    {
                        "artifact_id": out.artifact_id,
                        "media": out.media,
                        "schema_version": out.schema_version,
                        "required": out.required,
                        "role": out.role,
                    }
                    for out in spec.outputs
                ],
                "evidence_role": spec.evidence_role,
            }
            for spec in REGISTRY.values()
        ],
    }


def environment_profile(profile_id: str) -> EnvironmentProfile:
    try:
        return ENVIRONMENT_PROFILES[profile_id]
    except KeyError:
        raise RequestError(
            f"unknown environment profile {profile_id!r}; known: {', '.join(sorted(ENVIRONMENT_PROFILES))}"
        ) from None
