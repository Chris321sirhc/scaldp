"""Finite key expansion and row checks; no runtime metrics are renamed here.

The later smoke checker can pass its resolved task/config names to ``Context``.
Optional keys describe sparse measurements, not permission for unknown suffixes.
W&B system telemetry is checked separately from application-emitted rows.

Scope: the logging contract; loads the finite manifests in configs/logging and checks key sets against them.
Non-goals: No producer, key, row, manifest or naming changes; emits nothing.
Shapes: Key names and row payloads only.
Dtype/device: No tensors.
RNG: Draws nothing.
Gradients: No graph.
State identity: Manifest names and versions stay as checked in.
Configuration: External config root, then fixed checkout fallback; no package data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from string import Formatter
import yaml

from scaldp.config_logging.resources import config_root

__all__ = [
    "DEFAULTS",
    "DIRECTORY",
    "Context",
    "UniqueLoader",
    "assert_axes",
    "assert_keys",
    "environment_keys",
    "event_rows",
    "expand",
    "keys",
    "lineage",
    "load",
    "unique_mapping",
    "validate_group",
    "validate_manifest",
    "variables",
]


def __getattr__(name):
    # PEP 562 keeps DIRECTORY a Path at access time without resolving at import.
    if name == "DIRECTORY":
        return config_root() / "logging"
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


DEFAULTS = {
    "kl_metric": ("reverse_kl",),
    "actor_term": ("reward", "alpha_logp", "beta_kl"),
    "mask_branch": ("compliant", "violated"),
    "summary": ("min", "max", "mean"),
    "quantile": ("mean", "p50", "p95", "max"),
    "gate_field": (
        "episodes",
        "transitions",
        "return_mean",
        "return_std",
        "episode_length_mean",
        "episode_length_max",
        "terminated_fraction",
        "velocity_tracking_error_mean",
        "velocity_tracking_error_yaw_mean",
        "fall_rate",
    ),
    "eval_extra": (
        "pelvis_height_mean",
        "feet_contact_mean",
        "control_frequency_hz",
        "step_dt",
        "max_episode_steps",
        "teacher_queries",
    ),
    "distance_stat": ("mean", "p50", "p95"),
    "travel_field": (
        "path_length_mean",
        "displacement_mean",
        "straightness_mean",
        "path_efficiency_mean",
        "command_progress_mean",
        "command_progress_efficiency_mean",
        "travel_episodes",
    ),
    "family_field": (
        "distance_mean",
        "distance_p50",
        "distance_p95",
        "distance_max",
        "penalty_mean",
        "projection_delta_mean",
        "raw_fraction_outside_support",
    ),
    "audit_field": (
        "resets",
        "terrain_maximum",
        "row_before_mean",
        "row_after_mean",
        "distance_mean",
        "command_distance_threshold_mean",
        "episode_steps_mean",
        "move_up",
        "move_down",
        "terminated",
        "truncated",
        "replay_consistency",
        # Slopes progress-rule aggregates (2026-10-27); present only on audits
        # whose rows carry the progress quantities.
        "command_progress_efficiency_mean",
        "command_progress_mean",
        "commanded_path_mean",
        "command_progress_efficiency_valid",
    ),
    "kd_field": (
        "loss_weighted",
        "ell_a_active_mean",
        "ell_a_unmasked_mean",
        "valid_fraction",
        "active_fraction",
        "violating_fraction",
        "projection_fraction",
        "grad/actor_norm_preclip",
        "grad/clipped_fraction",
        "dual/log_alpha_step_abs",
        "dual/log_beta_step_abs",
        "dual/alpha_step",
        "dual/beta_step",
    ),
    # H-E70 Gaussian arm: the KL term's own suffixes (ell_a_* have no Gaussian
    # counterpart; grad/* and dual/* are engine-side and shared with kd_field).
    "gaussian_kd_field": (
        "loss_weighted",
        "kl_active_mean",
        "kl_unmasked_mean",
        "valid_fraction",
        "active_fraction",
        "violating_fraction",
        "projection_fraction",
        "grad/actor_norm_preclip",
        "grad/clipped_fraction",
        "dual/log_alpha_step_abs",
        "dual/log_beta_step_abs",
        "dual/alpha_step",
        "dual/beta_step",
    ),
    "collection_field": ("teacher_projection_rate", "teacher_outside_box_rate"),
    "joint_field": (
        "teacher_projection_rate",
        "teacher_outside_box_rate",
        "teacher_abs_ratio_mean",
    ),
    "gradient_field": (
        "total_norm_preclip",
        "total_norm_postclip",
        "clip_coefficient",
        "cancellation_ratio",
        "split_residual_relative",
    ),
    "gradient_term": ("q", "entropy", "kl", "duals", "kd"),
    "layer_term": ("q", "kd"),
    "gradient_stat": (
        "norm_preclip",
        "norm_postclip",
        "share_postclip",
        "cosine_total",
    ),
    "gradient_pair": tuple(
        f"{a}_{b}"
        for i, a in enumerate(("q", "entropy", "kl", "duals", "kd"))
        for b in ("q", "entropy", "kl", "duals", "kd")[i + 1 :]
    ),
}


@dataclass
class Context:
    families: tuple[str, ...] = ()
    joints: tuple[str, ...] = ()
    timesteps: tuple[int, ...] = ()
    actor_parameters: tuple[str, ...] = ()
    env_keys: tuple[
        str, ...
    ] = ()  # extra fanout names, excluding separately required action metrics
    conditions: tuple[str, ...] = ()
    terrain_rows: tuple[int, ...] = ()
    termination_causes: tuple[str, ...] = ()
    valid_families: tuple[str, ...] = ()
    active_families: tuple[str, ...] = ()
    visited_families: tuple[str, ...] = ()
    episode_history: bool = False
    rollout_completions: bool = False
    support_bounded: bool = True
    candidate_routed: bool = True
    guided_kd_enabled: bool = True
    # H-E70: the Gaussian actor has no eta. False removes the L1 eta triple
    # from the required set; no fabricated zeros.
    actor_has_eta: bool = True
    # H-E70: the Gaussian actor always reports its live sigma extrema (the
    # eta analogue). False (every diffusion producer) requires nothing.
    actor_has_sigma: bool = False
    # Empty expansion is legal only when the caller names the absent domain.
    allow_empty: tuple[str, ...] = ()
    overrides: dict = field(default_factory=dict)

    @property
    def bounded_completions(self):
        return self.support_bounded and self.rollout_completions

    def values(self):
        unknown = set(self.overrides) - DEFAULTS.keys()
        if unknown:
            raise ValueError(f"unknown override domains: {sorted(unknown)}")
        for name, domain in self.overrides.items():
            allowed = (
                ("reverse_kl", "forward_kl_surrogate")
                if name == "kl_metric"
                else DEFAULTS[name]
            )
            if not isinstance(domain, (tuple, list)) or any(
                value not in allowed for value in domain
            ):
                raise ValueError(f"unchecked override values: {name}")
        if any(
            type(value) is not bool
            for value in (
                self.episode_history,
                self.rollout_completions,
                self.support_bounded,
                self.candidate_routed,
                self.guided_kd_enabled,
                self.actor_has_eta,
                self.actor_has_sigma,
            )
        ):
            raise ValueError("mode selectors must be booleans")
        if self.rollout_completions and not self.episode_history:
            raise ValueError("rollout completions require episode history")
        for name, domain in (
            ("valid", self.valid_families),
            ("active", self.active_families),
            ("visited", self.visited_families),
        ):
            if not set(domain) <= set(self.families):
                raise ValueError(f"{name} families must be declared")
        if not set(self.active_families) <= set(self.valid_families):
            raise ValueError("active families must be valid")
        values = {
            **DEFAULTS,
            "family": self.families,
            "joint": self.joints,
            "timestep": self.timesteps,
            "actor_parameter": self.actor_parameters,
            "env_key": self.env_keys,
            "condition": self.conditions,
            "terrain_row": self.terrain_rows,
            "termination_cause": self.termination_causes,
            "valid_family": self.valid_families,
            "active_family": self.active_families,
            "visited_family": self.visited_families,
            **self.overrides,
        }
        if set(self.allow_empty) - values.keys():
            raise ValueError("unknown allow_empty domains")
        for name, domain in values.items():
            if not isinstance(domain, (tuple, list)) or any(
                not isinstance(value, (str, int)) or isinstance(value, bool)
                for value in domain
            ):
                raise ValueError(f"invalid finite domain: {name}")
            if len(domain) != len(set(domain)):
                raise ValueError(f"duplicate domain values: {name}")
            if any(
                isinstance(value, str)
                and (not value or any(char in value for char in "{}*"))
                for value in domain
            ):
                raise ValueError(f"unresolved domain values: {name}")
        return values


def variables(template):
    if (
        not isinstance(template, str)
        or not template
        or "*" in template
        or "{{" in template
        or "}}" in template
    ):
        raise ValueError(f"invalid key template: {template!r}")
    try:
        parsed = list(Formatter().parse(template))
    except ValueError as error:
        raise ValueError(f"unresolved key template: {template}") from error
    names = []
    known = set(DEFAULTS) | {
        "family",
        "joint",
        "timestep",
        "actor_parameter",
        "env_key",
        "condition",
        "terrain_row",
        "termination_cause",
        "valid_family",
        "active_family",
        "visited_family",
    }
    for _literal, name, spec, conversion in parsed:
        if name is not None:
            if name not in known or spec or conversion:
                raise ValueError(f"unknown/unresolved variable in {template}")
            if name not in names:
                names.append(name)
    return names


def expand(templates, context):
    if not isinstance(templates, (list, tuple)):
        raise ValueError("key templates must be finite lists/tuples")
    for template in templates:
        variables(template)
    if len(templates) != len(set(templates)):
        raise ValueError("duplicate literal key templates")
    result = set()
    values = context.values()
    for template in templates:
        names = variables(template)
        for name in names:
            if not values[name] and name not in context.allow_empty:
                raise ValueError(f"empty domain {name} requires explicit allow_empty")
        for combination in product(*(values[name] for name in names)):
            key = template.format(**dict(zip(names, combination)))
            if key in result:
                raise ValueError(f"duplicate expanded key: {key}")
            result.add(key)
    return result


class UniqueLoader(yaml.SafeLoader):
    """Reject duplicate YAML mapping entries rather than keep the last one."""


def unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping
)


def validate_group(group, *, conditional=False):
    if not isinstance(group, dict) or set(group) - {"required", "optional", "when"}:
        raise ValueError("invalid metric group schema")
    literals = []
    for kind in ("required", "optional"):
        templates = group.get(kind, [])
        if not isinstance(templates, list):
            raise ValueError("key templates must be lists")
        for template in templates:
            variables(template)
        literals.extend(templates)
    if len(literals) != len(set(literals)):
        raise ValueError("duplicate literal key templates")
    conditions = group.get("when", {})
    if conditional and conditions:
        raise ValueError("nested conditional modes are not supported")
    if not isinstance(conditions, dict) or set(conditions) - {
        "episode_history",
        "rollout_completions",
        "bounded_completions",
        "actor_has_eta",
        "actor_has_sigma",
    }:
        raise ValueError("unknown conditional mode")
    for conditional in conditions.values():
        validate_group(conditional, conditional=True)
        literals.extend(conditional.get("required", []))
        literals.extend(conditional.get("optional", []))
    if len(literals) != len(set(literals)):
        raise ValueError("duplicate literal keys across conditional modes")


def validate_manifest(data):
    allowed = {
        "version",
        "extends",
        "axes",
        "external_telemetry",
        "environment_profiles",
        "environment_conditional_keys",
        "semantics",
        "modes",
        "rows",
        "diagnostics",
        "config_notes",
        "mapping",
        "mapping_default",
        "defaults",
    }
    if not isinstance(data, dict) or set(data) - allowed or data.get("version") != 2:
        raise ValueError("invalid v2 manifest schema")
    if not isinstance(data.get("extends"), list) or not all(
        isinstance(parent, str) for parent in data["extends"]
    ):
        raise ValueError("extends must be a list of manifest names")
    if len(data["extends"]) != len(set(data["extends"])):
        raise ValueError("duplicate parents")
    conditional_environment = data.get("environment_conditional_keys", {})
    if not isinstance(conditional_environment, dict) or set(conditional_environment) - {
        "support_bounded",
        "slopes_progress",
    }:
        raise ValueError("unknown environment support selector")
    for templates in conditional_environment.values():
        validate_group({"required": templates})
    for section in ("rows", "diagnostics"):
        groups = data.get(section, {})
        if not isinstance(groups, dict):
            raise ValueError("rows/diagnostics must be mappings")
        for group in groups.values():
            validate_group(group)
    for section in ("axes", "config_notes"):
        if section in data:
            validate_group({"required": data[section]})
    return data


def load(name):
    return validate_manifest(
        yaml.load(
            (__getattr__("DIRECTORY") / f"{name}.yaml").read_text(), Loader=UniqueLoader
        )
    )


def environment_keys(profile, *, support_bounded=True, slopes_progress=False):
    if type(support_bounded) is not bool:
        raise ValueError("support_bounded must be boolean")
    if type(slopes_progress) is not bool:
        raise ValueError("slopes_progress must be boolean")
    groups = load("l0-common")["environment_profiles"][profile]
    names = tuple(
        f"{namespace}/{term}" for namespace, terms in groups.items() for term in terms
    )
    if support_bounded:
        names += tuple(
            load("l0-common")["environment_conditional_keys"]["support_bounded"]
        )
    if slopes_progress:
        names += tuple(
            load("l0-common")["environment_conditional_keys"]["slopes_progress"]
        )
    return names


def lineage(name, ancestors=()):
    if name in ancestors:
        raise ValueError("cyclic manifest inheritance")
    data = load(name)
    return [
        ancestor
        for parent in data["extends"]
        for ancestor in lineage(parent, (*ancestors, name))
    ] + [data]


def keys(name, row="update", *, context=None, diagnostics=()):
    context = context or Context()
    if len(diagnostics) != len(set(diagnostics)):
        raise ValueError("duplicate diagnostics modes")
    if name.startswith(("l1-", "l2-")) and not context.support_bounded:
        raise ValueError("TruDi requires configured bounded learner support")
    if name in ("l2-candidate-a", "l2-candidate-a-gaussian"):
        if not context.guided_kd_enabled:
            name = "l1-trudi-base"
        elif context.candidate_routed:
            diagnostics = tuple(diagnostics) + (
                () if "routed" in diagnostics else ("routed",)
            )
        else:
            if len(context.families) != 1 or "routed" in diagnostics:
                raise ValueError(
                    "single-expert Candidate mode requires one family and no routed group"
                )
    layers = lineage(name)
    if not any(row in data.get("rows", {}) for data in layers):
        raise ValueError(f"{name}: unknown row {row}")
    supported = {mode for data in layers for mode in data.get("diagnostics", {})}
    if set(diagnostics) - supported:
        raise ValueError(
            f"{name}: unknown diagnostics {sorted(set(diagnostics) - supported)}"
        )
    required, optional = set(), set()
    context.values()  # validate flags/domains even for literal-only event rows
    for data in layers:
        groups = [{"required": data.get("axes", [])}, data.get("rows", {}).get(row, {})]
        if row == "update":
            groups.extend(
                data.get("diagnostics", {}).get(mode, {}) for mode in diagnostics
            )
        for group in groups:
            active = [group] + [
                conditional
                for flag, conditional in group.get("when", {}).items()
                if getattr(context, flag)
            ]
            for selected in active:
                new_required = expand(selected.get("required", ()), context)
                new_optional = expand(selected.get("optional", ()), context)
                if (new_required | new_optional) & (
                    required | optional
                ) or new_required & new_optional:
                    raise ValueError("duplicate expanded key across metric groups")
                required.update(new_required)
                optional.update(new_optional)
    return required, optional


def event_rows(name, modes):
    """Select event shapes without demanding an event on every update."""
    supported = load("l0-common")["modes"]
    unknown = set(modes) - supported.keys()
    if unknown:
        raise ValueError(f"unknown modes: {sorted(unknown)}")
    if len(modes) != len(set(modes)):
        raise ValueError("duplicate modes")
    for group in (
        ("eval_off", "eval_single", "eval_multi"),
        ("video_off", "video_on"),
        ("clips_off", "clips_on", "clips_perturbed"),
        ("diagnostics_off", "diagnostics_on"),
    ):
        if len(set(modes) & set(group)) > 1:
            raise ValueError(f"conflicting modes: {group}")
    rows = {"update"}
    if "video_on" in modes:
        rows.add("video")
    if name != "ppo" and name != "l0-common":
        for mode in ("eval_single", "eval_multi"):
            if mode in modes:
                rows.update((mode, mode.replace("eval_", "eval_zero_")))
        if "clips_on" in modes or "clips_perturbed" in modes:
            rows.update(("clip", "clip_status"))
        if "clips_perturbed" in modes:
            rows.add("clip_perturbed")
    return rows


def assert_keys(actual, name, row="update", *, context=None, diagnostics=()):
    required, optional = keys(name, row, context=context, diagnostics=diagnostics)
    actual = set(actual)
    missing, unexpected = required - actual, actual - required - optional
    if missing or unexpected:
        raise AssertionError(
            f"{name}/{row}: missing={sorted(missing)}; unexpected={sorted(unexpected)}"
        )


def assert_axes(rows, *, iteration, transitions):
    for payload, _step in rows:
        for key, expected in (("iteration", iteration), ("transitions", transitions)):
            if payload.get(key) != expected:
                raise AssertionError(
                    f"row {sorted(payload)}: {key}={payload.get(key)!r}, expected {expected}"
                )
