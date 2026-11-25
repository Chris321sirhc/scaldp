"""Results-pipeline contracts (H-R2 F0): run-table v2 columns, scope, declared inputs.

Every name here is binding for the `results_*` packages (hub plan
`planning/plans/2026-10-30-results-pipeline-plan.md` §3). A change is a
controller-approved change request against F0, never a local edit.

Imports stay pandas-free so the registry and the renderer can read the
constants without the analysis extra.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# §3.1 Run table v2
# ---------------------------------------------------------------------------

RUN_TABLE_SCHEMA = "run-table/v2"
RUN_TABLE_V1 = "run-table/v1"
RUN_COLUMNS_ADDED = ("cohort", "train_terrain", "inputs_ablation", "spawn_regime")
# RUN_COLUMNS also retains manifest label, thesis_cell.cell as cell, and gpu.
# Manifest display metadata: label/cell are non-null str on analysed cohorts;
# context cohorts may omit them. gpu is str | None on every cohort.
EVAL_COLUMNS_ADDED = ("correction",)
# RUN_COLUMNS_V2, EVAL_COLUMNS_V2 and HISTORY_COLUMNS_V2 resolve lazily
# (module __getattr__ below): the registry imports this module, and
# run_table imports the analyses package, which imports the registry.

NOT_RECORDED = "not-recorded"  # pointer rows only
DEFAULT_SPAWN_REGIME = "default"  # pinned mjlab task reset, no spawn rule
POINTER_COHORT = "historical-pointer"
# Non-null str on every run row; build_run_table raises on a null (F1).
NON_NULL_RUN_COLUMNS = ("cohort", "train_terrain", "inputs_ablation", "spawn_regime")
# Non-null on analysed-cohort rows only; context cohorts may leave them null.
ANALYSED_NON_NULL_COLUMNS = ("student", "arm", "lambda")
GROUP_KEYS = ("cohort", "student", "arm", "lambda", "inputs_ablation", "spawn_regime")

# The one correction the full scope requires today (eval/checkpoint_grid.py:292).
WAVES_SURFACE_LIFT = "waves_surface_lift_v1"

# Runner request mode (§3.3) and the default metric keys. Defined in
# registry_results, which the selection path imports without this package.
from ..registry_results import CPE, NATIVE_RETURN, RUN_TABLE_CAPABILITY, RUN_TABLE_KEY  # noqa: E402

RESULTS_PREFIX = "results_"

# ---------------------------------------------------------------------------
# §3.4 artifact columns without a 10-27 counterpart; scope_id first.
# ---------------------------------------------------------------------------

SCOPE_COLUMN = "scope_id"
ARTIFACT_COLUMNS: dict[str, tuple[str, ...]] = {
    "headline-contrasts": (
        "scope_id", "question", "condition", "comparison", "metric", "estimate",
        "ci95_low", "ci95_high", "a_run_ids", "b_run_ids", "status",
    ),
    "h1a2-points": (
        "scope_id", "question", "student", "family", "disagreement", "estimate",
        "ci95_low", "ci95_high", "a_run_ids", "b_run_ids", "panel_id", "panel_fingerprint",
    ),
    "matrix-cells": (
        "scope_id", "student", "arm", "lambda", "condition", "metric", "seed0", "seed1",
        "seed2", "iqm", "ci95_low", "ci95_high", "delta_vs_zero", "teacher_value", "unit",
    ),
    "sweep-tables": (
        "scope_id", "student", "arm", "condition", "metric", "lambda", "iqm", "ci95_low",
        "ci95_high", "delta_vs_zero",
    ),
    "agreement": (
        "scope_id", "view", "student", "arm", "lambda", "condition", "nr_delta", "cpe_delta",
        "nr_move", "cpe_move", "agreement_label", "agreement_class",
    ),
    "kd-vs-base": (
        "scope_id", "student", "lambda", "condition", "metric", "estimate", "ci95_low",
        "ci95_high", "interval_class",
    ),
    "lambda-selection": (
        "scope_id", "student", "arm", "condition", "metric", "lambda", "iqm", "ci95_low",
        "ci95_high", "best_lambda", "selected_lambda", "reason", "status",
        "headline_lambda", "headline_reason", "headline_as_of",
    ),
    "clip-selection": (
        "scope_id", "student", "arm", "run_id", "lambda", "seed", "transitions",
        "task_return_v1", "cpe", "task_return_v1_rank", "cpe_rank", "rank_sum", "clip_path",
        "clip_sha256",
    ),
    "pending": (
        "scope_id", "status_id", "question", "result", "dependency", "blocks", "status",
        "outstanding", "jobs", "lambda_only", "as_of", "attributed_to", "source",
    ),
    "input-proof": (
        "scope_id", "run_id", "transitions", "condition", "terrain_row", "checkpoint_sha256",
        "summary_sha256", "source", "correction", "condition_fingerprint", "admission",
        "reason",
    ),
    "telemetry-sources": ("scope_id", "run_id", "source_path", "source_sha256", "lines"),
    "logged-final-diagnostics": (
        "scope_id", "run_id", "group", "seed", "transitions", "raw_key", "value", "source", "source_line",
    ),
    "training-series": (
        "scope_id", "run_id", "student", "arm", "lambda", "seed", "key", "transitions", "value",
    ),
}
ADMISSIONS = ("admitted", "refused", "superseded", "uncorrected_dropped")
AGREEMENT_VIEWS = ("sign", "spread")
MOVES = ("up", "down", "flat")  # exact Δ = 0 is "down" (parity with the 10-28 brief)

# ---------------------------------------------------------------------------
# §3.2 Scope (loader and filter: results/scope.py, package F2)
# ---------------------------------------------------------------------------

SCOPE_SCHEMA = "results-scope/v1"


class ScopeError(ValueError):
    """A scope file or a scoped table that cannot be used as declared."""


@dataclass(frozen=True)
class Scope:
    scope_id: str
    label: str
    cohorts: tuple[str, ...]  # analysed (student) cohorts
    context_cohorts: tuple[str, ...]  # kept, never pooled with students
    train_terrains: tuple[str, ...]
    conditions: tuple[str, ...]  # display order
    condition_labels: dict[str, str]
    headline_condition: str
    students: tuple[str, ...]
    arms: tuple[str, ...]
    inputs_ablations: tuple[str, ...]
    spawn_regimes: tuple[str, ...]
    rows: tuple[int, ...]
    required_corrections: dict[str, str]  # condition -> spawn-rule id
    sha256: str  # of the YAML file
    legacy_checks: dict[str, Any] = field(default_factory=dict)
    clips_dir: str | None = None

    def label_of(self, condition: str) -> str:
        return self.condition_labels.get(condition, condition)


_SCOPE_LISTS = (
    "cohorts", "context_cohorts", "train_terrains", "conditions", "students", "arms",
    "inputs_ablations", "spawn_regimes", "rows",
)
_SCOPE_KEYS = frozenset(
    ("schema_version", "scope_id", "label", "condition_labels", "headline_condition",
     "required_corrections", *_SCOPE_LISTS)
)


def parse_scope(data: Mapping[str, Any], sha256: str) -> Scope:
    """Strict `results-scope/v1` parse: unknown or missing keys, nulls, and
    references to undeclared conditions all raise ScopeError."""
    if not isinstance(data, Mapping):
        raise ScopeError("scope file must hold a mapping")
    _strict_keys(data, _SCOPE_KEYS | {"legacy_checks", "clips_dir"}, _SCOPE_KEYS, "scope", ScopeError)
    if "clips_dir" in data and (not isinstance(data["clips_dir"], str) or not data["clips_dir"]):
        raise ScopeError("scope clips_dir must be a non-empty string")
    if not isinstance(data.get("legacy_checks", {}), dict):
        raise ScopeError("scope legacy_checks must be a mapping")
    if data["schema_version"] != SCOPE_SCHEMA:
        raise ScopeError(f"scope schema_version {data['schema_version']!r}, expected {SCOPE_SCHEMA!r}")
    lists: dict[str, tuple[Any, ...]] = {}
    for key in _SCOPE_LISTS:
        value = data[key]
        if not isinstance(value, list) or not value and key != "context_cohorts":
            raise ScopeError(f"scope {key!r} must be a non-empty list")
        if any(item is None for item in value):
            raise ScopeError(f"scope {key!r} holds a null; group keys are non-null strings")
        kind = int if key == "rows" else str
        if not all(isinstance(item, kind) and not isinstance(item, bool) for item in value):
            raise ScopeError(f"scope {key!r} must hold {kind.__name__} values")
        if len(set(value)) != len(value):
            raise ScopeError(f"scope {key!r} repeats a value")
        lists[key] = tuple(value)
    for key in ("scope_id", "label", "headline_condition"):
        if not isinstance(data[key], str) or not data[key]:
            raise ScopeError(f"scope {key!r} must be a non-empty string")
    labels = _str_map(data["condition_labels"], "condition_labels")
    corrections = _str_map(data["required_corrections"], "required_corrections")
    conditions = set(lists["conditions"])
    if data["headline_condition"] not in conditions:
        raise ScopeError(f"headline_condition {data['headline_condition']!r} is not in conditions")
    for key, mapping in (("condition_labels", labels), ("required_corrections", corrections)):
        stray = sorted(set(mapping) - conditions)
        if stray:
            raise ScopeError(f"{key} names conditions outside the scope: {stray}")
    return Scope(
        scope_id=data["scope_id"],
        label=data["label"],
        condition_labels=labels,
        headline_condition=data["headline_condition"],
        required_corrections=corrections,
        sha256=sha256,
        legacy_checks=dict(data.get("legacy_checks", {})),
        clips_dir=data.get("clips_dir"),
        **lists,
    )


def _str_map(value: Any, key: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in value.items()
    ):
        raise ScopeError(f"scope {key!r} must map strings to non-empty strings")
    return dict(value)


def _strict_keys(data: Mapping[str, Any], allowed, required, where: str, error=ValueError) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise error(f"{where}: unknown keys {unknown}")
    missing = sorted(set(required) - set(data))
    if missing:
        raise error(f"{where}: missing keys {missing}")


def read_yaml(path: Path) -> Any:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# §3.4 Declared inputs: contrasts.yaml (A3), hypotheses.yaml and status.yaml (A4)
# ---------------------------------------------------------------------------

CONTRASTS_SCHEMA = "results-contrasts/v1"
HYPOTHESES_SCHEMA = "results-hypotheses/v1"
STATUS_SCHEMA = "results-status/v1"
DISAGREEMENT_SCHEMA = "results-disagreement/v1"
PAIRINGS = ("within_student", "across_students")
VERDICT_WHEN = ("all_above_zero", "all_below_zero", "none_clear_zero", "otherwise")


class DeclaredInputError(ValueError):
    """A declared results YAML file that does not follow its schema."""


@dataclass(frozen=True)
class ContrastSide:
    arm: str
    student: str | None = None  # within_student families take the block's student
    lambdas: tuple[float, ...] | None = None  # None = every λ of the arm in the table


@dataclass(frozen=True)
class ContrastFamily:
    family_id: str  # == C/contrasts.csv `hypothesis`
    label: str
    pairing: str
    a: ContrastSide
    b: ContrastSide
    students: tuple[str, ...] = ()  # within_student only, block order


@dataclass(frozen=True)
class ContrastBook:
    interpretation: str
    families: tuple[ContrastFamily, ...]


def comparison_label(student_a: str, arm_a: str, lambda_a: float, student_b: str, arm_b: str, lambda_b: float) -> str:
    """`C/contrasts.csv` `comparison` (summarize.py:120): "trudi/kd/0.005 minus trudi/zero/0"."""
    return f"{student_a}/{arm_a}/{lambda_a:g} minus {student_b}/{arm_b}/{lambda_b:g}"


def parse_contrasts(data: Mapping[str, Any]) -> ContrastBook:
    _strict_keys(data, ("schema_version", "interpretation", "families"),
                 ("schema_version", "interpretation", "families"), "contrasts", DeclaredInputError)
    _schema(data, CONTRASTS_SCHEMA)
    families = []
    for index, raw in enumerate(_list(data["families"], "families")):
        where = f"contrasts families[{index}]"
        _strict_keys(raw, ("id", "label", "pairing", "students", "a", "b"),
                     ("id", "label", "pairing", "a", "b"), where, DeclaredInputError)
        pairing = raw["pairing"]
        if pairing not in PAIRINGS:
            raise DeclaredInputError(f"{where}: pairing {pairing!r} not in {PAIRINGS}")
        students = tuple(raw.get("students") or ())
        sides = [_side(raw[key], f"{where}.{key}") for key in ("a", "b")]
        if pairing == "within_student":
            if not students or any(side.student for side in sides):
                raise DeclaredInputError(f"{where}: within_student needs `students` and no side student")
        elif students or not all(side.student for side in sides):
            raise DeclaredInputError(f"{where}: across_students needs a student on each side and no `students`")
        families.append(ContrastFamily(raw["id"], raw["label"], pairing, sides[0], sides[1], students))
    ids = [family.family_id for family in families]
    if len(set(ids)) != len(ids):
        raise DeclaredInputError("contrasts: family ids repeat")
    return ContrastBook(str(data["interpretation"]), tuple(families))


def _side(raw: Any, where: str) -> ContrastSide:
    _strict_keys(raw, ("arm", "student", "lambdas"), ("arm",), where, DeclaredInputError)
    lambdas = raw.get("lambdas")
    if lambdas is not None:
        lambdas = tuple(float(value) for value in _list(lambdas, where + ".lambdas"))
    return ContrastSide(raw["arm"], raw.get("student"), lambdas)


@dataclass(frozen=True)
class Hypothesis:
    hypothesis_id: str
    wording: str
    test: str
    family: str | None


@dataclass(frozen=True)
class VerdictClass:
    class_id: str
    when: str
    display: str
    legend: str


@dataclass(frozen=True)
class Question:
    question: str
    contrast: str
    family: str | None = None
    student: str | None = None
    metrics: tuple[str, ...] = ()
    computed: str | None = None
    status: str | None = None  # status.yaml entry id: not answerable while it is open
    declared: bool = False  # answer copied verbatim from `fields`, never derived
    fields: dict[str, str] | None = None  # declared rows: the C/hypothesis-answers columns


@dataclass(frozen=True)
class AgreementClass:
    nr: str  # up | down | flat | any
    cpe: str
    label: str
    agreement_class: str


@dataclass(frozen=True)
class HypothesisBook:
    wording_source: str
    hypotheses: tuple[Hypothesis, ...]
    interval: tuple[str, str]
    classes: tuple[VerdictClass, ...]  # first match wins
    not_answerable: dict[str, str]  # display, legend
    not_in_scope: dict[str, str]
    questions: tuple[Question, ...]
    agreement_classes: tuple[AgreementClass, ...]

    def agreement(self, nr_move: str, cpe_move: str) -> AgreementClass:
        for item in self.agreement_classes:
            if item.nr in (nr_move, "any") and item.cpe in (cpe_move, "any"):
                return item
        raise DeclaredInputError(f"no agreement class for ({nr_move}, {cpe_move})")


_DECLARED_ANSWER_FIELDS = ("conditions", "direction", "effect_range", "interval_summary", "verdict", "evidence")


def parse_hypotheses(data: Mapping[str, Any]) -> HypothesisBook:
    keys = ("schema_version", "wording_source", "hypotheses", "verdict_rule", "questions", "agreement_classes")
    # `grid` (H-R13) belongs to the tiered page; reporting.results.sections.tiers parses it.
    _strict_keys(data, (*keys, "grid"), keys, "hypotheses", DeclaredInputError)
    _schema(data, HYPOTHESES_SCHEMA)
    hypotheses = []
    for raw in _list(data["hypotheses"], "hypotheses"):
        _strict_keys(raw, ("id", "wording", "test", "family"), ("id", "wording", "test", "family"),
                     "hypotheses entry", DeclaredInputError)
        hypotheses.append(Hypothesis(raw["id"], raw["wording"], raw["test"], raw["family"]))
    rule = data["verdict_rule"]
    _strict_keys(rule, ("interval", "classes", "not_answerable", "not_in_scope"),
                 ("interval", "classes", "not_answerable", "not_in_scope"), "verdict_rule", DeclaredInputError)
    classes = []
    for raw in _list(rule["classes"], "verdict_rule.classes"):
        _strict_keys(raw, ("id", "when", "display", "legend"), ("id", "when", "display", "legend"),
                     "verdict class", DeclaredInputError)
        if raw["when"] not in VERDICT_WHEN:
            raise DeclaredInputError(f"verdict class {raw['id']!r}: when {raw['when']!r} not in {VERDICT_WHEN}")
        classes.append(VerdictClass(raw["id"], raw["when"], raw["display"], raw["legend"]))
    if classes[-1].when != "otherwise":
        raise DeclaredInputError("verdict_rule.classes must end with `when: otherwise`")
    for key in ("not_answerable", "not_in_scope"):
        _strict_keys(rule[key], ("display", "legend"), ("display", "legend"), key, DeclaredInputError)
    questions = []
    for raw in _list(data["questions"], "questions"):
        if raw.get("declared"):
            allowed = ("question", "contrast", "declared", *_DECLARED_ANSWER_FIELDS)
            _strict_keys(raw, allowed, allowed, f"declared question {raw.get('question')!r}", DeclaredInputError)
            fields = {key: str(raw[key]) for key in _DECLARED_ANSWER_FIELDS}
            questions.append(Question(raw["question"], raw["contrast"], declared=True, fields=fields))
            continue
        _strict_keys(raw, ("question", "contrast", "family", "student", "metrics", "status", "computed"),
                     ("question", "contrast"), f"question {raw.get('question')!r}", DeclaredInputError)
        if sum(bool(raw.get(k)) for k in ("family", "status", "computed")) != 1:
            raise DeclaredInputError(f"question {raw['question']!r}: name exactly one of family, status, computed")
        if raw.get("computed") and raw["computed"] not in (
            "headline-h1", "headline-h1b", "headline-h2", "teacher", "h1a", "sample-efficiency", "h1a2"
        ):
            raise DeclaredInputError(f"unknown computed question {raw['computed']!r}")
        questions.append(Question(
            raw["question"], raw["contrast"], raw.get("family"), raw.get("student"),
            tuple(raw.get("metrics") or ()), raw.get("computed"), raw.get("status"),
        ))
    agreement = []
    for raw in _list(data["agreement_classes"], "agreement_classes"):
        _strict_keys(raw, ("nr", "cpe", "label", "class"), ("nr", "cpe", "label", "class"),
                     "agreement class", DeclaredInputError)
        for key in ("nr", "cpe"):
            if raw[key] not in (*MOVES, "any"):
                raise DeclaredInputError(f"agreement class {raw['label']!r}: {key} {raw[key]!r}")
        agreement.append(AgreementClass(raw["nr"], raw["cpe"], raw["label"], raw["class"]))
    interval = tuple(rule["interval"])
    if len(interval) != 2:
        raise DeclaredInputError("verdict_rule.interval names two columns")
    return HypothesisBook(
        str(data["wording_source"]), tuple(hypotheses), interval, tuple(classes),
        dict(rule["not_answerable"]), dict(rule["not_in_scope"]), tuple(questions), tuple(agreement),
    )


@dataclass(frozen=True)
class StatusEntry:
    status_id: str
    question: str | None
    result: str | None
    dependency: str | None
    blocks: str | None
    status: str
    outstanding: str | None
    jobs: tuple[dict[str, str], ...]
    lambda_only: bool
    as_of: str
    attributed_to: str
    source: str


@dataclass(frozen=True)
class StatusBook:
    entries: tuple[StatusEntry, ...]
    answered: tuple[dict[str, str], ...]


_STATUS_KEYS = ("id", "question", "result", "dependency", "blocks", "status", "outstanding", "jobs",
                "lambda_only", "as_of", "attributed_to", "source")


def parse_status(data: Mapping[str, Any]) -> StatusBook:
    _strict_keys(data, ("schema_version", "entries", "answered"), ("schema_version", "entries", "answered"),
                 "status", DeclaredInputError)
    _schema(data, STATUS_SCHEMA)
    entries = []
    for raw in _list(data["entries"], "entries"):
        _strict_keys(raw, _STATUS_KEYS, _STATUS_KEYS, f"status entry {raw.get('id')!r}", DeclaredInputError)
        if raw["question"] is None and raw["result"] is None:
            raise DeclaredInputError(f"status entry {raw['id']!r} names neither a question nor a result")
        jobs = tuple(_job(job, raw["id"]) for job in raw["jobs"] or ())
        if not isinstance(raw["lambda_only"], bool):
            raise DeclaredInputError(f"status entry {raw['id']!r}: lambda_only must be a bool")
        entries.append(StatusEntry(
            raw["id"], raw["question"], raw["result"], raw["dependency"], raw["blocks"], raw["status"],
            raw["outstanding"], jobs, raw["lambda_only"], str(raw["as_of"]), raw["attributed_to"], raw["source"],
        ))
    ids = [entry.status_id for entry in entries]
    if len(set(ids)) != len(ids):
        raise DeclaredInputError("status: entry ids repeat")
    answered = []
    for raw in data["answered"] or ():
        _strict_keys(raw, ("question", "as_of", "source"), ("question", "as_of", "source"),
                     "answered entry", DeclaredInputError)
        answered.append({key: str(value) for key, value in raw.items()})
    return StatusBook(tuple(entries), tuple(answered))


def _job(raw: Any, entry: str) -> dict[str, str]:
    _strict_keys(raw, ("site", "job_id"), ("site", "job_id"), f"status entry {entry!r} job", DeclaredInputError)
    if not isinstance(raw["job_id"], str):
        raise DeclaredInputError(f"status entry {entry!r}: job_id must be a quoted string (opaque id)")
    return {"site": str(raw["site"]), "job_id": raw["job_id"]}


def _schema(data: Mapping[str, Any], expected: str) -> None:
    if data.get("schema_version") != expected:
        raise DeclaredInputError(f"schema_version {data.get('schema_version')!r}, expected {expected!r}")


def _list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise DeclaredInputError(f"{where} must be a non-empty list")
    return value


def read_contrasts(path: Path) -> ContrastBook:
    return parse_contrasts(read_yaml(path))


def read_hypotheses(path: Path) -> HypothesisBook:
    return parse_hypotheses(read_yaml(path))


def read_status(path: Path) -> StatusBook:
    return parse_status(read_yaml(path))


@dataclass(frozen=True)
class DisagreementDeclaration:
    """The declared H1a.2 panel and rank rule (configs/results/disagreement.yaml)."""

    as_of: str
    attributed_to: str
    panel_path: str  # hub-relative unless absolute
    panel_id: str
    panel_fingerprint: str
    report: str
    supported_at: float
    against_at: float
    min_families: int
    reason: str
    caveats: tuple[tuple[str | None, str], ...]  # (family or None, text)


_DISAGREEMENT_PANEL_KEYS = ("path", "panel_id", "panel_fingerprint", "report")
_RANK_RULE_KEYS = ("statistic", "supported_at", "against_at", "min_families", "reason")


def parse_disagreement(data: Mapping[str, Any]) -> DisagreementDeclaration:
    keys = ("schema_version", "as_of", "attributed_to", "panel", "rank_rule", "caveats")
    _strict_keys(data, keys, keys, "disagreement", DeclaredInputError)
    _schema(data, DISAGREEMENT_SCHEMA)
    panel, rule = data["panel"], data["rank_rule"]
    _strict_keys(panel, _DISAGREEMENT_PANEL_KEYS, _DISAGREEMENT_PANEL_KEYS, "disagreement panel",
                 DeclaredInputError)
    _strict_keys(rule, _RANK_RULE_KEYS, _RANK_RULE_KEYS, "disagreement rank_rule", DeclaredInputError)
    if rule["statistic"] != "spearman":
        raise DeclaredInputError(f"rank_rule.statistic {rule['statistic']!r}, expected 'spearman'")
    fingerprint = str(panel["panel_fingerprint"])
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise DeclaredInputError("panel_fingerprint must be a full lower-case sha256 hex digest")
    supported, against = float(rule["supported_at"]), float(rule["against_at"])
    if not -1 <= against < supported <= 1:
        raise DeclaredInputError("rank_rule needs -1 <= against_at < supported_at <= 1")
    if isinstance(rule["min_families"], bool) or not isinstance(rule["min_families"], int) \
            or rule["min_families"] < 3:
        raise DeclaredInputError("rank_rule.min_families must be an integer >= 3")
    caveats = []
    for c in _list(data["caveats"], "caveats"):
        if isinstance(c, Mapping):
            _strict_keys(c, ("family", "text"), ("family", "text"), "disagreement caveat",
                         DeclaredInputError)
            caveats.append((str(c["family"]), str(c["text"]).strip()))
        else:
            caveats.append((None, str(c).strip()))
    caveats = tuple(caveats)
    return DisagreementDeclaration(
        str(data["as_of"]), str(data["attributed_to"]), str(panel["path"]), str(panel["panel_id"]),
        fingerprint, str(panel["report"]), supported, against, int(rule["min_families"]),
        str(rule["reason"]).strip(), caveats,
    )


def read_disagreement(path: Path) -> DisagreementDeclaration:
    return parse_disagreement(read_yaml(path))


# ---------------------------------------------------------------------------
# §3.5 claims.yaml predicates (implemented by RN1)
# ---------------------------------------------------------------------------

CLAIMS_SCHEMA = "results-claims/v1"
CLAIM_PREDICATES: dict[str, tuple[str, ...]] = {
    "all_conditions_argmax": ("artifact", "where", "over", "value", "expect"),
    "only_group_crosses": ("fraction", "group", "count"),
    "count_crossing": ("fraction",),
    "range_within": ("artifact", "where", "over", "value", "max_range"),
    "group_above_others": ("artifact", "where", "group", "value", "margin"),
    "rows_count": ("artifact", "where", "count"),
}

# §3.7 publish manifest
MANIFEST_SCHEMA = "results-manifest/v1"


def __getattr__(name: str) -> tuple[str, ...]:
    if name in ("RUN_COLUMNS_V2", "EVAL_COLUMNS_V2", "HISTORY_COLUMNS_V2"):
        from ..run_table import EVAL_COLUMNS, HISTORY_COLUMNS, RUN_COLUMNS

        return {
            "RUN_COLUMNS_V2": RUN_COLUMNS + RUN_COLUMNS_ADDED,
            "EVAL_COLUMNS_V2": EVAL_COLUMNS + EVAL_COLUMNS_ADDED,
            "HISTORY_COLUMNS_V2": HISTORY_COLUMNS,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
