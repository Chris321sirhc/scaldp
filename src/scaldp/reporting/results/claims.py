"""Evaluate the closed results-heading predicates from ``claims.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
from typing import Any, Mapping

from ...analysis.results.schema import CLAIM_PREDICATES, CLAIMS_SCHEMA, read_yaml
from .bundle import Bundle


class ClaimError(ValueError):
    """A claim declaration or its artifact cannot be evaluated as written."""


@dataclass(frozen=True)
class ClaimCheck:
    predicate: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    neutral: str
    checks: tuple[ClaimCheck, ...]


@dataclass(frozen=True)
class ClaimResult:
    claim: Claim
    passed: bool
    values: dict[str, Any]

    @property
    def heading(self) -> str:
        if not self.passed:
            return self.claim.neutral
        try:
            return self.claim.text.format(**self.values)
        except (KeyError, IndexError, ValueError) as error:
            raise ClaimError(f"claim {self.claim.claim_id!r} has no value for placeholder {error}") from error


@dataclass
class ClaimBook:
    claims: tuple[Claim, ...]
    _bundle: Bundle | None = field(default=None, init=False, repr=False)
    _results: dict[str, ClaimResult] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        ids = [claim.claim_id for claim in self.claims]
        if len(ids) != len(set(ids)):
            raise ClaimError("claims.yaml repeats a claim id")

    @classmethod
    def load(cls, path: Path) -> "ClaimBook":
        data = read_yaml(Path(path))
        if not isinstance(data, Mapping) or data.get("schema_version") != CLAIMS_SCHEMA:
            raise ClaimError(f"{path}: expected schema_version {CLAIMS_SCHEMA!r}")
        unknown = set(data) - {"schema_version", "claims"}
        if unknown:
            raise ClaimError(f"{path}: unknown keys {sorted(unknown)}")
        raw_claims = data.get("claims")
        if not isinstance(raw_claims, list):
            raise ClaimError(f"{path}: claims must be a list")
        return cls(tuple(_claim(raw, path) for raw in raw_claims))

    def evaluate(self, bundle: Bundle, claim_id: str) -> ClaimResult:
        if self._bundle is not bundle:
            self._results.clear()
            self._bundle = bundle
        if claim_id in self._results:
            return self._results[claim_id]
        claim = next((item for item in self.claims if item.claim_id == claim_id), None)
        if claim is None:
            raise ClaimError(f"unknown claim {claim_id!r}")
        passed = True
        check_values_list = []
        for check in claim.checks:
            check_passed, check_values = evaluate_predicate(bundle, check.predicate, check.args)
            passed = passed and check_passed
            check_values_list.append(check_values)
        # Multi-check placeholders are positional, e.g. {checks[0][crossed]}.
        # This keeps repeated predicate outputs distinct without extending YAML.
        values = check_values_list[0] if len(check_values_list) == 1 else {"checks": check_values_list}
        result = ClaimResult(claim, passed, values)
        self._results[claim_id] = result
        return result

    def heading(self, bundle: Bundle, claim_id: str) -> str:
        return self.evaluate(bundle, claim_id).heading

    def reset(self) -> None:
        """Start a page without results or warnings from a previous render."""
        self._results.clear()
        self._bundle = None

    def warnings(self) -> list[str]:
        return [
            f"claim {claim_id} failed; rendered neutral heading {result.claim.neutral!r}"
            for claim_id, result in self._results.items() if not result.passed
        ]


def evaluate_predicate(bundle: Bundle, predicate: str, args: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    if predicate not in CLAIM_PREDICATES:
        raise ClaimError(f"unknown claim predicate {predicate!r}")
    expected = set(CLAIM_PREDICATES[predicate])
    if set(args) - expected:
        raise ClaimError(f"{predicate}: unknown args {sorted(set(args) - expected)}")
    missing = expected - set(args)
    # Optional arguments have an explicitly nullable schema.
    missing -= {"where", "count"}
    if missing:
        raise ClaimError(f"{predicate}: missing args {sorted(missing)}")
    function = _PREDICATES[predicate]
    return function(bundle, dict(args))


def _all_conditions_argmax(bundle: Bundle, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    frame = _table(bundle, args)
    frame = _where(frame, args.get("where"))
    over, value, expect = args["over"], args["value"], args["expect"]
    _columns(frame, "condition", over, value)
    conditions = []
    passed = True
    for condition in bundle.scope.conditions:
        rows = frame.loc[frame["condition"] == condition]
        if not _valid_dimension(rows, over, value):
            passed = False
            conditions.append({"condition": condition, "winner": None})
            continue
        largest = rows[value].max()
        winners = rows.loc[rows[value] == largest]
        winner_values = winners[over].tolist()
        passed = passed and all(item == expect for item in winner_values)
        conditions.append({"condition": condition, "winner": winner_values[0] if len(winner_values) == 1 else winner_values})
    return passed, {"conditions": conditions}


def _only_group_crosses(bundle: Bundle, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    frame = _crossings(bundle, args["fraction"])
    crossed_frame = frame.loc[~frame["censored"].map(_boolean)]
    crossed, total = len(crossed_frame), len(frame)
    group = args["group"]
    if not isinstance(group, Mapping) or not group:
        raise ClaimError("only_group_crosses.group must be a non-empty mapping")
    belongs = _where(crossed_frame, group).shape[0] == crossed
    count = args.get("count")
    passed = belongs and (count is None or crossed == count)
    return passed, {"crossed": crossed, "total": total}


def _count_crossing(bundle: Bundle, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    frame = _crossings(bundle, args["fraction"])
    crossed = int((~frame["censored"].map(_boolean)).sum())
    return True, {"crossed": crossed, "total": len(frame)}


def _range_within(bundle: Bundle, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    frame = _where(_table(bundle, args), args.get("where"))
    over, value = args["over"], args["value"]
    _columns(frame, over, value)
    if "condition" in frame.columns:
        groups = [frame.loc[frame["condition"] == condition] for condition in bundle.scope.conditions]
    elif args["artifact"] == "training-series":
        # Training has no evaluation-condition axis; where must select its endpoint/key.
        groups = [frame]
    else:
        raise ClaimError("range_within: evaluation table has no condition column")
    ranges = []
    for rows in groups:
        if not _valid_dimension(rows, over, value):
            return False, {"max_range_seen": None}
        ranges.append(float(rows[value].max() - rows[value].min()))
    largest = max(ranges, default=0.0)
    return largest <= float(args["max_range"]), {"max_range_seen": largest}


def _group_above_others(bundle: Bundle, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    frame = _where(_table(bundle, args), args.get("where"))
    group = args["group"]
    if not isinstance(group, Mapping) or not group:
        raise ClaimError("group_above_others.group must be a non-empty mapping")
    selected = _where(frame, group)
    others = frame.drop(selected.index)
    if selected.empty or others.empty:
        return False, {"gap": None}
    value = args["value"]
    _columns(frame, value)
    if not _finite(frame[value]):
        return False, {"gap": None}
    gap = float(selected[value].min() - others[value].max())
    return gap > float(args["margin"]), {"gap": gap}


def _rows_count(bundle: Bundle, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    frame = _where(_table(bundle, args), args.get("where"))
    count = args.get("count")
    return count is None or len(frame) == count, {"n": len(frame)}


def _table(bundle: Bundle, args: Mapping[str, Any]):
    artifact = args["artifact"]
    analysis = {
        "crossings": "results_threshold_crossings",
        "pending": "results_verdicts",
        "sweep-tables": "results_matrix_views",
        "training-series": "results_telemetry",
        "matrix-cells": "results_matrix_views",
    }.get(artifact)
    if analysis is None:
        raise ClaimError(f"no owning analysis is declared for artifact {artifact!r}")
    return bundle.table(analysis, artifact)


def _crossings(bundle: Bundle, fraction: Any):
    frame = bundle.table("results_threshold_crossings", "crossings")
    _columns(frame, "fraction", "censored")
    return frame.loc[frame["fraction"].astype(float) == float(fraction)]


def _where(frame, where: Mapping[str, Any] | None):
    if where is None:
        return frame
    if not isinstance(where, Mapping):
        raise ClaimError("where must be a column-to-value mapping")
    selected = frame
    for column, expected in where.items():
        if column not in selected.columns:
            raise ClaimError(f"where names missing column {column!r}")
        if expected is None:
            mask = selected[column].isna()
        elif isinstance(expected, list):
            mask = selected[column].isin(expected)
        elif isinstance(expected, bool):
            mask = selected[column].map(_boolean) == _boolean(expected)
        else:
            mask = selected[column] == expected
        selected = selected.loc[mask]
    return selected


def _columns(frame, *columns: str) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ClaimError(f"artifact missing columns {sorted(missing)}")


def _finite(values) -> bool:
    try:
        return all(math.isfinite(float(value)) for value in values)
    except (TypeError, ValueError):
        return False


def _valid_dimension(rows, over: str, value: str) -> bool:
    if rows.empty or rows[over].isna().any() or not _finite(rows[value]):
        return False
    if rows[over].duplicated().any():
        raise ClaimError(f"multiple rows per {over!r}; where must select one comparison population")
    return True


def _boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        raise ClaimError("missing boolean value")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ClaimError("non-finite boolean value")
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ClaimError(f"not a boolean value: {value!r}")


_PREDICATES = {
    "all_conditions_argmax": _all_conditions_argmax,
    "only_group_crosses": _only_group_crosses,
    "count_crossing": _count_crossing,
    "range_within": _range_within,
    "group_above_others": _group_above_others,
    "rows_count": _rows_count,
}


def _claim(raw: Any, path: Path) -> Claim:
    if not isinstance(raw, Mapping):
        raise ClaimError(f"{path}: each claim must be a mapping")
    allowed = {"id", "text", "neutral", "check", "args", "checks"}
    if set(raw) - allowed or not {"id", "text", "neutral"} <= set(raw):
        raise ClaimError(f"{path}: malformed claim {raw.get('id')!r}")
    if "checks" in raw and ("check" in raw or "args" in raw):
        raise ClaimError(f"claim {raw['id']!r}: use checks or check/args, not both")
    raw_checks = raw.get("checks")
    if raw_checks is None:
        raw_checks = [{"check": raw.get("check"), "args": raw.get("args", {})}]
    if not isinstance(raw_checks, list) or not raw_checks:
        raise ClaimError(f"claim {raw['id']!r}: checks must be a non-empty list")
    checks = []
    for item in raw_checks:
        if not isinstance(item, Mapping) or set(item) - {"check", "args"}:
            raise ClaimError(f"claim {raw['id']!r}: malformed check")
        predicate = item.get("check")
        args = item.get("args", {})
        if predicate not in CLAIM_PREDICATES or not isinstance(args, Mapping):
            raise ClaimError(f"claim {raw['id']!r}: unknown predicate or malformed args")
        expected = set(CLAIM_PREDICATES[predicate])
        if set(args) - expected or (expected - set(args) - {"where", "count"}):
            raise ClaimError(f"claim {raw['id']!r}: invalid arguments for {predicate}")
        checks.append(ClaimCheck(predicate, dict(args)))
    return Claim(str(raw["id"]), str(raw["text"]), str(raw["neutral"]), tuple(checks))
