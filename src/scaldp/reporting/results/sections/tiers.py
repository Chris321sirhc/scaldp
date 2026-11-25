"""Tiered hypothesis view (H-R13): grid → cell → contrast → run → protocol.

`build_model` reads two published scope folders (already hash-checked by
`combined.py`) and the run table they name. It selects saved rows and applies
the declared `verdict_rule`; it computes no new statistic. `render` turns the
model into one HTML fragment. Cells without data say why; paired blind cells show descriptive differences
without an interval or verdict.
"""

from __future__ import annotations

import html
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ....analysis.results.schema import CPE, NATIVE_RETURN, DeclaredInputError, HypothesisBook
from ..labels import ARM_PROSE, contrast_label, single_arm_label, student_label

GRID_SCHEMA = "results-grid/v1"
METRIC_NAME = {NATIVE_RETURN: "Return", CPE: "CPE"}
METRIC_SLUG = {NATIVE_RETURN: "return", CPE: "cpe"}
METRIC_FORMAT = {NATIVE_RETURN: ".1f", CPE: ".3f"}
SIDE_COLUMNS = ("a_student", "a_arm", "a_lambda", "b_student", "b_arm", "b_lambda")
RUN_ID_COLUMNS = ("a_run_ids", "b_run_ids")
ROWS = (0, 3, 6, 9)


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def anchor(run_id: str) -> str:
    return "run-" + re.sub(r"[^a-zA-Z0-9]+", "-", run_id).strip("-")


def _null(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA


# ---------------------------------------------------------------------------
# Grid declaration (configs/results/hypotheses.yaml `grid:`)
# ---------------------------------------------------------------------------

_PANEL_KEYS = ("id", "title", "hypothesis", "students", "headline", "sweep", "not_computed",
               "caveats", "awaiting", "selector", "paired")
_HEADLINE_KEYS = ("question", "comparison", "conditions", "source")
_AWAITING_KEYS = ("node", "brief", "contrast", "reason", "twins")
_TWIN_KEYS = ("student", "arm", "lambda", "seed", "depth_run_id")
_SELECTOR_KEYS = ("decided", "arms", "views", "terrain_words")
VIEWS = ("pooled", "terrain")
POSITION = {"supported": "interval above zero", "against": "interval below zero",
            "inconclusive": "interval includes zero"}  # pooled word + terrain lines; one cell per terrain, no aggregate word


def _strict(raw, allowed, required, where):
    if not isinstance(raw, Mapping):
        raise DeclaredInputError(f"{where}: expected a mapping")
    unknown, missing = set(raw) - set(allowed), set(required) - set(raw)
    if unknown or missing:
        raise DeclaredInputError(f"{where}: unknown {sorted(unknown)}, missing {sorted(missing)}")


@dataclass(frozen=True)
class Panel:
    panel_id: str
    title: str
    hypothesis: str | None
    students: tuple[str, ...]
    headline: dict | None
    sweep: str | None
    not_computed: dict[str, str]
    caveats: tuple[str, ...]
    awaiting: dict | None
    selector: "Selector | None" = None
    paired: dict | None = None

    @property
    def arms(self) -> tuple[str | None, ...]:
        return tuple(a["arm"] for a in self.selector.arms) if self.selector else (None,)


@dataclass(frozen=True)
class Selector:
    """Arm × view switch for one panel. The first arm and the first view are the default."""

    decided: dict  # by, date, quote, summary
    arms: tuple[dict, ...]  # arm, note?
    views: tuple[dict, ...]  # view, label
    terrain_words: dict[str, str]  # verdict class -> word for one terrain's own interval


@dataclass(frozen=True)
class Supplement:
    supplement_id: str
    title: str
    as_of: str
    attributed_to: str
    source_dir: str  # scaldp-relative for eval files, hub-relative for a contrast table
    files: tuple[dict, ...]  # label, action_clip, path (eval kind only)
    caveats: tuple[str, ...]
    kind: str = "eval-json"
    note: str | None = None
    contrast: "ContrastTable | None" = None
    scope_table: ScopeTable | None = None


@dataclass(frozen=True)
class ScopeTable:
    """Rows of one published scope CSV, shown as saved (kind scope-table).

    The combined builder reads `table` from every scope folder through that folder's
    manifest hash, keeps the rows whose `where` columns hold one of the listed values,
    and shows `columns` in order. No statistic and no new verdict: a verdict word on
    this panel is the scope's own saved word.
    """

    table: str  # published artifact id, e.g. hypothesis-answers
    where: dict  # column -> allowed values
    columns: tuple[dict, ...]  # column, label, optional format
    anchor: str  # scope-page section the rows come from
    hypothesis: str | None = None


@dataclass(frozen=True)
class ContrastTable:
    """One owner contrast CSV and its evidence record, shown as-is (kind contrast-table)."""

    table: dict  # label, path
    evidence: dict  # label, path
    owner_report: str  # hub-relative path to the owner report
    difference: str  # the contrast's direction, e.g. "forward minus older"
    metrics: tuple[dict, ...]  # metric, label, format
    equal_row: str  # the row id that marks equal-row summaries


@dataclass(frozen=True)
class Grid:
    scopes: tuple[str, ...]
    metrics: tuple[str, ...]
    panels: tuple[Panel, ...]
    supplements: tuple[Supplement, ...] = ()


_SUPPLEMENT_KEYS = ("id", "title", "as_of", "attributed_to", "source_dir", "files", "caveats")
# The saved keys a supplement table shows, in display order (H-E186 eval JSON).
SUPPLEMENT_KEYS = ("play_headline/return_mean", "play_headline/fall_rate") + tuple(
    f"stratified_v2/row_{row}/{key}" for row in ROWS
    for key in ("return_mean", "fall_rate", "command_progress_efficiency_mean"))


def parse_grid(data: Mapping[str, Any]) -> Grid:
    _strict(data, ("schema_version", "scopes", "metrics", "panels", "supplements"),
            ("schema_version", "scopes", "metrics", "panels"), "grid")
    if data["schema_version"] != GRID_SCHEMA:
        raise DeclaredInputError(f"grid schema_version {data['schema_version']!r}, expected {GRID_SCHEMA!r}")
    metrics = tuple(data["metrics"])
    if set(metrics) - set(METRIC_NAME):
        raise DeclaredInputError(f"grid metrics {metrics} outside {sorted(METRIC_NAME)}")
    panels, seen = [], set()
    for raw in data["panels"]:
        _strict(raw, _PANEL_KEYS, ("id", "title", "students"), f"grid panel {raw.get('id')!r}")
        if raw["id"] in seen:
            raise DeclaredInputError(f"duplicate grid panel {raw['id']!r}")
        seen.add(raw["id"])
        if sum(bool(raw.get(k)) for k in ("headline", "awaiting", "paired")) != 1:
            raise DeclaredInputError(f"grid panel {raw['id']!r}: name exactly one of headline, awaiting, paired")
        if raw.get("headline"):
            _strict(raw["headline"], _HEADLINE_KEYS, ("question", "comparison", "conditions"), f"grid panel {raw['id']!r} headline")
            if raw["headline"].get("source", "headline-contrasts") not in ("headline-contrasts", "hypothesis-answers"):
                raise DeclaredInputError(f"grid panel {raw['id']!r}: unknown headline source")
            if raw["headline"]["conditions"] not in ("headline", "all"):
                raise DeclaredInputError(f"grid panel {raw['id']!r}: conditions must be headline or all")
        if raw.get("awaiting"):
            _strict(raw["awaiting"], _AWAITING_KEYS, _AWAITING_KEYS, f"grid panel {raw['id']!r} awaiting")
            for twin in raw["awaiting"]["twins"]:
                _strict(twin, _TWIN_KEYS, _TWIN_KEYS, f"grid panel {raw['id']!r} twin")
        if raw.get("paired"):
            _strict(raw["paired"], ("contrast", "twins"), ("contrast", "twins"), "paired panel")
            if not raw["paired"]["twins"]:
                raise DeclaredInputError("paired panel needs twins")
            for twin in raw["paired"]["twins"]:
                _strict(twin, (*_TWIN_KEYS, "blind_run_id"), (*_TWIN_KEYS, "blind_run_id"), "paired twin")
        selector = _parse_selector(raw) if raw.get("selector") else None
        not_computed = dict(raw.get("not_computed") or {})
        if set(not_computed) - set(metrics):
            raise DeclaredInputError(f"grid panel {raw['id']!r}: not_computed names an undeclared metric")
        panels.append(Panel(
            raw["id"], raw["title"], raw.get("hypothesis"), tuple(raw["students"]),
            dict(raw["headline"]) if raw.get("headline") else None,
            (raw.get("sweep") or {}).get("family"), not_computed,
            tuple(raw.get("caveats") or ()), dict(raw["awaiting"]) if raw.get("awaiting") else None,
            selector, dict(raw["paired"]) if raw.get("paired") else None,
        ))
    supplements = []
    for raw in data.get("supplements") or ():
        where = f"grid supplement {raw.get('id')!r}"
        if raw.get("kind") == "contrast-table":
            supplements.append(_parse_contrast_supplement(raw, where))
            continue
        if raw.get("kind") == "scope-table":
            supplements.append(_parse_scope_table(raw, where))
            continue
        _strict(raw, _SUPPLEMENT_KEYS, _SUPPLEMENT_KEYS, where)
        for item in raw["files"]:
            _strict(item, ("label", "action_clip", "path"), ("label", "action_clip", "path"),
                    f"{where} file")
        supplements.append(Supplement(raw["id"], raw["title"], str(raw["as_of"]), raw["attributed_to"],
                                      raw["source_dir"], tuple(raw["files"]), tuple(raw["caveats"])))
    return Grid(tuple(data["scopes"]), metrics, tuple(panels), tuple(supplements))


_CONTRAST_KEYS = ("id", "kind", "title", "as_of", "attributed_to", "source_dir", "table", "evidence",
                  "owner_report", "difference", "metrics", "equal_row", "caveats", "note")
_CONTRAST_FILE_KEYS = ("label", "path")
_CONTRAST_METRIC_KEYS = ("metric", "label", "format")


def _parse_contrast_supplement(raw, where) -> Supplement:
    _strict(raw, _CONTRAST_KEYS, _CONTRAST_KEYS, where)
    for role in ("table", "evidence"):
        _strict(raw[role], _CONTRAST_FILE_KEYS, _CONTRAST_FILE_KEYS, f"{where} {role}")
    metrics = []
    for item in raw["metrics"]:
        _strict(item, _CONTRAST_METRIC_KEYS, _CONTRAST_METRIC_KEYS, f"{where} metric")
        if not str(item["format"]).startswith("."):
            raise DeclaredInputError(f"{where}: format {item['format']!r} is not a float format")
        metrics.append(dict(item))
    ids = [m["metric"] for m in metrics]
    if not metrics or len(set(ids)) != len(ids):
        raise DeclaredInputError(f"{where}: metrics must be non-empty and distinct")
    contrast = ContrastTable(dict(raw["table"]), dict(raw["evidence"]), str(raw["owner_report"]),
                             str(raw["difference"]), tuple(metrics), str(raw["equal_row"]))
    return Supplement(raw["id"], raw["title"], str(raw["as_of"]), raw["attributed_to"], raw["source_dir"],
                      (), tuple(raw["caveats"]), kind="contrast-table", note=str(raw["note"]),
                      contrast=contrast)


_SCOPE_TABLE_KEYS = ("id", "kind", "title", "hypothesis", "as_of", "attributed_to", "table", "where",
                     "columns", "anchor", "caveats", "note")
_SCOPE_TABLE_REQUIRED = ("id", "kind", "title", "as_of", "attributed_to", "table", "where", "columns",
                         "anchor", "caveats")


def _parse_scope_table(raw, where) -> Supplement:
    _strict(raw, _SCOPE_TABLE_KEYS, _SCOPE_TABLE_REQUIRED, where)
    columns = []
    for item in raw["columns"]:
        _strict(item, ("column", "label", "format"), ("column", "label"), f"{where} column")
        if "format" in item and not str(item["format"]).startswith("."):
            raise DeclaredInputError(f"{where}: format {item['format']!r} is not a float format")
        columns.append(dict(item))
    if not columns:
        raise DeclaredInputError(f"{where}: columns must be non-empty")
    filters = {str(k): tuple(str(v) for v in (vals if isinstance(vals, list) else [vals]))
               for k, vals in dict(raw["where"]).items()}
    table = ScopeTable(str(raw["table"]), filters, tuple(columns), str(raw["anchor"]), raw.get("hypothesis"))
    return Supplement(raw["id"], raw["title"], str(raw["as_of"]), raw["attributed_to"], "", (),
                      tuple(raw["caveats"]), kind="scope-table",
                      note=str(raw["note"]) if raw.get("note") else None, scope_table=table)


def _parse_selector(raw) -> Selector:
    where = f"grid panel {raw['id']!r} selector"
    sel = raw["selector"]
    _strict(sel, _SELECTOR_KEYS, _SELECTOR_KEYS, where)
    _strict(sel["decided"], ("by", "date", "quote", "summary"), ("by", "date", "quote", "summary"), f"{where} decided")
    if not raw.get("headline") or "{arm}" not in raw["headline"]["comparison"]:
        raise DeclaredInputError(f"{where}: needs a headline comparison with an {{arm}} field")
    for item in sel["arms"]:
        _strict(item, ("arm", "note"), ("arm",), f"{where} arm")
        if item["arm"] not in ARM_PROSE:
            raise DeclaredInputError(f"{where}: arm {item['arm']!r} has no ratified label")
    for item in sel["views"]:
        _strict(item, ("view", "label"), ("view", "label"), f"{where} view")
    arms, views = [a["arm"] for a in sel["arms"]], [v["view"] for v in sel["views"]]
    if len(set(arms)) != len(arms) or sorted(views) != sorted(VIEWS):
        raise DeclaredInputError(f"{where}: arms must be distinct and views exactly {VIEWS}")
    if set(sel["terrain_words"]) != {"supported", "against", "inconclusive"}:
        raise DeclaredInputError(f"{where}: terrain_words must name supported, against, inconclusive")
    return Selector({k: str(v) for k, v in sel["decided"].items()}, tuple(sel["arms"]), tuple(sel["views"]), dict(sel["terrain_words"]))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class ScopeData:
    """One published scope folder, read through its manifest."""

    scope_id: str
    label: str
    conditions: tuple[str, ...]
    condition_labels: dict[str, str]
    headline_condition: str
    manifest: dict
    href: str  # page-relative link to the scope page
    tables: dict[str, pd.DataFrame]
    sources: dict[str, str] = field(default_factory=dict)  # how side/run columns were read

    analysis_scope: Any = None

    def condition_label(self, condition: str) -> str:
        return self.condition_labels.get(condition, condition)


def interval_class(lows, highs, book: HypothesisBook) -> str:
    """The declared first-match `verdict_rule` over a set of intervals."""
    lows, highs = [float(v) for v in lows], [float(v) for v in highs]
    if not lows:
        raise ValueError("verdict needs at least one interval")
    above = sum(v > 0 for v in lows)
    below = sum(v < 0 for v in highs)
    matches = {
        "all_above_zero": above == len(lows),
        "all_below_zero": below == len(lows),
        "none_clear_zero": above + below == 0,
        "otherwise": True,
    }
    return next(item.class_id for item in book.classes if matches[item.when])


def _side(label: str):
    student, arm, weight = label.split("/")
    return student, arm, float(weight)


def normalise_pairs(frame: pd.DataFrame, seeds: pd.DataFrame, metric_column: str | None) -> tuple[pd.DataFrame, str]:
    """Return sweep rows with side and run-id columns.

    Builds from H-R13 on carry the columns. Older publications get them from
    the exact `comparison` label (stats.comparison_label) and a seed-values
    join on student/arm/lambda/condition/metric, and the page says so.
    """
    if set(SIDE_COLUMNS + RUN_ID_COLUMNS) <= set(frame.columns):
        return frame.copy(), "exported columns"
    out = frame.copy()
    sides = out.comparison.str.split(" minus ", expand=True)
    for key, column in (("a", 0), ("b", 1)):
        parsed = sides[column].map(_side)
        out[f"{key}_student"] = parsed.map(lambda s: s[0])
        out[f"{key}_arm"] = parsed.map(lambda s: s[1])
        out[f"{key}_lambda"] = parsed.map(lambda s: s[2])
    index = {}
    for (student, arm, weight, condition, metric), group in seeds.groupby(
            ["student", "arm", "lambda", "condition", "metric"]):
        index[(student, arm, float(weight), condition, metric)] = ";".join(group.sort_values("seed").run_id)
    for key in "ab":
        out[f"{key}_run_ids"] = [
            index.get((r[f"{key}_student"], r[f"{key}_arm"], r[f"{key}_lambda"], r["condition"],
                       r[metric_column] if metric_column else NATIVE_RETURN))
            for r in out.to_dict("records")
        ]
    if out[list(RUN_ID_COLUMNS)].isna().any().any():
        raise ValueError("seed-values join left a contrast without run ids")
    return out, "comparison label + seed-values join (publication predates exported columns)"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _ids(value) -> list[str]:
    return [] if _null(value) or not str(value) else str(value).split(";")


def _teacher_id(raw: str) -> str:
    """Teacher sides carry `fwdscan_oracle (equal-row mean, …)`; the id is the first token."""
    return raw.split(" (", 1)[0].strip()


def _seed_values(raw) -> list[float]:
    return [] if _null(raw) else [float(v) for v in json.loads(raw)]


class Model:
    def __init__(self, grid: Grid, book: HypothesisBook, scopes: dict[str, ScopeData],
                 runs: pd.DataFrame, evals: pd.DataFrame, hypotheses: dict[str, str],
                 supplements: dict[str, list[dict]] | None = None):
        self.grid, self.book, self.scopes = grid, book, scopes
        self.supplements = supplements or {}  # id -> [{label, action_clip, path, sha256, data}]
        self.runs = runs.set_index("run_id", drop=False)
        self.evals = evals
        self.hypotheses = hypotheses
        self.used_runs: dict[str, None] = {}
        self.paired_summary_paths: set[str] = set()
        self.cells: list[dict] = []
        self.ppo_verdicts: list[dict] = []
        for panel in grid.panels:
            for arm in panel.arms:
                for student in panel.students:
                    for scope_id in grid.scopes:
                        for metric in grid.metrics:
                            self.cells.append(self._cell(panel, student, scope_id, metric, arm))
        self.run_cards = [self._run_card(run_id) for run_id in self.used_runs]

    # -- naming ------------------------------------------------------------
    def run_label(self, run_id: str) -> str:
        if run_id not in self.runs.index:
            return run_id
        r = self.runs.loc[run_id]
        if _null(r.student):  # teacher and experts: the manifest label, which names no student
            return str(r.label) if not _null(r.label) else run_id
        label = single_arm_label(r.student, r.arm, None if _null(r["lambda"]) else float(r["lambda"]))
        if not _null(r.seed):
            label += f" · seed {int(r.seed)}"
        if r.train_terrain != "mixed":
            label += f" · trained on {r.train_terrain} only"
        if not _null(r.get("inputs_ablation")) and r.inputs_ablation != "none":
            label += f" · {r.inputs_ablation}"
        return label

    def _side_of(self, run_ids: list[str]):
        known = [self.runs.loc[i] for i in run_ids if i in self.runs.index]
        if not known or any(_null(r.student) for r in known):
            return None
        sides = {(r.student, r.arm, None if _null(r["lambda"]) else float(r["lambda"]), r.train_terrain)
                 for r in known}
        return sides.pop() if len(sides) == 1 else None

    def headline_label(self, a_ids: list[str], b_ids: list[str]) -> str:
        a, b = self._side_of(a_ids), self._side_of(b_ids)
        if a and b is None:
            return f"{single_arm_label(*a[:3])} − routed teacher"
        if a and b and a[:3] == b[:3]:
            return f"{single_arm_label(*a[:3])}: four-terrain − single-terrain training"
        if a and b:
            return contrast_label(*a[:3], *b[:3])
        return "unlabelled contrast"

    # -- cells -------------------------------------------------------------
    def _use(self, run_ids):
        for run_id in run_ids:
            if run_id in self.runs.index:
                self.used_runs.setdefault(run_id, None)

    def _seed_side(self, run_ids, values):
        out = []
        for i, run_id in enumerate(run_ids):
            known = run_id in self.runs.index
            seed = self.runs.loc[run_id].seed if known else None
            out.append(dict(run_id=run_id, known=known, label=self.run_label(run_id),
                            seed=None if _null(seed) else int(seed),
                            value=values[i] if i < len(values) else None))
        return out

    def _cell(self, panel: Panel, student: str, scope_id: str, metric: str, arm: str | None = None) -> dict:
        scope = self.scopes[scope_id]
        # The default arm keeps the plain id, so links made before the selector still land.
        suffix = "" if arm == panel.arms[0] else f"-{arm}"
        cell = dict(id=f"cell-{panel.panel_id.lower()}-{student}-{scope_id}-{METRIC_SLUG[metric]}{suffix}",
                    panel=panel, student=student, scope=scope, metric=metric, arm=arm, state="verdict",
                    reason=None, headline=[], contrasts=[], strip={}, caveats=list(panel.caveats),
                    twins=[])
        if panel.paired:
            from ....analysis.results.blind import paired_values
            twins = [t for t in panel.paired["twins"] if t["student"] == student]
            rows = paired_values(self.runs.reset_index(drop=True), self.evals,
                                 scope.analysis_scope, twins, metric)
            for row in rows:
                self._use([row["depth_run_id"], row["blind_run_id"]])
                for side in ("depth", "blind"):
                    self.paired_summary_paths.update(json.loads(row[side]["summary_paths"]))
            cell.update(state="descriptive", twins=rows, reason=panel.paired["contrast"])
            return cell
        if panel.awaiting:
            twins = [t for t in panel.awaiting["twins"] if t["student"] == student]
            for twin in twins:
                self._use([twin["depth_run_id"]])
            cell.update(state="awaiting", twins=twins, reason=panel.awaiting["reason"])
            return cell
        if metric in panel.not_computed:
            cell.update(state="not computed", reason=panel.not_computed[metric])
            return cell
        head = panel.headline
        if head.get("source") == "hypothesis-answers":
            frame = scope.tables.get("hypothesis-answers")
            if frame is None:
                cell.update(state="not computed", reason="No saved hypothesis answers in this scope.")
                return cell
            rows = frame.loc[(frame.question == head["question"]) & (frame.metric == metric)
                             & frame.contrast.str.startswith(student_label(student) + ":")]
            if len(rows) != 1:
                cell.update(state="not computed", reason="No unique saved disagreement answer for this student and metric.")
                return cell
            answer = rows.iloc[0].to_dict()
            if not {"strict_verdict", "spearman_verdict", "rho"} <= set(answer):
                cell.update(state="not computed", reason="This scope predates the strict ordering verdict; rebuild it with G2.")
                return cell
            if answer["strict_verdict"] not in WORD:
                cell.update(state="not evaluated", reason=answer["verdict"])
                return cell
            cell.update(verdict=answer["strict_verdict"], rank_answer=answer)
            if not _null(answer.get("caveat")):
                cell["caveats"].append(answer["caveat"])
            return cell
        conditions = (scope.headline_condition,) if head["conditions"] == "headline" else scope.conditions
        frame = scope.tables["headline-contrasts"]
        comparison = head["comparison"].format(student=student, arm=arm)
        rows = frame.loc[(frame.question == head["question"]) & (frame.comparison == comparison)
                         & (frame.metric == metric) & frame.condition.isin(conditions)]
        if rows.empty and metric != NATIVE_RETURN and panel.sweep:
            rows = self._legacy_cpe(frame, head, comparison, conditions, panel, scope, metric)
            if len(rows):
                cell["caveats"].append(
                    "CPE headline read from quality-differences.csv (same declared pair and seeds as the "
                    "return headline); this publication predates CPE rows in headline-contrasts.")
        if rows.empty:
            cell.update(state="not computed", reason=(
                f"headline-contrasts.csv in scope {scope_id} has no {METRIC_NAME[metric]} row for "
                f"{head['question']!r} / {comparison!r}"))
            return cell
        unavailable = rows.loc[rows.status != "available"]
        if len(unavailable):
            cell.update(state="not evaluated", reason="; ".join(sorted(set(unavailable.status))))
            return cell
        rows = rows.assign(_order=rows.condition.map(list(scope.conditions).index)).sort_values("_order")
        for r in rows.to_dict("records"):
            a_ids = _ids(r["a_run_ids"])
            b_ids = [i if i in self.runs.index else _teacher_id(i) for i in _ids(r["b_run_ids"])]
            self._use(a_ids + b_ids)
            row_verdict = interval_class([r["ci95_low"]], [r["ci95_high"]], self.book)
            cell["headline"].append(dict(
                condition=r["condition"], estimate=r["estimate"], low=r["ci95_low"], high=r["ci95_high"],
                label=self.headline_label(a_ids, b_ids), verdict=row_verdict,
                word=panel.selector.terrain_words[row_verdict] if panel.selector else None,
                a=self._seed_side(a_ids, []), b=self._seed_side(b_ids, []),
                b_note=None if b_ids == _ids(r["b_run_ids"]) else _ids(r["b_run_ids"])[0]))
        cell["verdict"] = interval_class(rows.ci95_low, rows.ci95_high, self.book)
        if panel.sweep:
            self._sweep(cell, panel, student, scope, metric)
        return cell

    def _legacy_cpe(self, frame, head, comparison, conditions, panel, scope, metric):
        """Select the quality-differences row for the return headline's own pair."""
        native = frame.loc[(frame.question == head["question"]) & (frame.comparison == comparison)
                           & (frame.metric == NATIVE_RETURN) & frame.condition.isin(conditions)]
        quality = scope.tables["quality-differences"]
        picked = []
        for r in native.to_dict("records"):
            a, b = self._side_of(_ids(r["a_run_ids"])), self._side_of(_ids(r["b_run_ids"]))
            if not a or not b:
                return frame.iloc[0:0]
            match = quality.loc[(quality.hypothesis == panel.sweep) & (quality.condition == r["condition"])
                                & (quality.metric == metric)
                                & (quality.a_student == a[0]) & (quality.a_arm == a[1]) & (quality.a_lambda == a[2])
                                & (quality.b_student == b[0]) & (quality.b_arm == b[1]) & (quality.b_lambda == b[2])]
            if len(match) != 1 or match.iloc[0].a_run_ids != r["a_run_ids"] or match.iloc[0].b_run_ids != r["b_run_ids"]:
                return frame.iloc[0:0]
            m = match.iloc[0]
            picked.append(dict(r, metric=metric, estimate=m.estimate, ci95_low=m.ci95_low,
                               ci95_high=m.ci95_high, status="available"))
        return pd.DataFrame(picked, columns=frame.columns)

    def _sweep(self, cell, panel, student, scope, metric):
        source = scope.tables["contrasts"] if metric == NATIVE_RETURN else scope.tables["quality-differences"]
        rows = source.loc[(source.hypothesis == panel.sweep) & (source.a_student == student)
                          & source.condition.isin(scope.conditions)]
        if "metric" in rows:
            rows = rows.loc[rows.metric == metric]
        rows = rows.assign(_order=rows.condition.map(list(scope.conditions).index)).sort_values(
            ["_order", "a_lambda", "b_lambda"])
        for condition, group in rows.groupby("condition", sort=False):
            cell["strip"][condition] = interval_class(group.ci95_low, group.ci95_high, self.book)
        notes = set()
        for r in rows.to_dict("records"):
            a_ids, b_ids = _ids(r["a_run_ids"]), _ids(r["b_run_ids"])
            self._use(a_ids + b_ids)
            note = r.get("comparability_note")
            if not _null(note) and note:
                notes.add(note)
            cell["contrasts"].append(dict(
                condition=r["condition"],
                label=contrast_label(r["a_student"], r["a_arm"], r["a_lambda"],
                                     r["b_student"], r["b_arm"], r["b_lambda"]),
                estimate=r["estimate"], low=r["ci95_low"], high=r["ci95_high"],
                verdict=interval_class([r["ci95_low"]], [r["ci95_high"]], self.book),
                a_name=single_arm_label(r["a_student"], r["a_arm"], r["a_lambda"]),
                b_name=single_arm_label(r["b_student"], r["b_arm"], r["b_lambda"]),
                a=self._seed_side(a_ids, _seed_values(r["a_seeds"])),
                b=self._seed_side(b_ids, _seed_values(r["b_seeds"]))))
        if len(rows):
            cell["sweep_verdict"] = interval_class(rows.ci95_low, rows.ci95_high, self.book)
        if metric == CPE and len(rows) and "multiplicity" in rows:
            cell["caveats"].extend(sorted(set(rows.multiplicity.dropna())))
        cell["caveats"].extend(sorted(notes))

    # -- run register -------------------------------------------------------
    def _run_card(self, run_id: str) -> dict:
        r = self.runs.loc[run_id]
        evals = self.evals.loc[self.evals.run_id == run_id]
        proofs = []
        for scope in self.scopes.values():
            proof = scope.tables["input-proof"]
            proofs.append(proof.loc[(proof.run_id == run_id) & (proof.admission == "admitted")])
        proof = pd.concat(proofs).drop_duplicates(["condition", "terrain_row", "summary_sha256"])
        paired = (evals.summary_path.isin(self.paired_summary_paths)
                  if self.paired_summary_paths else pd.Series(False, index=evals.index))
        admitted = evals.loc[(evals.summary_sha256.isin(proof.summary_sha256) | paired)
                             & evals.metric.isin([NATIVE_RETURN, CPE]) & (evals.statistic == "mean")]
        grid = {}
        for row in admitted.to_dict("records"):
            grid.setdefault(row["condition"], {}).setdefault(row["metric"], {})[int(row["terrain_row"])] = row["value"]
        protocol = {}
        native = admitted.loc[admitted.metric == NATIVE_RETURN]
        for condition, g in native.groupby("condition"):
            protocol[condition] = dict(
                protocol=sorted(g.protocol.dropna().astype(str).unique()),
                rows=sorted(int(x) for x in g.terrain_row.dropna().unique()),
                row_weights=str(g.declared_row_weights.iloc[0]),
                episodes=f"{int(g.valid_count.sum())}/{int(g.requested_count.sum())}",
                fingerprints=sorted(g.condition_fingerprint.dropna().astype(str).unique()),
                correction=sorted(str(x) for x in g.correction.dropna().unique() if str(x)),
                source=sorted(g.source.dropna().astype(str).unique()),
                checkpoints=sorted(g.checkpoint_sha256.dropna().astype(str).unique()),
                transitions=sorted(int(x) for x in g.transitions.dropna().unique()),
            )
        return dict(run_id=run_id, label=self.run_label(run_id), row=r, grid=grid, protocol=protocol)


def build_model(grid: Grid, book: HypothesisBook, scopes: dict[str, ScopeData],
                run_table: Mapping[str, pd.DataFrame], hypotheses: dict[str, str],
                supplements: dict[str, list[dict]] | None = None) -> Model:
    return Model(grid, book, scopes, run_table["runs"], run_table["evals"], hypotheses, supplements)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

WORD = {"supported": "supported", "against": "against", "inconclusive": "inconclusive", "mixed": "mixed"}
NOT_RECORDED = "not in today's run table (run-table field additions: lane tiered-data, design §5 item 3)"


def _num(value, metric, sign=True) -> str:
    if _null(value):
        return "—"
    return format(float(value), ("+" if sign else "") + METRIC_FORMAT[metric])


def _interval(low, high, metric) -> str:
    return f"[{_num(low, metric, False)}, {_num(high, metric, False)}]"


def _cell_tile(cell) -> str:
    metric = cell["metric"]
    href = f'#{cell["id"]}'
    if cell["state"] == "descriptive":
        numbers = " · ".join(f'{esc(ARM_PROSE[t["arm"]])}: {_num(t["estimate"], metric)}' for t in cell["twins"])
        return (f'<a class="cell v-na" href="{href}"><span class="word">depth − blind</span>'
                f'<span class="num">{numbers}</span><span class="why">one paired seed per variant; no interval</span></a>')
    if cell["state"] == "awaiting":
        return (f'<a class="cell v-awaiting" href="{href}"><span class="word">awaiting runs</span>'
                f'<span class="num">{len(cell["twins"])} blind twins declared</span></a>')
    if cell["state"] != "verdict":
        return (f'<a class="cell v-na" href="{href}"><span class="word">{esc(cell["state"])}</span>'
                f'<span class="why">{esc(cell["reason"])}</span></a>')
    if cell.get("rank_answer"):
        a = cell["rank_answer"]
        return (f'<a class="cell v-{esc(cell["verdict"])}" href="{href}">'
                f'<span class="word">{esc(WORD[cell["verdict"]])}</span>'
                f'<span class="num">strict ordering</span><span class="why">'
                f'Spearman ρ = {float(a["rho"]):+.2f}: {esc(a["spearman_verdict"])} '
                '(≥ 0.8 / ≤ −0.8)</span></a>')
    marks = "".join(f'<sup title="{esc(text)}">{i + 1}</sup>' for i, text in enumerate(cell["caveats"]))
    if len(cell["headline"]) == 1:
        h = cell["headline"][0]
        number = f'{_num(h["estimate"], metric)} <small>{_interval(h["low"], h["high"], metric)}</small>'
    else:
        number = f'{len(cell["headline"])} declared intervals'
    strip = "".join(
        f'<i class="sq v-{esc(cell["strip"].get(c, "na"))}" '
        f'title="{esc(cell["scope"].condition_label(c))}: {esc(cell["strip"].get(c, "no sweep row"))}"></i>'
        for c in cell["scope"].conditions) if cell["strip"] else ""
    if cell["panel"].selector:
        number = '<span class="terr">' + "".join(
            f'<span class="tl t-{esc(h["verdict"])}"><b>{esc(cell["scope"].condition_label(h["condition"]))}</b> '
            f'{esc(h["word"])}<br><span class="e">{_num(h["estimate"], metric)}</span> '
            f'<small class="e">{_interval(h["low"], h["high"], metric)}</small></span>'
            for h in cell["headline"]) + '</span>'
    return (f'<a class="cell v-{esc(cell["verdict"])}" href="{href}">'
            f'<span class="word">{esc(WORD[cell["verdict"]])}{marks}</span>'
            f'<span class="num">{number}</span>'
            + (f'<span class="strip">{strip}</span>' if strip else "") + '</a>')


def _terrain_tiles(cell) -> str:
    """One cell per terrain, no aggregate word. Cells without rows fall back to the plain tile."""
    if cell["state"] != "verdict":
        return _cell_tile(cell)
    metric, href = cell["metric"], f'#{cell["id"]}'
    return '<div class="terrains">' + "".join(
        f'<a class="cell tcell v-{esc(h["verdict"])}" href="{href}">'
        f'<span class="cond">{esc(cell["scope"].condition_label(h["condition"]))}</span>'
        f'<span class="word">{esc(h["word"])}</span>'
        f'<span class="num"><span class="e">{_num(h["estimate"], metric)}</span> '
        f'<small class="e">{_interval(h["low"], h["high"], metric)}</small></span></a>'
        for h in cell["headline"]) + '</div>'


def _pick_id(panel, kind: str, value: str) -> str:
    return f'sel-{panel.panel_id.lower()}-{kind}-{value}'


def _selector_controls(panel) -> str:
    """Radio inputs, then their labels. Plain CSS switches the panel; no script needed.

    The inputs must stay direct siblings before `.sel`, `.grids` and `.drill`: the
    generated rules in `_selector_style` select with `:checked ~`.
    """
    sel = panel.selector
    name = panel.panel_id.lower()
    out = []
    for kind, values in (("arm", [a["arm"] for a in sel.arms]), ("view", [v["view"] for v in sel.views])):
        out += [f'<input class="pick" type="radio" name="sel-{name}-{kind}" id="{_pick_id(panel, kind, v)}" '
                f'value="{esc(v)}"{" checked" if i == 0 else ""}>' for i, v in enumerate(values)]
    arms = "".join(
        f'<label for="{_pick_id(panel, "arm", a["arm"])}">{esc(ARM_PROSE[a["arm"]])}'
        + (f' <small>{esc(a["note"])}</small>' if a.get("note") else "") + '</label>' for a in sel.arms)
    views = "".join(f'<label for="{_pick_id(panel, "view", v["view"])}">{esc(v["label"])}</label>'
                    for v in sel.views)
    words = " · ".join(f'<b>{esc(w)}</b>: {POSITION[c]}' for c, w in sel.terrain_words.items())
    decided = sel.decided
    out.append(f'<div class="sel"><div class="seg" role="group" aria-label="arm"><span>arm</span>{arms}</div>'
               f'<div class="seg" role="group" aria-label="view"><span>view</span>{views}</div>'
               f'<p class="small">Each terrain word is verdict_rule over that terrain\'s own interval: {words}. '
               f'<span title="{esc(decided["quote"])}">Layout: {esc(decided["by"])}, {esc(decided["date"])}.</span>'
               '</p></div>')
    return "".join(out)


def _selector_style(panel) -> str:
    """Show the checked arm × view; everything else in the panel's switch stays hidden."""
    sel, root = panel.selector, f'#panel-{panel.panel_id.lower()}'
    arms, views = [a["arm"] for a in sel.arms], [v["view"] for v in sel.views]
    rules = [f'{root} .variant, {root} .drill > [data-arm] {{ display: none; }}',
             f'{root} .drill > [data-arm]:target {{ display: block; }}']
    for arm in arms:
        a = f'#{_pick_id(panel, "arm", arm)}:checked'
        rules.append(f'{a} ~ .drill > [data-arm="{arm}"] {{ display: block; }}')
        rules += [f'{a} ~ #{_pick_id(panel, "view", view)}:checked ~ .grids .variant.a-{arm}.w-{view} '
                  '{ display: block; }' for view in views]
    for kind, values in (("arm", arms), ("view", views)):
        for v in values:
            pid = _pick_id(panel, kind, v)
            rules.append(f'#{pid}:checked ~ .sel label[for="{pid}"] {{ background: var(--accent); '
                         'color: var(--bg); border-color: var(--accent); }')
            rules.append(f'#{pid}:focus-visible ~ .sel label[for="{pid}"] {{ outline: 2px solid var(--accent); '
                         'outline-offset: 2px; }')
    return '<style>' + "\n".join(rules) + '</style>'


def _seed_list(side, metric) -> str:
    items = []
    for s in side:
        value = "" if s["value"] is None else f'{float(s["value"]):{METRIC_FORMAT[metric]}} '
        seed = "" if s["seed"] is None else f's{s["seed"]}: '
        link = (f'<a href="#{anchor(s["run_id"])}">{esc(s["label"])}</a>' if s["known"]
                else f'{esc(s["label"])}')
        items.append(f'<li><span class="n">{seed}{value}</span>{link}</li>')
    return "<ul>" + "".join(items) + "</ul>"


def _cell_detail(cell, index) -> str:
    panel, scope, metric = cell["panel"], cell["scope"], cell["metric"]
    arm = f' · {esc(ARM_PROSE[cell["arm"]])}' if cell.get("arm") else ""
    title = (f'{esc(panel.title)} · {esc(student_label(cell["student"]))}{arm} · {esc(scope.label)} · '
             f'{METRIC_NAME[metric]}')
    pick = (f' data-arm="{esc(cell["arm"])}" data-pick="{_pick_id(panel, "arm", cell["arm"])}"'
            if cell.get("arm") else "")
    out = [f'<details class="lvl cell-d" id="{cell["id"]}"{pick}><summary><span class="tag">cell</span>{title} — ']
    if cell["state"] == "descriptive":
        out.append('<b>depth − blind</b></summary>' + f'<p>{esc(cell["reason"])}. '
                   'Positive means depth scored higher; each row is descriptive.</p>'
                   '<table class="ct"><thead><tr><th>variant / seed</th><th>depth</th><th>blind</th>'
                   '<th>depth − blind</th></tr></thead><tbody>')
        for t in cell["twins"]:
            label = single_arm_label(t["student"], t["arm"], t["lambda"])
            out.append(f'<tr><td>{esc(label)} · seed {t["seed"]}</td>')
            for side in ("depth", "blind"):
                out.append(f'<td><a href="#{anchor(t[f"{side}_run_id"])}">'
                           f'{_num(t[side]["value"], metric, False)}</a></td>')
            out.append(f'<td>{_num(t["estimate"], metric)}</td></tr>')
        return "".join(out) + '</tbody></table></details>'
    if cell["state"] == "awaiting":
        a = panel.awaiting
        out.append(f'<b class="t-na">awaiting runs</b></summary>'
                   f'<p>{esc(a["contrast"])}. {esc(a["reason"])} Node {esc(a["node"])}; twin table: '
                   f'<code>{esc(a["brief"])}</code>.</p>'
                   '<table class="ct"><thead><tr><th>depth twin</th><th>blind run</th></tr></thead><tbody>')
        for twin in cell["twins"]:
            out.append(f'<tr><td><a href="#{anchor(twin["depth_run_id"])}">'
                       f'{esc(single_arm_label(twin["student"], twin["arm"], twin["lambda"]))} · seed {twin["seed"]}'
                       f'</a></td><td><em class="miss">awaiting run</em></td></tr>')
        out.append('</tbody></table></details>')
        return "".join(out)
    if cell["state"] != "verdict":
        out.append(f'<b class="t-na">{esc(cell["state"])}</b></summary><p>{esc(cell["reason"])}</p></details>')
        return "".join(out)
    if cell.get("rank_answer"):
        a = cell["rank_answer"]
        out.append(f'<b class="t-{cell["verdict"]}">{esc(cell["verdict"])}</b></summary>'
                   '<table><thead><tr><th>Strict ordering</th><th>Spearman ρ rule</th><th>ρ</th></tr></thead>'
                   f'<tbody><tr><td>{esc(a["strict_verdict"])}</td><td>{esc(a["spearman_verdict"])}</td>'
                   f'<td>{float(a["rho"]):+.2f}</td></tr></tbody></table>'
                   '<p>Strict: every pair with larger D_f has larger gain; reverse ordering is against. '
                   'Spearman: ρ ≥ 0.8 supported, ρ ≤ −0.8 against; otherwise inconclusive.</p>'
                   f'<p>{esc(a["effect_range"])}</p><p>{esc(a["caveat"])}</p>'
                   f'<p><a href="{esc(scope.href)}#sec-hypotheses">Scope evidence and per-family points</a></p></details>')
        return "".join(out)
    out.append(f'<b class="t-{cell["verdict"]}">{cell["verdict"]}</b> at the declared weights')
    if cell.get("sweep_verdict"):
        out.append(f'; fixed-weight sweep reads <b class="t-{cell["sweep_verdict"]}">{cell["sweep_verdict"]}</b>')
    out.append('</summary>')
    if cell["caveats"]:
        out.append('<ol class="cav">' + "".join(f'<li>{esc(text)}</li>' for text in cell["caveats"]) + '</ol>')
    out.append('<table class="ct"><thead><tr><th>condition</th><th>contrast</th><th>estimate</th>'
               '<th>95% interval</th><th></th></tr></thead><tbody>')
    rows = [("head", h) for h in cell["headline"]] + [("", k) for k in cell["contrasts"]]
    for i, (kind, k) in enumerate(rows):
        cid = f'{cell["id"]}-k{i}'
        out.append(f'<tr class="{kind}"><td>{esc(scope.condition_label(k["condition"]))}</td>'
                   f'<td>{esc(k["label"])}{" (declared)" if kind else ""}</td>'
                   f'<td class="n">{_num(k["estimate"], metric)}</td>'
                   f'<td class="n t-{k["verdict"]}">{_interval(k["low"], k["high"], metric)}</td>'
                   f'<td><button type="button" data-open="{cid}">seeds</button></td></tr>')
        a_name = k.get("a_name", "first side")
        b_name = k.get("b_name", "second side")
        b_list = (_seed_list(k["b"], metric) if k["b"] else "")
        if k.get("b_note"):
            b_list += f'<p class="small">{esc(k["b_note"])}</p>'
        out.append(f'<tr class="seedrow" id="{cid}" hidden><td colspan="5"><div class="sides">'
                   f'<div><h4>{esc(a_name)}</h4>{_seed_list(k["a"], metric)}</div>'
                   f'<div><h4>{esc(b_name)}</h4>{b_list}</div></div></td></tr>')
    out.append('</tbody></table></details>')
    return "".join(out)


def _field(value, reason=NOT_RECORDED) -> str:
    return f'<em class="miss">{esc(reason)}</em>' if _null(value) or value == "" else esc(value)


def _run_card_html(card) -> str:
    r = card["row"]
    wandb = ("" if _null(r.wandb_run_id) else
             f'{esc(r.wandb_run_id)} <em class="miss">no link: the run table carries no W&amp;B entity '
             f'or project yet (lane tiered-data)</em>')
    rows = [
        ("run id", f'<code>{esc(card["run_id"])}</code>'),
        ("cohort · train terrain", f'{esc(r.cohort)} · {esc(r.train_terrain)}'),
        ("task · profiles", f'{esc(r.task_id)} · {esc(r.env_profile)} / {esc(r.policy_profile)}'),
        ("site · slurm job", f'{_field(r.site)} · job {_field(r.job_id)}'),
        ("GPU", _field(r.gpu)),
        ("W&amp;B", wandb or _field(None, "no W&B run id in the run table")),
        ("code commit · campaign", _field(None)),
        ("resolved config", _field(None)),
        ("run directory", f'<code>{esc(r.run_dir)}</code>' if not _null(r.run_dir) else _field(None)),
        ("final transitions", "—" if _null(r.transitions) else f'{int(r.transitions):,}'),
    ]
    out = [f'<details class="lvl run" id="{anchor(card["run_id"])}"><summary><span class="tag">run</span>'
           f'{esc(card["label"])} <span class="small">{esc(r.site if not _null(r.site) else "site not recorded")}'
           f' · job {esc(r.job_id)}</span></summary><dl>']
    out += [f'<dt>{k}</dt><dd>{v}</dd>' for k, v in rows]
    out.append('</dl>')
    if card["grid"]:
        out.append('<table class="ct"><thead><tr><th>admitted final evaluation</th>'
                   + "".join(f'<th>row {x}</th>' for x in ROWS) + '</tr></thead><tbody>')
        for condition, metrics in card["grid"].items():
            for metric in (NATIVE_RETURN, CPE):
                values = metrics.get(metric, {})
                out.append(f'<tr><td>{esc(condition)} · {METRIC_NAME[metric]}</td>' + "".join(
                    f'<td class="n">{_num(values.get(x), metric, False)}</td>' for x in ROWS) + '</tr>')
        out.append('</tbody></table>')
        out.append('<details class="lvl proto"><summary><span class="tag">protocol</span>per condition</summary>'
                   '<table class="ct"><thead><tr><th>condition</th><th>protocol</th><th>rows · weights</th>'
                   '<th>episodes</th><th>checkpoint · fingerprints</th><th>correction · source</th></tr></thead><tbody>')
        for condition, p in card["protocol"].items():
            fps = " ".join(f'<code title="{esc(x)}">{esc(x[:10])}</code>' for x in p["fingerprints"])
            cks = " ".join(f'<code title="{esc(x)}">{esc(x[:10])}</code>' for x in p["checkpoints"])
            out.append(f'<tr><td>{esc(condition)}</td><td>{esc(", ".join(p["protocol"]))}</td>'
                       f'<td>{esc(p["rows"])} · {esc(p["row_weights"])}</td><td class="n">{esc(p["episodes"])}</td>'
                       f'<td>{cks}<br>{fps}</td><td>{esc(", ".join(p["correction"]) or "none")} · '
                       f'{esc(", ".join(p["source"]))}</td></tr>')
        out.append('</tbody></table></details>')
    else:
        out.append('<p class="small"><em class="miss">No admitted evaluation rows in either scope\'s input-proof.</em></p>')
    out.append('</details>')
    return "".join(out)


def _supplement_html(supplement: Supplement, files: list[dict]) -> str:
    """Saved values exactly as the JSON holds them; no statistic, no verdict."""
    heads = "".join(f"<th>{esc(item['label'])}<br>{esc(item['action_clip'])}</th>" for item in files)
    out = [f'<section class="panel supplement" id="supp-{esc(supplement.supplement_id)}">'
           f'<p class="kicker">update · {esc(supplement.as_of)}</p><h2>{esc(supplement.title)}</h2>'
           '<ul class="cav">' + "".join(f"<li>{esc(c)}</li>" for c in supplement.caveats) + "</ul>"
           f'<table class="ct"><thead><tr><th>saved key</th>{heads}</tr></thead><tbody>']
    for key in ("diverged",) + SUPPLEMENT_KEYS:
        cells = []
        for item in files:
            value = item["data"].get(key)
            text = ("not in file" if value is None else str(value).lower() if isinstance(value, bool)
                    else f"{float(value):.3f}")
            cells.append(f'<td class="n">{esc(text)}</td>')
        out.append(f"<tr><td><code>{esc(key)}</code></td>{''.join(cells)}</tr>")
    out.append("</tbody></table>")
    out.append(f'<p class="small">Source <code>{esc(supplement.source_dir)}</code>; '
               f'{esc(supplement.attributed_to)}. File sha256 values are in the combined manifest.</p></section>')
    return "".join(out)


# ---------------------------------------------------------------------------
# Contrast-table supplement (kind contrast-table)
# ---------------------------------------------------------------------------

CONTRAST_COLUMNS = ("family", "condition", "row", "metric", "older_iqm", "forward_iqm", "delta",
                    "ci95_low", "ci95_high", "sign")
SIGNS = ("positive", "negative", "includes_zero")


def _sign_of(low, high) -> str:
    """The CSV's sign classes, recomputed from the saved interval."""
    return "positive" if float(low) > 0 else "negative" if float(high) < 0 else "includes_zero"


def contrast_model(supplement: Supplement, items: list[dict], book: HypothesisBook) -> dict:
    """Structure the owner contrast CSV: verdict counts, own-terrain and all equal-row rows.

    Numbers stay as the CSV holds them; the words are the declared `verdict_rule`
    over the saved intervals. The CSV's own sign column must agree with those
    intervals, so no displayed value depends on a derived column.
    """
    contrast = supplement.contrast
    table = next(i["data"] for i in items if i.get("role") == "table")
    evidence = next(i["data"] for i in items if i.get("role") == "evidence")
    missing = [c for c in CONTRAST_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{supplement.supplement_id}: contrast table lacks columns {missing}")
    metrics = [m["metric"] for m in contrast.metrics]
    unknown = sorted(set(table.metric) - set(metrics))
    if unknown:
        raise ValueError(f"{supplement.supplement_id}: metrics outside the declaration: {unknown}")
    rows = table.to_dict("records")
    for r in rows:
        if str(r["sign"]) != _sign_of(r["ci95_low"], r["ci95_high"]):
            raise ValueError(f"{supplement.supplement_id}: sign disagrees with its interval in "
                             f"{r['family']}/{r['condition']}/{r['row']}")
    per_row = [r for r in rows if str(r["row"]) != contrast.equal_row]
    equal = [r for r in rows if str(r["row"]) == contrast.equal_row]
    families = list(dict.fromkeys(r["family"] for r in rows))
    verdicts = []
    for family in families:
        per_metric = {}
        for metric in metrics:
            picked = [r for r in per_row if r["family"] == family and r["metric"] == metric]
            if not picked:
                raise ValueError(f"{supplement.supplement_id}: no row-level intervals for {family}/{metric}")
            per_metric[metric] = dict(
                n=len(picked),
                counts={sign: sum(1 for r in picked if _sign_of(r["ci95_low"], r["ci95_high"]) == sign)
                        for sign in SIGNS},
                word=WORD[interval_class([r["ci95_low"] for r in picked], [r["ci95_high"] for r in picked], book)])
        pooled = [r for r in per_row if r["family"] == family]
        verdicts.append(dict(
            family=family, metrics=per_metric,
            verdict=dict(n=len(pooled),
                         counts={sign: sum(1 for r in pooled if _sign_of(r["ci95_low"], r["ci95_high"]) == sign)
                                 for sign in SIGNS},
                         word=WORD[interval_class([r["ci95_low"] for r in pooled],
                                                  [r["ci95_high"] for r in pooled], book)])))

    def _summaries(picked):
        out = []
        for family in families:
            for condition in dict.fromkeys(r["condition"] for r in picked if r["family"] == family):
                cells = {}
                for metric in metrics:
                    match = [r for r in picked if r["family"] == family and r["condition"] == condition
                             and r["metric"] == metric]
                    if len(match) != 1:
                        raise ValueError(f"{supplement.supplement_id}: {len(match)} rows for "
                                         f"{family}/{condition}/{metric}, expected one")
                    m = match[0]
                    cells[metric] = dict(older=m["older_iqm"], forward=m["forward_iqm"], delta=m["delta"],
                                         low=m["ci95_low"], high=m["ci95_high"])
                out.append(dict(family=family, condition=condition, cells=cells))
        return out

    return dict(verdicts=verdicts, own=_summaries([r for r in equal if r["family"] == r["condition"]]),
                summary=_summaries(equal), evidence=evidence)


def _contrast_table_html(supplement: Supplement, items: list[dict], book: HypothesisBook) -> str:
    """One supplement panel over an owner contrast CSV.

    The verdict table counts the saved intervals; the own-terrain rows and the
    full equal-row table show the saved values. Nothing is computed here beyond
    the declared verdict words and the sign counts.
    """
    out = [f'<section class="panel supplement" id="supp-{esc(supplement.supplement_id)}">'
           f'<p class="kicker">update · {esc(supplement.as_of)}</p><h2>{esc(supplement.title)}</h2>']
    if not items:
        out.append('<p><em class="miss">supplement source not loaded</em></p></section>')
        return "".join(out)
    contrast = supplement.contrast
    model = contrast_model(supplement, items, book)
    formats = {m["metric"]: m["format"] for m in contrast.metrics}
    labels = {m["metric"]: m["label"] for m in contrast.metrics}
    keys = [m["metric"] for m in contrast.metrics]

    def number(metric, value, sign=False):
        return format(float(value), ("+" if sign else "") + formats[metric])

    def interval(metric, low, high):
        return f"[{number(metric, low)}, {number(metric, high)}]"

    stats = model["evidence"]["statistics"]
    low, high = stats["interval"]
    seeds = ", ".join(str(s) for s in model["evidence"]["training_seeds"])
    out.append(
        f'<p class="small">{esc(str(model["evidence"].get("label") or "").capitalize())} comparison, '
        f'{esc(contrast.difference)}. Values are the owner&#x27;s {esc(stats["reducer_version"])} over training '
        f'seeds {esc(seeds)}; {high - low:g}% {esc(stats["resampling_unit"])} bootstrap intervals '
        f'({stats["bootstrap_replicates"]} resamples, analysis seed {stats["analysis_seed"]}). '
        'Counts are positive / negative / includes zero over the row-level intervals (equal-row summaries '
        'excluded); the family verdict pools both metrics. Words are the declared verdict rule above.</p>')
    out.append('<table class="ct"><thead><tr><th>training family</th>'
               + "".join(f'<th>{esc(labels[k])}<br><span class="small">positive / negative / includes zero</span></th>'
                         for k in keys) + '<th>family verdict</th></tr></thead><tbody>')
    for entry in model["verdicts"]:
        cells = "".join(
            f'<td class="n">{esc(entry["metrics"][k]["word"])} '
            f'({entry["metrics"][k]["counts"]["positive"]}/{entry["metrics"][k]["counts"]["negative"]}'
            f'/{entry["metrics"][k]["counts"]["includes_zero"]})</td>' for k in keys)
        v = entry["verdict"]
        out.append(f'<tr><td>{esc(entry["family"])}</td>{cells}<td class="n"><b>{esc(v["word"])} '
                   f'({v["counts"]["positive"]}/{v["counts"]["negative"]}/{v["counts"]["includes_zero"]})'
                   '</b></td></tr>')
    out.append('</tbody></table>')

    def summaries(rows):
        body = "".join(
            f'<tr><td>{esc(r["family"])}</td><td>{esc(r["condition"])}</td>' + "".join(
                f'<td class="n">{number(k, r["cells"][k]["older"])} → {number(k, r["cells"][k]["forward"])}</td>'
                f'<td class="n">{number(k, r["cells"][k]["delta"], True)} '
                f'{interval(k, r["cells"][k]["low"], r["cells"][k]["high"])}</td>'
                for k in keys) + '</tr>' for r in rows)
        return ('<table class="ct"><thead><tr><th>training family</th><th>evaluation condition</th>'
                + "".join(f'<th>{esc(labels[k])}, older → forward</th><th>Δ [95% interval]</th>' for k in keys)
                + f'</tr></thead><tbody>{body}</tbody></table>')

    out.append('<h3>Own terrain, equal-row</h3>' + summaries(model["own"]))
    out.append(f'<details class="lvl"><summary>all conditions, equal-row summaries '
               f'({len(model["summary"])} rows)</summary>{summaries(model["summary"])}</details>')
    out.append('<ul class="cav">' + "".join(f'<li>{esc(c)}</li>' for c in supplement.caveats) + '</ul>')
    if supplement.note:
        out.append(f'<p class="test">{esc(supplement.note)}</p>')
    table_item = next(i for i in items if i.get("role") == "table")
    evidence_item = next(i for i in items if i.get("role") == "evidence")
    out.append(f'<p class="small">Source <code>{esc(supplement.source_dir)}</code>; '
               f'{esc(supplement.attributed_to)}. Files <code>{esc(table_item["path"])}</code> '
               f'({esc(table_item["label"])}) and <code>{esc(evidence_item["path"])}</code> '
               f'({esc(evidence_item["label"])}). Owner report: '
               f'<a href="hub:{esc(contrast.owner_report)}">{esc(contrast.owner_report)}</a>. '
               'File sha256 values are in the combined manifest.</p></section>')
    return "".join(out)


def _scope_table_html(supplement: Supplement, items: list[dict]) -> str:
    """One table per scope with the declared rows and columns, values as saved."""
    spec = supplement.scope_table
    kicker = spec.hypothesis or "check"
    out = [(f'<section class="panel supplement" id="supp-{esc(supplement.supplement_id)}">'
            f'<p class="kicker">{esc(kicker)} · as of {esc(supplement.as_of)}</p><h2>{esc(supplement.title)}</h2>')]
    if supplement.caveats:
        out.append('<ul class="cav">' + "".join(f"<li>{esc(c)}</li>" for c in supplement.caveats) + "</ul>")
    heads = "".join(f"<th>{esc(c['label'])}</th>" for c in spec.columns)
    for item in items:
        frame = item["data"]
        out.append(f'<h3>{esc(item["label"])} · <a href="{esc(item["href"])}#{esc(spec.anchor)}">scope page</a></h3>')
        if frame.empty:
            out.append('<p class="small">No saved row matches this panel in this scope.</p>')
            continue
        out.append(f'<div class="tscroll"><table class="ct"><thead><tr>{heads}</tr></thead><tbody>')
        for record in frame.to_dict("records"):
            cells = []
            for c in spec.columns:
                value = record.get(c["column"])
                if _null(value):
                    text = ""
                elif c.get("format"):
                    try:
                        text = format(float(value), c["format"])
                    except (TypeError, ValueError):
                        text = str(value)
                else:
                    text = str(value)
                cls = ' class="n"' if c.get("format") else ""
                cells.append(f"<td{cls}>{esc(text)}</td>")
            out.append(f"<tr>{''.join(cells)}</tr>")
        out.append("</tbody></table></div>")
    if supplement.note:
        out.append(f'<p class="small">{esc(supplement.note)}</p>')
    out.append(f'<p class="small">Rows of <code>{esc(spec.table)}.csv</code> from each scope folder, read through '
               f'its manifest hash; {esc(supplement.attributed_to)}.</p></section>')
    return "".join(out)


def _november_ppo_html(supplement: Supplement, items: list[dict]) -> str:
    rows = next(item["data"] for item in items if item["role"] == "table")
    heads = ("Condition", "Producer / actor input", "Transitions", "Seeds",
             "Survived to 20 s", "Native task return")
    out = [f'<section class="panel supplement" id="supp-{esc(supplement.supplement_id)}">'
           f'<p class="kicker">descriptive · as of {esc(supplement.as_of)}</p>'
           f'<h2>{esc(supplement.title)}</h2><ul class="cav">']
    out.extend(f'<li>{esc(caveat)}</li>' for caveat in supplement.caveats)
    out.append('</ul><details class="drill"><summary>Saved values by condition</summary>'
               '<div class="tscroll"><table class="ct"><thead><tr>')
    out.extend(f'<th>{heading}</th>' for heading in heads)
    out.append('</tr></thead><tbody>')
    for row in sorted(rows, key=lambda item: item["condition"]):
        cells = (row["condition"], row["cohort"], f'{row["transitions"]:,}',
                 row["training_seeds"], f'{row["survival"]:.1%}', f'{row["native_return"]:.2f}')
        out.append('<tr>' + ''.join(f'<td>{esc(value)}</td>' for value in cells) + '</tr>')
    out.append(f'</tbody></table></div></details><p class="small">{esc(supplement.attributed_to)}. '
               'The combined manifest pins <code>november-ppo.csv</code> and '
               '<code>november-ppo-evidence.json</code>.</p></section>')
    return "".join(out)


def _supplement_panel(supplement: Supplement, items: list[dict], book: HypothesisBook) -> str:
    if supplement.kind == "contrast-table":
        return _contrast_table_html(supplement, items, book)
    if supplement.kind == "scope-table":
        return _scope_table_html(supplement, items)
    if supplement.kind == "november-ppo":
        return _november_ppo_html(supplement, items)
    return _supplement_html(supplement, items)


def _cell_fold(panel, cells) -> str:
    """The panel's cell rows behind one closed toggle, so the grids sit alone under the statement.

    The wrapper keeps class `drill` and the rows stay its direct children: the selector's
    `:checked ~ .drill > [data-arm]` rules and the hash-open walk in tiers.js rely on both.
    """
    count = f"{len(cells) // len(panel.arms)} per arm" if panel.selector else str(len(cells))
    return (f'<details class="drill"><summary>cells ({count})</summary>'
            + "".join(_cell_detail(c, i) for i, c in enumerate(cells)) + '</details>')


def chapters(model: Model) -> list[tuple[str, str, str, str]]:
    """(anchor, id, title, hover text) per page section, in page order."""
    out = [(f'panel-{p.panel_id.lower()}', p.hypothesis or "check", p.title,
            model.hypotheses.get(p.hypothesis or "", "")) for p in model.grid.panels]
    out += [(f'supp-{s.supplement_id}',
             (s.scope_table.hypothesis or "check") if s.kind == "scope-table" else "update",
             s.title, f"as of {s.as_of}") for s in model.grid.supplements]
    out.append(("runs", "runs", "Run register", "one card per run"))
    return out


def render_nav(model: Model) -> str:
    """The sticky chapter bar: one link per panel, supplement and the run register."""
    links = "".join(
        f'<a href="#{esc(href)}" title="{esc(hover)}"><b>{esc(cid)}</b> {esc(title)}</a>'
        for href, cid, title, hover in chapters(model))
    return f'<nav class="chapters" aria-label="hypotheses">{links}</nav>'


def _ppo_columns(model: Model, panel: Panel) -> str:
    """Place the two PPO verdicts next to the unchanged Base cells."""
    by_cell = {}
    for row in model.ppo_verdicts:
        by_cell.setdefault(row["cell_id"], []).append(row)
    out = [
        '<p class="small">Words use the same bootstrap interval rule as Base. '
        'Exact two-sided IQM permutation and Holm are sensitivity checks, in separate PPO families '
        'per scope and metric. With three independent seeds per side, the minimum exact p is 0.10. '
        'The 983M PPO comparison is not budget-matched.</p>',
        '<div class="tscroll"><table class="ct"><thead><tr><th>Student</th><th>Scope</th>'
        '<th>Metric</th><th>vs Base</th><th>vs PPO 150M</th><th>vs PPO 983M</th>'
        '</tr></thead><tbody>',
    ]
    for cell in model.cells:
        if cell["panel"] is not panel:
            continue
        metric = cell["metric"]
        out.append(f'<tr><th scope="row">{esc(student_label(cell["student"]))}</th>'
                   f'<td>{esc(cell["scope"].label)}</td><td>{esc(METRIC_NAME[metric])}</td>'
                   f'<td>{_cell_tile(cell)}</td>')
        for row in by_cell[cell["id"]]:
            word = row["ppo_verdict"]
            out.append(f'<td><div class="cell v-{esc(word)}"><span class="word">{esc(WORD[word])}</span>'
                       f'<span class="num">{_num(row["estimate"], metric)} '
                       f'<small>{_interval(row["ci95_low"], row["ci95_high"], metric)}</small></span>'
                       f'<span class="why">exact p={row["exact_permutation_p"]:.2f}; '
                       f'Holm p={row["holm_p"]:.2f}</span></div></td>')
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return "".join(out)


def render(model: Model) -> str:
    grid, book = model.grid, model.book
    out = []
    for panel in grid.panels:
        wording = model.hypotheses.get(panel.hypothesis or "")
        out.append(f'<section class="panel{" has-sel" if panel.selector else ""}" id="panel-{esc(panel.panel_id.lower())}">'
                   f'<p class="kicker">{esc(panel.hypothesis or "check")}</p><h2>{esc(panel.title)}</h2>')
        if wording:
            out.append(f'<p class="lede">{esc(wording)}</p>')
        if panel.selector:
            out.append(_selector_style(panel) + _selector_controls(panel))
        if panel.panel_id == "H1" and model.ppo_verdicts:
            out.append(_ppo_columns(model, panel))
            out.append(_cell_fold(panel, [c for c in model.cells if c["panel"] is panel]) + '</section>')
            continue
        out.append('<div class="grids">')
        for student in panel.students:
            caption = student_label(student) if panel.panel_id != "H2" else "TruDi − Gaussian"
            out.append(f'<figure class="grid"><figcaption>{esc(caption)}</figcaption>'
                       '<table class="two"><thead><tr><th></th>'
                       + "".join(f'<th>{METRIC_NAME[m]}</th>' for m in grid.metrics) + '</tr></thead><tbody>')
            for scope_id in grid.scopes:
                scope = model.scopes[scope_id]
                out.append(f'<tr><th scope="row">{esc(scope.label)}</th>')
                for metric in grid.metrics:
                    cells = [c for c in model.cells if c["panel"] is panel and c["student"] == student
                             and c["scope"] is scope and c["metric"] == metric]
                    if not panel.selector:
                        out.append(f'<td>{_cell_tile(cells[0])}</td>')
                        continue
                    out.append('<td>' + "".join(
                        f'<div class="variant a-{esc(c["arm"])} w-{view}">'
                        f'{_cell_tile(c) if view == "pooled" else _terrain_tiles(c)}</div>'
                        for c in cells for view in VIEWS) + '</td>')
                out.append('</tr>')
            out.append('</tbody></table></figure>')
        out.append('</div>')
        out.append(_cell_fold(panel, [c for c in model.cells if c["panel"] is panel]) + '</section>')
    legend = " · ".join(f'<b>{esc(c.class_id)}</b> {esc(c.legend)}' for c in book.classes)
    out.insert(0, f'<p class="legend">{legend} <b>awaiting runs</b> the runs are declared but not trained or '
                  'harvested yet; no verdict. <b>not computed</b> / <b>not evaluated</b>: the reason is in the cell. '
                  'The square strip is the fixed-weight sweep, one square per condition. '
                  'Superscripts mark caveats; hover for the text or open the cell.</p>')
    out += [_supplement_panel(s, model.supplements.get(s.supplement_id, []), book) for s in grid.supplements]
    out.append('<section class="panel" id="runs"><h2>Run register</h2>'
               '<p class="small">One card per run, shared by every contrast that uses it. Values are the '
               "admitted final-checkpoint evaluations from each scope's input-proof.</p>")
    out += [_run_card_html(card) for card in model.run_cards]
    out.append('</section>')
    return "\n".join(out)
