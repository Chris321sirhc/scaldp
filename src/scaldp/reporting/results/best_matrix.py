"""Build a review-only comparison matrix from published cells and saved PPO evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from ...analysis.hashing import sha256_file
from ...analysis.results.schema import Scope
from ...analysis.results.scope import load_scope
from ...analysis.results.seed_values import final_seed_values, summarize
from ...analysis.results.selection import read_selection
from ...analysis.results.table import ScopedTable, load_run_table
from .bundle import Bundle
from .page import render_page
from .sections.matrix import METRICS, RUN_ORDER, esc, metric_matrix

ROOT = Path(__file__).resolve().parents[4]
SCOPE_PATH = ROOT / "configs/results/scopes/no-slopes.yaml"
SELECTION_PATH = ROOT / "configs/results/selection.yaml"
METRIC_KEYS = tuple(metric for metric, *_ in METRICS)
TEACHER_PRODUCTION = "docs/reports/2026-10-18-go2-fwdscan-experts"
TEACHER_REFERENCE_SPEC = "eval/configs/comparisons/go2-fwdscan-final-reference.yaml"
TEACHER_SOURCE = "http://PRIVATE_GIT_HOST_PLACEHOLDER:3000/ChrisMitSchmiss/scaldp/src/commit/ef956d8d3661f744cab3ef3db3a264018f6dace3/"
# Label, cohort, exact checkpoint clock, number of seeds, and evaluation array.
PPO = (
    ("Depth PPO · 150M (budget-matched)", "ppo-depth-kisski", 150_208_512, 3, "9242088"),
    ("Depth PPO · 983M", "ppo-depth-kit", 983_040_000, 3, "9247533"),
    ("Scan PPO · 150M (terrain-scan context)", "ppo-scan-even", 150_208_512, 5, "9232833"),
)


def raw_iqm_picks(cells, headline_condition):
    """Pick the highest raw headline IQM per metric; exact ties take smaller λ."""
    headline = cells.loc[cells.condition == headline_condition]
    picks = {}
    for student, arm in RUN_ORDER:
        for metric in METRIC_KEYS:
            key = (student, arm, metric)
            if arm == "zero":
                picks[key] = 0.0
                continue
            group = headline.loc[(headline.student == student) & (headline.arm == arm)
                                 & (headline.metric == metric)]
            if group.empty or group[["lambda", "iqm"]].isna().any().any():
                raise ValueError(f"missing headline weight or IQM for {key}")
            ordered = group.sort_values(["iqm", "lambda"], ascending=[False, True])
            picks[key] = float(ordered["lambda"].iloc[0])
    return picks


def selected_rows(frame, picks, *, weight_column):
    """Keep only the selected student weight in each metric across conditions."""
    keep = [picks.get((student, arm, metric)) == weight
            for student, arm, metric, weight in zip(frame.student, frame.arm, frame.metric,
                                                     frame[weight_column])]
    return frame.loc[keep]


def _selection_notes(frame, weights, picks, scope):
    notes = []
    for (student, arm, metric), winner in picks.items():
        if arm == "zero":
            continue
        declared = weights[student][arm]
        rows = frame.loc[(frame.student == student) & (frame.arm == arm)
                         & (frame.metric == metric) & (frame.condition == scope.headline_condition)]
        choices = rows.selected_lambda.drop_duplicates()
        if (len(choices) != 1 or not rows.status.eq("available").all()
                or not rows.headline_lambda.eq(declared).all() or choices.isna().any()):
            raise ValueError(f"inconsistent published D7.3 selection: {student}/{arm}/{metric}")
        tie_break = float(choices.iloc[0])
        if winner != declared or winner != tie_break:
            notes.append(dict(student=student, arm=arm, metric=metric, declared=declared,
                              highest_iqm_weight=winner, d7_3_weight=tie_break))
    return notes


def _ppo_rows(frames, scope, table_path, table_sha256, teachers):
    runs = frames["runs"].loc[lambda f: f.cohort.isin([cohort for _, cohort, *_ in PPO])].copy()
    clocks = {cohort: clock for _, cohort, clock, *_ in PPO}
    for _, cohort, _, size, _ in PPO:
        if sorted(runs.loc[runs.cohort == cohort, "seed"].tolist()) != list(range(size)):
            raise ValueError(f"wrong seed roster for {cohort}")
    # Project the PPO identities into the final-seed reducer without treating them
    # as student Base rows. In particular KISSKI's replay clock is not its train end.
    runs = runs.assign(student=runs.cohort, arm="ppo", transitions=runs.cohort.map(clocks))
    runs["lambda"] = 0.0
    evals = frames["evals"].merge(runs[["run_id", "transitions"]], on=["run_id", "transitions"])
    evals = evals.loc[evals.condition.isin(scope.conditions) & evals.metric.isin(METRIC_KEYS)]
    n = len(scope.rows)
    if (not evals.declared_rows.map(lambda rows: tuple(rows) == tuple(scope.rows)).all()
            or not evals.declared_row_weights.map(lambda weights: tuple(weights) == (1 / n,) * n).all()
            or not evals.requested_count.eq(200).all()):
        raise ValueError("PPO evidence does not match the declared equal-row, 200-episode grid")
    summary_inputs = {}
    for path, digest in evals[["summary_path", "summary_sha256"]].drop_duplicates().itertuples(index=False):
        _pin(Path(path), summary_inputs, digest)
    st = ScopedTable(runs, evals, frames["histories"], replace(scope, cohorts=tuple(clocks)),
                     table_sha256, str(table_path), str(SCOPE_PATH))
    seeds = final_seed_values(st, METRIC_KEYS)
    refused = seeds.loc[seeds.status != "available", ["run_id", "condition", "metric", "reason"]]
    if not refused.empty:
        raise ValueError(f"PPO grid refused:\n{refused.to_string(index=False)}")
    pooled = summarize(seeds)
    seed_values = seeds.groupby(["cohort", "condition", "metric"], sort=False)
    references = teachers.loc[teachers.terrain_row == "equal-row mean"].set_index(["condition", "metric"])
    result = []
    for row in pooled.to_dict("records"):
        condition, metric = row["condition"], row["metric"]
        group = seed_values.get_group((row["cohort"], condition, metric)).sort_values("seed")
        result.append({"scope_id": scope.scope_id, "student": row["cohort"], "arm": "ppo",
                       "lambda": None, "condition": condition, "metric": metric,
                       **{f"seed{i}": float(value) for i, value in zip(group.seed, group.value)},
                       **{key: row[key] for key in ("iqm", "ci95_low", "ci95_high", "unit",
                                                   "valid_observations", "requested_observations")},
                       "delta_vs_zero": None, "teacher_value": float(references.loc[(condition, metric), "value"])})
    return result, seeds, summary_inputs


@dataclass
class BestMatrixSection:
    students: pd.DataFrame
    ppo: list[dict]
    teachers: pd.DataFrame
    notes: list[dict]
    section_id = "sec-matrix"

    def render(self, bundle, claims):
        out = ['<h2>4. Comparison matrix</h2>',
               '<p>Base plus the highest-IQM weight for each student and arm in each metric, alongside three PPO baselines.</p>',
               '<details class="minor"><summary>How to read the cells and choose the weights</summary>',
               '<p>One dot per training seed; the tick marks seed IQM. Each seed averages the saved '
               'means equally across rows 0, 3, 6 and 9. The teacher row uses the same routed '
               'forward-scan reference as the live no-slopes matrix. Δ compares an arm with Base '
               'for the same student. PPO has no such Base, so its Δ is blank. The scan PPO uses '
               'a terrain scan, not monocular depth.</p>',
               '<p>Each panel picks the highest raw IQM on mixed (no slopes) for its own metric '
               '(smaller λ on an exact tie). That λ stays fixed across all four conditions. '
               'D7.3 instead picks the smallest λ whose interval overlaps the raw winner’s interval. '
               'The declared weights remain the headline choices in the live report.</p>']
        if self.notes:
            out.append('<ul>')
            for note in self.notes:
                label = next(label for metric, _, label, _ in METRICS if metric == note["metric"])
                student = "TruDi" if note["student"] == "trudi" else "Gaussian"
                out.append(f'<li>{student} {esc(note["arm"].upper())}, {esc(label)}: shown '
                           f'λ = {note["highest_iqm_weight"]:g}; declared λ = {note["declared"]:g}; '
                           f'D7.3 λ = {note["d7_3_weight"]:g}.</li>')
            out.append('</ul>')
        out.extend(['</details>', '<div class="lswitch mswitch" role="radiogroup" aria-label="matrix metric">'])
        for _, key, label, _ in METRICS:
            checked = ' checked' if key == 'nr' else ''
            out.append(f'<input type="radio" name="mmetric" id="mm-{key}"{checked}>'
                       f'<label for="mm-{key}">{label}</label>')
        for metric, key, _, _ in METRICS:
            comparators = [(label, {r["condition"]: ([r[f"seed{i}"] for i in range(size)], r["iqm"])
                                    for r in self.ppo if r["student"] == cohort and r["metric"] == metric})
                           for label, cohort, _, size, _ in PPO]
            out.append(f'<div class="mview mv-{key}">'
                       + metric_matrix(bundle, self.students, self.teachers, metric, comparators=comparators)
                       + '</div>')
        out.append('</div><p class="test"><strong>Routed teacher reference:</strong> '
                   '500,072,448 training transitions per specialist. '
                   'The production roster had three seed slots per terrain (0, 1 and 2); '
                   'the reference evaluates one fixed ensemble: stairs s1, rough s1, '
                   'waves s0 and slopes s2. Training-seed interval: not available. '
                   'The saved reference uncertainty covers evaluation trials, not independent '
                   'retrainings of the ensemble. '
                   f'<a href="{TEACHER_SOURCE}{TEACHER_PRODUCTION}/README.md#production-and-selection">Expert production</a> · '
                   f'<a href="{TEACHER_SOURCE}{TEACHER_REFERENCE_SPEC}">Routed evaluation spec</a>.</p>'
                   '<p class="test"><a href="matrix-cells.csv">Matrix cells (CSV)</a> · '
                   '<a href="combination-matrix.csv">Seed values (CSV)</a> · '
                   '<a href="manifest.json">Provenance</a></p>')
        return ''.join(out)


def _pin(path, inputs, expected=None):
    actual = sha256_file(path)[0]
    if expected is not None and actual != expected:
        raise ValueError(f"input hash mismatch: {path}")
    inputs[str(path.resolve())] = actual


def _write_table(out, name, source, subset, new_rows, extra_fields=()):
    # Carry the exact field encodings of existing rows (including float spelling).
    lines = source.read_bytes().splitlines()
    data = pd.read_csv(source, float_precision="round_trip")
    if len(lines) != len(data) + 1:
        raise ValueError(f"expected one physical line per CSV record: {source}")
    fields = [*data.columns, *extra_fields]
    suffix = b"," * len(extra_fields)
    sink = io.StringIO(newline="")
    writer = csv.DictWriter(sink, fields, lineterminator="\n")
    writer.writerow(dict(zip(fields, fields)))
    writer.writerows(new_rows)
    header, _, tail = sink.getvalue().encode().partition(b"\n")
    csv_path = out / f"{name}.csv"
    with csv_path.open("wb") as stream:
        stream.write(header + b"\n")
        for i in subset.index:
            stream.write(lines[i + 1] + suffix + b"\n")
        stream.write(tail)
    written = csv_path.read_bytes().splitlines()
    if any(written[i + 1] != lines[index + 1] + suffix for i, index in enumerate(subset.index)):
        raise ValueError(f"published {name} field bytes changed")
    values = pd.read_csv(csv_path, float_precision="round_trip")
    records = values.astype(object).where(values.notna(), None).to_dict("records")
    _json(out / f"{name}.json", {"rows": records})
    return len(subset)


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build(live, ppo_table, ppo_sha256, november_manifest, out):
    inputs = {}
    release_path = live / "manifest.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if (release["scope_id"] != "no-slopes" or not release["checks"]
            or not all(release["checks"].values())):
        raise ValueError("expected a verified published no-slopes package")
    _pin(release_path, inputs)
    _pin(SCOPE_PATH, inputs, release["scope_sha256"])
    _pin(SELECTION_PATH, inputs)
    _pin(november_manifest, inputs)
    for path in (f"{TEACHER_PRODUCTION}/production-runs.json", f"{TEACHER_PRODUCTION}/selection-partial.json",
                 f"{TEACHER_PRODUCTION}/README.md", TEACHER_REFERENCE_SPEC):
        _pin(ROOT / path, inputs)
    assets = Path(__file__).with_name("assets")
    for path in (assets / "style.css", assets / "switches.js", ROOT / "configs/results/claims.yaml"):
        _pin(path, inputs)
    declared = {entry["path"]: entry["sha256"] for entry in release["outputs"]}
    for name in ("matrix-cells", "combination-matrix", "teacher-reference", "lambda-selection"):
        path = live / f"{name}.csv"
        _pin(path, inputs, declared[path.name])

    def read(name):
        return pd.read_csv(live / f"{name}.csv", float_precision="round_trip")

    scope: Scope = load_scope(SCOPE_PATH)
    weights = read_selection(SELECTION_PATH)["weights"]
    cells = read("matrix-cells")
    picks = raw_iqm_picks(cells, scope.headline_condition)
    notes = _selection_notes(read("lambda-selection"), weights, picks, scope)
    students = selected_rows(cells, picks, weight_column="lambda")
    if len(students) != len(RUN_ORDER) * len(scope.conditions) * len(METRIC_KEYS):
        raise ValueError("published student selection does not contain all matrix cells")
    combinations = selected_rows(read("combination-matrix"), picks, weight_column="weight")
    if len(combinations) != 3 * len(students):
        raise ValueError("published student selection does not contain three seeds per cell")
    teachers = read("teacher-reference")
    frames = load_run_table(ppo_table, ppo_sha256)
    inputs[str(ppo_table.resolve())] = ppo_sha256
    ppo, ppo_seeds, summary_inputs = _ppo_rows(frames, scope, ppo_table, ppo_sha256, teachers)
    inputs.update(summary_inputs)
    ppo_combinations = [{"run_id": r.run_id, "student": r.cohort, "arm": "ppo", "weight": None,
                         "seed": r.seed, "condition": r.condition, "metric": r.metric, "value": r.value,
                         "status": r.status, "source": r.summary_paths, "scope_id": r.scope_id}
                        for r in ppo_seeds.itertuples(index=False)]

    out.mkdir(parents=True, exist_ok=False)
    n_cells = _write_table(out, "matrix-cells", live / "matrix-cells.csv", students, ppo,
                           ("seed3", "seed4", "valid_observations", "requested_observations"))
    n_seeds = _write_table(out, "combination-matrix", live / "combination-matrix.csv",
                           combinations, ppo_combinations)
    render_page(Bundle(live, {}, scope), out / "index.html",
                sections=[BestMatrixSection(students, ppo, teachers, notes)], title="Selected weights and PPO baselines")
    counts = [dict(cohort=cohort, eval_array=array, transitions=clock, seeds=size,
                   attempts=size * len(scope.conditions) * len(scope.rows),
                   matrix_cells=sum(row["student"] == cohort for row in ppo),
                   valid_by_metric={metric: int(ppo_seeds.loc[(ppo_seeds.cohort == cohort)
                                                              & (ppo_seeds.metric == metric),
                                                              "valid_observations"].sum())
                                    for metric in METRIC_KEYS})
              for _, cohort, clock, size, array in PPO]
    manifest = {"schema_version": "results-best-matrix-manifest/v1", "scope_id": scope.scope_id,
                "inputs": dict(sorted(inputs.items())),
                "outputs": {p.name: sha256_file(p)[0] for p in sorted(out.iterdir())},
                "student_cell_records_byte_exact": n_cells, "student_seed_records_byte_exact": n_seeds,
                "ppo_summary_count": len(summary_inputs), "ppo_counts": counts, "selection_notes": notes}
    _json(out / "manifest.json", manifest)
    # A checksum file cannot include its own digest; this receipt pins the manifest.
    digest = hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
    print(f"{digest}  {out / 'manifest.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True, help="published no-slopes package")
    parser.add_argument("--ppo-table", type=Path, required=True, help="trusted verified November-only run table")
    parser.add_argument("--ppo-sha256", required=True, help="expected digest of the trusted pickle")
    parser.add_argument("--november-manifest", type=Path, required=True, help="manifest used to build that table")
    parser.add_argument("--out", type=Path, required=True, help="fresh review candidate directory")
    args = parser.parse_args()
    build(args.live, args.ppo_table, args.ppo_sha256, args.november_manifest, args.out)


if __name__ == "__main__":
    main()
