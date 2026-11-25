# Results pipeline contracts

The results pipeline turns the saved run table into the thesis results page.
The hub plan `planning/plans/2026-10-30-results-pipeline-plan.md` (H-R2) owns the
architecture and the package split. This page documents what package F0 put in
code and the choices F0 made where the plan left one open. A change to anything
here goes to the controller as a change request against F0.

## Where things live

| Concern | Module |
|---|---|
| Run-table v2 columns, scope dataclass, declared-input parsers, claim predicates | `src/scaldp/analysis/results/schema.py` |
| Scoped accessor, `group_frame`, `corrected_evals`, pickle loader | `src/scaldp/analysis/results/table.py` |
| Exact regression helper | `src/scaldp/analysis/results/regression.py` |
| Synthetic run-table/v2 for unit tests | `src/scaldp/analysis/results/synthetic.py` |
| Published file names and their 10-27 counterparts | `src/scaldp/analysis/results/naming.py` |
| The eleven `results_*` specs | `src/scaldp/analysis/registry_results.py` |
| Run-table request mode | `request.py` (`RunTableInput`), `runner.py` |

## Run table v2

`RUN_COLUMNS_V2` adds `cohort`, `train_terrain`, `inputs_ablation` and
`spawn_regime` to the v1 run columns. `EVAL_COLUMNS_V2` adds `correction`. F1
fills them from manifest metadata; F0 only fixes the names and the rules.

- The four run fields are non-null strings on every row. Pointer rows carry
  `cohort = "historical-pointer"` and `"not-recorded"` for the other three.
- `spawn_regime` is how the run was trained. Every run so far trained with
  `"default"`: the pinned mjlab reset, no spawn rule.
- `correction` is the spawn-rule id the scoring record applied to an eval cell,
  today `waves_surface_lift_v1` or None. It is an eval property. The hub's 10-27
  `rows.json` field called `spawn_regime` maps here, not to the run column.
- `student`, `arm` and `lambda` are non-null on analysed cohorts
  (`scope.cohorts`). Context cohorts (teacher, experts, pointers) may leave them
  null and never enter a `GROUP_KEYS` grouping.

Metric keys and units are the logging authority's keys verbatim
([logging-authority.md](logging-authority.md)). `run_id` passes from the table
into every artifact and into the runner's synthesized selection unchanged
([run-naming-convention.md](run-naming-convention.md)).

## Reading the table in an analysis

```python
from scaldp.analysis.results.table import corrected_evals, group_frame, scoped, table_inputs

def run(ctx):
    st = scoped(ctx)                  # UnavailableError outside a run-table request
    evals = corrected_evals(st)       # never st.evals
    runs = st.runs.loc[st.runs["cohort"].isin(st.scope.cohorts)]
    for key, group in group_frame(runs):   # refuses null keys, dropna=False
        ...
```

`corrected_evals` drops every cell of a condition named in
`scope.required_corrections` whose `correction` is not the required id, and
lists the dropped cells in `attrs["uncorrected_dropped"]`. A static test in
`tests/results/test_contracts.py` fails if a module under `analysis/results/`
(other than `table.py`) or any `analyses/results_*.py` touches an `.evals`
attribute.

The dated publication scopes declare `legacy_checks.campaign_provenance` per
corrected condition. `hash_manifests` lists hub-relative glob patterns for the
campaign's recorded path-to-sha256 JSON manifests; only summary entries count.
For campaigns without hash manifests, `grids` lists hub-relative grid patterns:
the grid must name the required spawn rule, and its checkpoint/cell inventory
identifies the canonical summaries whose bytes are hashed. Missing evidence
refuses the check.

The two TruDi campaign checks require the staged summary's actual hash, its
declared hash, campaign membership, and a matching path/hash/condition in the
corrected scoped table. They explicitly require the correction tag even for a
native H1a cell. Byte-identical summaries may be rebound under any root; a
directory name alone proves nothing. Counts and owner-receipt checks still
apply independently.

## Run-table requests

A request names either a selector or a `RunTableInput(path, sha256, scope)`,
never both. A run-table request may name only analyses whose spec requires the
`run_table` capability; a selection request may name none of them. The runner:

1. checks the pickle's sha256 before unpickling and refuses any frame whose
   `schema_version` is not `run-table/v2`;
2. loads the scope through `results/scope.py` (package F2) and applies it;
3. puts the `ScopedTable` in `ctx.prepared["__run_table__"]`;
4. synthesizes a `Selection` from the scoped runs (no sources), so the output
   root check, `selected-runs.json` and `analyses.json` work unchanged;
5. hashes the request over analyses, parameters, options, the table and scope
   paths and hashes, and the output dir;
6. records the pickle and the scope file as each artifact's provenance inputs.
   Per-cell evidence lives in the run table and in A11's `input-proof`.

`results/scope.py` implements scope loading and filtering for run-table requests.

Each `results_*` analysis dispatches lazily: `runner_for` imports
`analyses/<name>.py` on first use. A declared module that has not landed raises
`RequestError("analysis '<name>' is declared, not implemented")`.

## Decisions F0 made

The plan left these open. Each is binding like the rest of §3.

1. **`Scope` lives in `schema.py`**, with a strict `parse_scope(mapping, sha256)`.
   F2's `scope.py` adds `load_scope` (read, hash, `parse_scope`) and
   `apply_scope`, and may re-export `Scope` and `ScopeError`. The runner and RN1
   can then use the dataclass before F2 lands. `context_cohorts` may be an empty
   list; every other list must be non-empty, null-free and without repeats.
2. **Declared-input parsers live in `schema.py`**: `parse_contrasts`,
   `parse_hypotheses`, `parse_status` (and `read_*` for files). They refuse
   unknown and missing keys. A3's `load_contrasts` is a thin wrapper over
   `read_contrasts`. A declared hypothesis row (`declared: true`) must carry all
   six answer columns and nothing derived. Status `job_id` values must be quoted
   strings.
3. **Spec classes are passed in.** `registry_results.results_specs(AnalysisSpec,
   ArtifactSpec)` builds the specs, and `registry.py` merges them. That keeps
   the boundary checker free of a registry import cycle.
4. **Lazy dispatch uses one static import per analysis** (`_results_module`
   in `analyses/__init__.py`), plus a `find_spec` check for "declared, not
   implemented". A computed `importlib` target would need a reviewed
   boundary exception.
5. **Artifacts:** every table is JSON (`analysis-metrics/v1`) plus CSV, both
   required. `statistics-settings` and `curve-comparability` are JSON only.
   Figures (`difficulty-effects`, `curves-trudi`, `curves-gaussian`) are PNG plus
   SVG and not required. `results_telemetry` adds `telemetry-sources` and
   `results_inventory` adds `input-proof` (plan §3.8). Column lists for the
   artifacts without a 10-27 counterpart are `schema.ARTIFACT_COLUMNS`.
6. **Regression helper:** `ignore` may name only the path columns `source`,
   `summary_paths` and `source_line`. Columns used in `where` are dropped after
   filtering. Both sides must then have the same column set.
7. **Published names:** `<artifact_id>[-<suffix>].<media>`, with
   `diagnostic-histories` as `.csv.gz`. `naming.LEGACY_NAMES` maps each published
   file to the 10-27 file or files it replaces; merged per-student files map to
   two.
8. **Synthetic table:** the zero arm has λ 0 only, so the fixture has
   2 students × (1 + 2 + 2) λ-arm cells × 3 seeds = 30 runs, plus one blind run,
   one teacher attempt and one pointer row. Values come from
   `synthetic.synthetic_value`, so tests recompute expectations instead of
   reading them back.
9. **The selection path never imports `results/`.** `RUN_TABLE_CAPABILITY`,
   `RUN_TABLE_KEY` and the two default metric keys are defined in
   `registry_results.py`, which `registry`, `request` and `runner` import, and
   `results.schema` re-exports them. The runner imports `results.table` only
   for a run-table request.
10. **Dry run** of a run-table request loads and scopes the table and reports
   the synthesized runs. It runs no analysis.

## Legacy publication validation

`reporting/results/legacy_checks.py` evaluates the 108 stable legacy names from
staged exports before the publisher replaces its destination. The scope YAML's
optional `legacy_checks` mapping declares expected counts, per-condition harvest
paths and independent reference files. The full and no-slopes scopes both declare
this contract. Scopes without it record the dated checks as not applicable and
make no legacy parity claim.

The validator resolves old filenames through `results/naming.py::LEGACY_NAMES`.
It filters merged curve tables by student and teacher rows by native-return
metric. Owner admissions come from `input-proof.csv`, joined to each final or
curve cell by run, checkpoint, condition, row and summary hash. Hash checks read
the original source bytes; the telemetry check streams every thousandth exported
diagnostic row and compares its source-line value.

The manifest records each name as `evaluated` or `not_applicable`, with a reason
for each omission. A failed assertion raises `ValueError` naming every failed
check; count failures include observed and expected values. The CLI also emits
the complete coverage record on refusal. Legacy campaign receipt `source_id`
labels and the Markdown-only line-prefix grammar have no successor assertion;
report completeness and stale-marker checks inspect visible `index.html` text.
The separate 10-26 contrast and full-scope teacher references remain independent
comparison inputs. The validator never reads the 10-27 collection exports.

`historical-run-register` carries the October 27 structural snapshot, including
its original citations. Those line numbers refer to the inventory at collection
time. Regenerating the live inventory may move or remove rows; it does not
change the historical export or re-admit any run as scored evidence.

## Tests

`tests/results/test_contracts.py` and `tests/results/test_runner_run_table.py`
run on the synthetic table under both unittest and pytest. Regression tests in
later packages carry `@pytest.mark.results_regression` and skip unless
`SCALDP_RUN_TABLE` and `SCALDP_RESULTS_BASELINE` are set
(`results.regression.regression_paths()`). `tests/results/conftest.py` puts a
test-only stand-in for `results.scope` in place until F2 lands. Once the real
module exists, it uses that.

The promoted tiered-page tests use the run table pinned by the live scope
manifests. The terrain-word check selects Return rows from the two-metric H1a.1
table. The navigation check enables the November PPO chapter, as the promoted
page does.

The 10-27 collection regressions declare their cohort boundary in
`tests/results/conftest.py::COLLECTION_COHORTS`: final-42, teacher-reference,
fwdscan-experts and historical-pointer. H1a and blind runs remain covered by
their own tests and the full publication checks; they do not enter historical
inventory comparisons. Filtering uses cohort labels, not baseline run IDs,
so an extra or missing run within a declared cohort still fails.

Row-metric references retain exact values, fingerprints and summary hashes.
Their summary locations resolve from the input run table by run, checkpoint,
condition, terrain row, metric and unchanged summary digest. A relocation can
pass; different content or a missing cell cannot. Pending-register expectations
come from `configs/results/status.yaml`, which owns the declared transitions,
not the superseded 10-27 pending wording.

For worktree checks, set `PYTHONPATH` to that worktree's `src` and supply the
native assets through `SCALDP_NATIVE_ROOT`. The architecture anchor tests expect
that root at the worktree's `unitree_rl_mjlab`; a local directory with `src`
linked to the main checkout's native `src` supplies the existing assets without
changing the main checkout.

## Declared headline choices and H1a (H-R5)

`configs/results/selection.yaml` owns Chris's dated headline weights, rationale,
80% teacher-return threshold and the TruDi H1b weight-sensitive annotation
on the headline condition in each scope.
`results_lambda_selection` retains the automatic sweep's `selected_lambda` and
adds `headline_lambda`; the page displays both. `results_verdicts` exports
`headline-contrasts` with run IDs alongside the computed headline answers.
Teacher contrasts bootstrap student training seeds and include the teacher's
trial uncertainty (H-R12). Each teacher row's standard error is
`population_sd / sqrt(valid_count − 1)`; the equal-row mean's is
`sqrt(Σ SE²) / rows`, and `teacher-reference` carries both as `trial_se`.
`seed_statistics.bootstrap_iqm_minus_reference_ci` subtracts an independent
normal draw of the teacher mean from each seed-bootstrap replicate (a
parametric resample, second generator seeded `ANALYSIS_SEED + 1`). The point
estimate is unchanged.

H1a admission reads `recipe_parameters.scope/family` and checks the saved
singleton terrain and grid condition. `h1a-72` stays a context cohort in the
published scopes so the original fixed-weight tables never pool training
terrains. H1a.1 compares four-terrain minus single-terrain returns per family,
student and arm, requiring available seeds 0/1/2 at equal training budgets.
Missing seeds produce an unavailable row. The direct performance contrast does
not isolate a diversity mechanism. H1a's own-family evaluation retains its
singleton contract; required mixed-suite corrections still gate transfer cells.
The H1a.1, H1a.2 and teacher-vs-student rows export a CPE twin beside each
return row through the same contrast and methods (the teacher twin keeps the
H-R12 trial SE for its own metric); a seed table without CPE keeps the
return-only artifact.

Sample-efficiency verdicts describe the ordering of owner group-IQM return-curve
crossings at the declared threshold. Earlier KD crossings support the direction;
later crossings are against; ties and unordered censoring are inconclusive.
A crossing precedes a censored comparator only within that comparator's observed
window. Seed crossing times stay null when censored. These are descriptive
checkpoint-grid verdicts, without a crossing-time interval or survival model.
The Gaussian scratch common-window restriction remains in effect.

## H1a.2: disagreement against teacher-loss gain (H-R12)

`configs/results/disagreement.yaml` declares the headline disagreement panel
(hub-relative path, panel id, fingerprint) and the rank rule. `results_verdicts`
reads the panel through `adapters/disagreement.py::read_panel` and refuses it
when the recomputed fingerprint differs from the declared one. The publisher
resolves the path against `--hub-root`. Reading the 2.26 GB panel takes about
20 s per scope.

`headline-contrasts` gains two evidence questions per student and family:
`H1a.2` (teacher loss − Base (λ = 0) of the four-terrain runs on that family's
condition) and `H1a.2 single-terrain` (the same contrast for the `h1a-72` runs
trained on that family alone, scored on it). `h1a2-points` joins each to the
family's disagreement. The answer per student and view carries both rules (Chris G2, 2026-11-05):
`verdict` and `strict_verdict` require every distinct-disagreement pair to order its
point-estimate gains strictly; a fully reversed ordering is against and other
orders are inconclusive. For untied ranks, support means ρ = 1.
`spearman_verdict` retains the declared thresholds and `rho` records the statistic.
Neither rule uses the seed intervals or constitutes an inferential test. The row's `caveat` gives
the family count, the values ρ can take at that count and the declared caveats.
The no-slopes scope has three families, so ρ takes four values there. Tests
stand in a synthetic panel through `tests/results/conftest.py`.

## Tiered hypothesis page (H-R13)

`python -m scaldp.reporting.results.combined --full <dir> --no-slopes <dir> --run-table <pkl> --out <dir>`
builds one page over the two published scope folders. It reads each CSV through that folder's
`manifest.json` hash. It refuses a failed scope check, a scope YAML whose sha256 differs from the
published one, two different run-table or suite hashes, a run table that is not the one named,
and any `#…` link without a target. The declared blind pairs additionally use the final-row
reducer and subtraction below. It writes only `index.html` and
`combined-manifest.json` (`results-combined-manifest/v1`: input manifest hashes, every cell's
state and verdict, supplement file hashes).

The `grid:` block in `configs/results/hypotheses.yaml` declares the panels. Each panel names its
students, headline question and comparison from `headline-contrasts`, and its sweep family. A cell
word is `verdict_rule` over the declared headline intervals, except H1a:
its `headline.source: hypothesis-answers` selects the saved strict-ordering
answer and displays the retained Spearman verdict beside it. H1a.1 remains a
supporting panel with its existing arm/view selector (Chris G1, 2026-11-05). A `not_computed` entry gives a cell's
reason; `paired` declares the descriptive blind twins (H-R15). An `awaiting` panel
remains available for future placeholders and never carries a verdict. `supplements` shows saved values as they are, with no statistic. An entry with
`kind: contrast-table` (lane scan-comparison, 2026-11-03) instead reads an owner contrast CSV and
its evidence JSON at build time — `source_dir` is hub-relative and resolves against `--hub-root` —
and renders the per-family verdict counts, the equal-row own-terrain rows and the full equal-row
table in one closed fold. The words are `verdict_rule` over the saved intervals; the
positive/negative/includes-zero counts are recomputed from those intervals and must agree with the
CSV's `sign` column. Both files' sha256 go into the manifest like the eval supplements. The slopes
supplement is unchanged.
A `selector` block switches one panel by arm and view (H1a only, Chris 2026-11-03). Its
`{arm}` field fills the headline comparison, so each arm reads its own H1a.1 rows. The first
arm and view are the default (teacher loss, pooled), and that default keeps the plain cell
ids. The pooled view shows the word with each terrain's word under it. The terrain view shows
one cell per terrain and no aggregate word. A terrain word is `verdict_rule` over that
terrain's own interval, renamed through `terrain_words`. Radio inputs and generated
`:checked ~` rules do the switching without script. `tiers.js` only switches the arm when a
hash names a cell of another arm. The manifest records each selector cell's `arm` and its
`terrain` words.
A sticky chapter bar under the title links every panel, supplement and the run register in
page order (Chris, 2026-11-03). Each link shows the panel's hypothesis id (or `check`) and its
`title`; hovering shows the hypothesis statement. Each panel folds its cell rows into one
closed `<details class="drill">`, so the 2×2 grids stand alone. A tile or `#cell-…`/`#run-…`
link opens the fold through the same hash walk in `tiers.js`.
A supplement with `kind: scope-table` (lane results-thesis-coverage, 2026-11-05) shows saved rows
of one published scope CSV per scope. The builder reads `table` from each scope folder through that
folder's manifest hash, keeps rows whose `where` columns hold a listed value, and renders `columns`
in order, linking `anchor` on the scope page. It computes nothing and adds no verdict: a word on the
panel is the scope's own saved word. Seven panels use it (H1 sample efficiency and crossings, H1a
disagreement and points, the H2 interaction, wall clock, owner verdicts), and the combined manifest
records each CSV's sha256 like the other supplements.

Pass `--november-ppo` to the combined publisher with the November-extended
run table. It emits `november-ppo.csv` (equal-row, equal-seed means by
condition) and `november-ppo-evidence.json` (saved cell values and source
hashes). The combined manifest hashes both files. The supplement refuses
incomplete cells, wrong checkpoint clocks or mixed producer identities.
The three PPO cohorts are separate from the student scopes and do not
receive a verdict or interval.

The same opt-in adds the H1 `vs PPO 150M` and `vs PPO 983M` columns beside
`vs Base`, using the saved H1 KD seed vectors and the two depth PPO cohorts
only. `november-ppo-verdicts.csv` records the independent-seed IQM contrast,
bootstrap interval, exact two-sided permutation p, and a separate Holm
family for each scope and metric (both students × both clocks). The bootstrap
interval drives the displayed word as it does for Base; Holm is a sensitivity
check. Three seeds per side give a minimum exact p of 0.10. The tiered
manifest hashes this export; the existing H1 record and multiplicity families
do not change.

Owner verdicts the thesis cites from dated reports rather than the run table (DMC parity, Ant-Flat)
live in `configs/results/owner-results.yaml`. `results_inventory` publishes them as `owner-results`
and refuses a row unless every `check` string still occurs on its owner line. The scope appendix
shows them under `#sec-owner-results`.

`configs/results/thesis-coverage.yaml` maps each results item the thesis cites to its raw tables,
scope-page sections and tiered ids; `tests/results/test_thesis_coverage.py` fails on a name no tier
publishes and on an item missing from a tier without a stated `gap`.

`headline-contrasts` carries CPE rows beside the declared return rows for every
exported question. The scope pages name these rows through
`analysis/results/labels.py::headline_comparison_label` (the H-R11 display-label
owner, re-exported for reporting); the `comparison` keys, question ids and run
tokens stay raw in the CSVs.
`contrasts` and
`quality-differences` carry `a_/b_student, arm, lambda, run_ids`. Folders published before these
columns existed fall back to the exact `comparison` label plus a seed-values join, and the page
footer says which source it read.
Sections name hub artifacts with `href="hub:<hub-relative path>"`. `publish.rewrite_hub_links`
turns each into a page-relative href computed from the publication directory and lists targets that
do not exist; the publisher records those as manifest warnings (a cold build may precede its
target), the combined builder refuses them. The scope pages carry one line where the teacher
reference is described (matrix section), linking the tiered page's expert-teacher scan comparison
panel and the scan-cohort owner report (lane scan-comparison, 2026-11-03).

## Paired depth against blind students (H-R15)

The grid's `paired` declaration names all six depth/blind run-id pairs, their
student class, arm, weight and seed. `analysis/results/blind.py` checks both
identities and uses the existing final-checkpoint row reducer and scope correction
rules. The tiered page shows depth minus blind for return and CPE in each scope's
headline condition. Each variant has one paired seed: no interval, resampling,
pooled-seed statistic or inferential verdict. Its run cards link both saved sides.
The tiered publication also writes manifest-hashed `depth-blind-pairs.csv`:
return and CPE for each declared twin, scoped family and difficulty row, plus
mixed rows and the headline condition's equal-row mean (`terrain_row=all`).
`analysis/results/blind.paired_row_values` validates each complete final grid
through the same reducer before exporting rows, applying required corrections.
The CSV retains both run ids, weight, seed, final transitions, counts, source
summary paths/hashes and both ordered condition-fingerprint lists. Different
fingerprints are explicitly segmented by side (`fingerprints_match=false`),
not presented as a same-condition overlay. The declared actor ablation remains
a descriptive comparison; no interval, resampling or verdict is introduced.
Blind rows remain in `ablation-blind` and never enter the depth scopes.
A missing twin, mismatched identity or refused final metric stops the publication.
In particular, the no-slopes view requires actual `mixed-noslopes` evaluations;
full mixed evaluations cannot stand in for them.

## Published thesis exports (R-2)

`reporting.thesis.render_all.render` and `scripts/thesis_figures.py render`
accept a published `--results` scope without a campaign or synthetic mode.
F1, F2, F3, F6, F7 and F8 now use only manifest-verified publication files,
including the `no-slopes` scope's `mixed-noslopes` condition.

- F1 retains seed IQM and 95% seed-bootstrap intervals from `summaries.csv`,
  using declared `headline_lambda` weights from `lambda-selection.csv`.
- F6 keeps every weight and D7.3 `selected_lambda` rings. Both the title and
  caption identify this sweep/automatic selection as supporting evidence.
- F7 uses published headline KD-minus-AM contrasts for both students. It carries
  the `hypothesis-answers.csv` weight-sensitivity flag and exact reason into the
  plotted-data export and caption, without recalculating or generalizing it.
  In particular, the no-slopes publication retains its published annotation;
  its headline point still comes from its own `mixed-noslopes` contrast.
- F8 uses published headline TruDi-minus-Gaussian KD and the supporting
  four-independent-arm interaction at those declared KD weights. Headline
  figures never use D7.3 selection or describe it as their selection rule.
- F2 reads `curves.csv` and `crossings.csv`; it verifies first observed crossing
  and last-checkpoint censoring before drawing both students, with the published
  70/80/90% thresholds (80% headline). It never interpolates crossing times.
- F3 streams paired iteration timers from `diagnostic-histories.csv.gz` and
  checks their cumulative totals against `compute.csv`. Panels separate student
  and GPU; time excludes startup, checkpointing and evaluation.

Each export writes PNG, PDF, plotted-data CSV and a check record. The index lists
the hashes actually read and sets `synthetic=false`; missing or changed published
inputs fail rather than falling back to campaign data. F13, F14 and R1–R3 keep
their existing missing-input gates.


### Thesis table print views (H-E156, H-E192)

T1–T4 read the same manifest-verified published scope through
`reporting.thesis.table_layouts`; T5 retains its config-only protocol generator.
The by-id CSVs retain full precision and source metadata; only the LaTeX view
rounds values. The publication files and their schemas are unchanged.

- T1 prints every mixed-condition return cell with exact short decimal weights,
  seed count, IQM/95% seed-bootstrap interval, and separate D7.3/headline markers.
- T2 keeps each seed's first observed crossing or `>last` censoring time, observed
  window and comparability flags. Its best-threshold fraction is the maximum
  recorded checkpoint return divided by the published 80% teacher threshold,
  over that run's observed window, without a cap or interpolation. It verifies
  crossing times and censoring against those same `curves.csv` rows. This fraction
  does not change the published crossing verdict or common-window restriction.
- T3 prints declared KD-minus-AM, KD TruDi-minus-Gaussian, the supporting
  four-independent-arm interaction and supporting KD-minus-Base contrasts.
  It retains the publication's weight-sensitivity reason and names both weights.
- T4 prints `h1a2-points.csv` after F5's contrast/panel checks. Four-terrain and
  single-terrain rows remain separate; no regression or rank verdict is added.
- T5 prints declared budgets/grid spacing, with shared evaluation settings in its
  caption. Observed windows belong to T2, not T5.

The print views use 9 pt `longtable` with fixed column widths and repeating
headers. T2 starts each student panel on a new page. No table is scaled.
LaTeX consumers need `booktabs` and `longtable`, and must input the generated
file directly outside floats or scaling boxes. A whole-thesis wrapper adaptation
is a separate port step; these exports do not modify the LaTeX repository.

### Descriptive depth/blind thesis print views (H-E194)

F26 and T7 take the tiered publication directory as `--results`, rather than
an individual scope directory. Both read only manifest-verified
`depth-blind-pairs.csv` and show its full-scope family and mixed rows, including
the mixed equal-row mean. F26 places return and CPE side by side; T7 prints
both differences with a full-precision CSV twin. Both are main-text Ch6 entries.
Captions retain the one-seed, descriptive-only limit and the actual twin weights;
no interval, resampling or seed-level test is added. The no-slopes pairs remain
available in the owner CSV without replacing the full-scope figure cells.

## Selected-weight comparison review (H-R17)

`python -m scaldp.reporting.results.best_matrix --live <no-slopes-dir>
--ppo-table <verified-November-only-pkl> --ppo-sha256 <digest>
--november-manifest <input-manifest> --out <new-review-dir>` builds the
section 4 matrix without changing a publication. It preserves the original CSV
field bytes for Base and the KD and AM weights with the highest raw IQM on
mixed (no slopes) for each panel's metric (smaller λ on exact ties).
The notes compare these weights with the declared and D7.3 tie-break picks.

The PPO cohorts use their scored checkpoint clocks, the scope's required spawn
corrections, `final_seed_values` and the usual seed-IQM reducer. PPO rows have no
delta against student Base. The candidate includes matrix and per-seed tables,
and its manifest pins the published inputs, PPO table, harvested summaries,
rendering assets and output files. Use a trusted local run-table pickle only.
