# Comparable figures across runs

One command writes the same figures for every metric a set of evaluated runs shares —
PPO or TruDi, G1, Go2 or Ant — with fixed axes, labels, units, and colours, so figures
from different days sit side by side. It runs on the
[analysis runner](../reports/2026-09-16-analysis-runner/source-report.md) and reads only
records that already exist. It never trains, evaluates, or fetches.

## What it reads

| Source kind | Record | Written by |
|---|---|---|
| `eval_json` | `evaluation_<transitions>.json` (flat, bridged, stratified) | TruDi evaluation |
| `ppo_eval_json` | `reference.json` / `--output` records, headline and `stratified_v2` rows | `scripts/eval_ppo_reference.py` |
| `tfevents` | RSL-RL TensorBoard event files (`Train/*`, `Metrics/*`, `Curriculum/*`) | PPO training runs |

Every record states its own identity (task, policy arm, seeds, checkpoint axis, episode
count) where the producer wrote it. Figures label runs from the manifest record and the
record's own fields — they never re-invent a run name (see the
[run naming convention](../reference/run-naming-convention.md)).

## The commands

Shared evaluation metrics (final value per run with spread, plus checkpoint curves where a
run has more than one):

```bash
python scripts/run_report.py \
  --analysis shared_metrics \
  --runs-json <manifest> \
  --output-dir <output-dir>
```

PPO training curves from tfevents (diagnostic; PPO-vs-PPO only — TruDi training keys are
excluded and named in the caption):

```bash
python scripts/run_report.py \
  --analysis ppo_training_curves \
  --runs-json <manifest> \
  --output-dir <output-dir>
```

Both write a `tables/` JSON+CSV pair (every plotted number, with provenance) and a
`figures/` PNG set under the output dir. `--dry-run` validates a manifest without writing.

## Writing the manifest

Use an `analysis-runs/v1` manifest (one JSON file, schema below). Generate a skeleton with
`--init-manifest` for TruDi run dirs, then edit; PPO and tfevents sources are added by
hand. Paths are relative to each run's `run_dir`.

```json
{
  "schema_version": "analysis-runs/v1",
  "runs": [
    {
      "schema_version": "analysis-run/v1",
      "id": "ant-trudi",
      "run_dir": "logs/kit/2026-09-19-ant-vs-ppo/eval-p1/trudi",
      "label": "trudi-base (recorded run name)",
      "env_profile": "ant_flat",
      "policy_profile": "canonical_reverse_base",
      "state": "terminal",
      "task_id": "Ant-Flat",
      "sources": [
        {"id": "eval-5m", "kind": "eval_json", "path": "trudi-s1000-p1.json",
         "condition": "headline", "schema": "native_trudi_runner",
         "axis_mapping": {"x": "transitions"}}
      ]
    },
    {
      "schema_version": "analysis-run/v1",
      "id": "ant-ppo",
      "run_dir": "logs/kit/2026-09-19-ant-vs-ppo/eval-p1/ppo",
      "label": "ppo reference (recorded run name)",
      "env_profile": "ant_flat",
      "policy_profile": "ppo_reference",
      "state": "terminal",
      "task_id": "Ant-Flat",
      "protocol_id": "p1",
      "sources": [
        {"id": "ref-5m", "kind": "ppo_eval_json", "path": "ppo-s1000-p1.json",
         "condition": null, "schema": "flat_ppo_reference",
         "axis_mapping": {"x": "transitions"}}
      ]
    }
  ]
}
```

`tfevents` sources use `"schema": "tfevents"` and `"axis_mapping": {"x": "step"}`.

## Rules the figures obey

- **Vocabulary.** Panels cover the canonical comparability table
  (`docs/reference/logging-authority.md`) plus the stratified efficiencies
  (`trudi/stratified.py`: path efficiency, command progress, command-progress efficiency,
  displacement efficiency). Nothing outside these two sources is plotted. A key keeps one
  meaning. Units come from the adapters' canonical map: `m_per_s` for the xy velocity
  tracking error, `rad/s` for the yaw one (an angular rate), `m` for command progress,
  `steps` for episode lengths, `fraction` for rates and efficiencies.
- **Intersection.** A metric is panelled only when every run of a figure recorded it.
  Which metrics were excluded, and why, is in the table's `metadata.groups`.
- **Unavailable, never zero.** A metric that stops before a run's final checkpoint shows
  "unavailable" in the final-value panel; its curve keeps the checkpoints that were
  recorded. A record without a checkpoint axis contributes no curve.
- **Protocols never share an axis unlabelled.** Runs split into separate, labelled figures
  by environment profile, condition, declared `protocol_id`, and episode count. Record a
  `protocol_id` per run when the producer's records do not distinguish protocols.
- **Stable colours.** A run's colour comes from its identity (sha256 into the house
  palette), never its input position. Within one figure the identities are hash-ordered
  and each run keeps its hash slot unless a co-runner already holds that slot, its palette
  neighbour, or its confusable partner (the palette's four shade pairs: pink/red,
  teal/green, orange/yellow, blue/purple). Runs in one figure never share a slot; up to
  three runs also never sit on confusable or neighbouring slots, and up to four never
  share a confusable pair. The same run set draws the same colours in every figure. The
  fixed palette holds 8 runs; more are refused.
- **House style.** Figures use `analysis/figures.py` unchanged — palette, surfaces, and
  captions match the existing runner analyses. Do not redesign them.
- **Evidence labels.** Every figure names its protocol (condition, protocol id, episode
  count) and its evidence role: shared-metrics figures are exploratory comparisons;
  training-curve figures are diagnostic telemetry.

## Provenance

Every output carries the runner's provenance: request hash, sha256 of every input record,
the generator and helper module hashes, and per-figure sidecars
(`*.provenance.json`). Reruns over unchanged inputs are byte-identical (Agg, fixed
rcParams, no timestamps).
