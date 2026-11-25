# Expert disagreement panels

H-E95's new collection is `expert-disagreement/v2`. The historical
`scripts/probe_expert_disagreement.py`, its JSON/labels NPZ, and its directed
standard-deviation metrics retain their old meanings.

## Collection

Run `scripts/collect_expert_disagreement.py` with `PYTHONPATH=src:unitree_rl_mjlab`.
The required inputs are `--spec` (managed, hash-pinned source/suite declaration),
`--oracle` (the four scan experts), `--condition` (mixed four-family condition),
`--box` (JSON containing action_center, action_half_range, projection_delta and
joint_order), `--panel-id`, and an unused `--output` directory. The loader verifies
the experts against `configs/go2_teachers/fwdscan/artifacts.json`, including their trained
terrain families. Suite rows, horizon, population and seeds are explicit inputs.
`--construct-only` resolves the actual recipe, constructs/resets its first batch,
and checks the scan input; it creates no panel. `--device` selects execution.

The headline controller is the raw deterministic oracle. A supporting collection
adds `--student POLICY_ID --cell-id CELL --seed SEED`; the policy id names a
checkpoint pinned in the spec. The seed must match its producer. Headline and
supporting records never share a dataset. Freeze the completed headline once and
use its panel fingerprint in every comparison.

`containers/kit-disagreement-panel.sbatch` runs this entry point on
`gpu_h100_short`, capped at 30 minutes. Its `DISAGREEMENT_*` environment variables
require explicit container-visible declarations. Create `slurm-logs` before
submission. This diagnostic writes a disk receipt with the standard eval/probe
naming identity; it does not publish a W&B run or train a policy.

## Raw records and metric

Each hashed NPZ chunk contains raw teacher observations `[N,388]`, raw expert mean
actions `[N,4,12]`, state/episode/environment ids, episode step, current family,
row/column and label validity. Supporting chunks also contain student actions.
Collection saves each controller input group, available robot position/orientation,
linear/angular/joint velocity and joint position, and the current twist command.
The episode step marks reset/history boundaries. Every batch scores one episode
per environment; completed environments never re-enter the raw panel. Invalid
terrain labels remain in the raw records and are excluded from family means.

For each action, `q = clip((a-center)/half_range, -1+delta, 1-delta)`. Compute RMS
over joints for each of the six unordered expert pairs; average the six distances
per state. `pairwise-box-rms/v1` reports the state-weighted mean per current terrain
family. Raw PPO outputs may exceed the box: save them without clipping. Projection
belongs to the metric. Self-pairs and standard-deviation scaling do not enter this
new metric. Families without valid states have no estimated mean.

The manifest binds source hashes/descriptions, suite/condition facts, action box,
controller and chunk hashes. It begins `collecting`; only successful completion
writes `complete` and the panel fingerprint. A failed partial panel is not admitted
by analysis. An existing directory or completed writer cannot be reused.

## Offline analysis

`scaldp.analysis.adapters.disagreement.read_panel(path, expected_panel_fingerprint=...)`
validates the manifest and raw chunks and returns a per-family `table` for F5/T4.
It recomputes all distances; a stored summary is not evidence. Optional expected
source and condition fingerprints reject incompatible panels. The analysis source
kind is `disagreement_panel`, schema `expert-disagreement/v2`. Its typed asset
`panel` carries panel kind/id/fingerprint, cell/seed and the table. It is diagnostic
data, not a managed task-return attempt.

## Current input boundary

H1a uses the four selected forward-scan experts (388 actor inputs) and the
`go2-fwdscan-v1` action box. The managed forward-scan mixed profile admits the
native forward scan on the suite's four-family grid. Its depth profile declares
`diagnostic_teacher: fwdscan_actor`; the runtime copies the native noisy teacher
actor group and sensor, caches each reset/step observation, and returns the same
state through `runtime.diagnostic_teacher_observation()`. The signature must equal
the expert description and the tensor must be finite `[B,388]`.

`--teacher-manifest` and the batch launcher's `DISAGREEMENT_TEACHER_MANIFEST`
default to `configs/go2_teachers/fwdscan/artifacts.json`. Historical standard-scan
panels require that manifest explicitly. Panel metadata records `observation_dim`;
old v2 panels without the field retain their 234-wide interpretation. Both the
writer and offline reader enforce the declared width.

Collection remains a separate post-hoc diagnostic. Training arrays do not invoke
it. A supporting H1a collection pins the cell's checkpoint in the managed spec
and passes `--student`, `--cell-id`, and `--seed`.

Raw actions support metric recomputation. Saved physical/input arrays do not
promise full simulator replay or reconstruction of future sensor views. A tiny
smoke suite has its own identity and cannot supply final-suite scientific results.


## Final panel declaration

The [final forward-scan spec](../../eval/configs/comparisons/go2-disagreement-fwdscan.yaml)
pins the same teachers and box input contract, with the final mixed condition's
rows 0/3/6/9, 200 episodes per row, and 1000-step horizon. Use this declaration
for the headline panel; the smoke declaration below has its own identity.

## Reproducible smoke declarations

The [smoke spec](../../eval/configs/comparisons/go2-disagreement-smoke-cu126.yaml)
uses repository-relative references to the committed
[forward oracle](../../eval/configs/disagreement/fwdscan-oracle.json),
[20-episode, two-step suite](../../eval/configs/disagreement/fwdscan-smoke-suite.yaml),
and [box declaration](../../eval/configs/disagreement/fwdscan-box.json).
The box declaration copies `b`, `c`, and joint order from `go2-fwdscan-v1`;
`projection_delta` is 0.001. Expert bytes remain under the manifest's ignored
artifact root. There is no `configs/disagreement-smoke/` dependency.

The spec records the reviewed environment pin and the existing CUDA 12.6 image
SHA-256. A deployment must record its actual source commit separately. Run from
the repository root:

```bash
python scripts/collect_expert_disagreement.py \
  --spec eval/configs/comparisons/go2-disagreement-smoke-cu126.yaml \
  --oracle fwdscan_oracle --condition mixed \
  --box eval/configs/disagreement/fwdscan-box.json \
  --panel-id fwdscan-smoke --output logs/fwdscan-smoke
```

Add `--construct-only` to stop after reset and input admission. This tiny suite
proves wiring; it supplies no final-suite scientific result.

For the bounded H1a supporting smoke, use the real managed launcher:

```bash
containers/kit/submit.sh 2026-10-21-go2-disagreement-h1a-smoke eval
```

The campaign fixes one cell on `gpu_h100_short` at 30 minutes. The managed
evaluator passes `RUN_CAMPAIGN` into Apptainer, matching the production H1a
training launcher's campaign identity. The eval shim refuses a missing campaign
before starting training. It runs rough Gaussian-KD at 2048 environments for two
four-step updates, then constructs and collects a student panel against all four
forward teachers. Lambda 0.01 is a smoke input, not a new D7.3 selection. Generated
config, source receipt, checkpoint, spec and panel stay in the exclusive output
directory. No production campaign file changes.
