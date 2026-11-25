# Inference-only Go2 depth checkpoints

Export format-5 Go2 depth Gaussian or canonical TruDi checkpoints for inference:

```bash
python -m scaldp.checkpoints.strip \
  --checkpoint /source/model_75235328.pt \
  --source-sha256 <original-full-checkpoint-sha256> \
  --output /exports/model_75235328.inference.pt
```

The output must be a distinct unused path. The command publishes complete files
without overwriting either a checkpoint or an existing export. It prints source
and artifact byte counts, hashes, retained/dropped fields, and the adjacent
`model_75235328.inference.pt.json` manifest hash. Keep the original full checkpoint
for training resume. Exports are marked `scaldp-depth-inference/v1`, non-resumable,
and use safe tensor/primitive decoding. Other checkpoint families refuse.

Actor weights, learned actor normalization, resolved configuration, profile,
architecture, observation/normalizer schemas, action bounds, clocks, metadata,
and AM markers survive exactly. Reference actor, critic, auxiliary predictor,
critic normalizer, optimizers, scaler, rollout cursor, training RNG, diagnostic
heads and guided KD training state are dropped. Guided sampling configuration
and AM shaping metadata remain. Unknown top-level fields refuse classification.

## Managed evaluation

Keep the original checkpoint reference and pinned producer in an existing spec.
Add the separately pinned export manifest under that policy's provenance:

```yaml
checkpoint:
  path: /original/model_75235328.pt
  sha256: <original-full-checkpoint-sha256>
provenance:
  training_task_id: Unitree-Go2-Rough-G1Cmd-Depth
  training_seed: 0
  transitions: 75235328
  source:
    path: /evidence/producer.json
    sha256: <producer-sha256>
  inference_export:
    path: /exports/model_75235328.inference.pt.json
    sha256: <manifest-sha256>
```

The independently pinned producer must contain `checkpoint_sha256` and the exact
`resolved_config`. The manifest's source SHA must match the spec's original SHA.
The evaluator verifies the manifest and actual export bytes before decoding,
then checks the format, metadata, actor, normalization and existing source/target
contracts. The original full file need not be present at the consuming site.
The source reference denotes the trained checkpoint; `inference_export` locates
the physical inference bytes. Descriptions record both identities. Never put an
original SHA beside the export's physical path.

```bash
# Full checkpoints remain the default; use the original spec.
python scripts/eval_policy.py --operation run --spec full-spec.yaml --all \
  --output full-results --runtime-evidence runtime-evidence.json

# An export spec requires explicit acceptance.
python scripts/eval_policy.py --operation run --spec export-spec.yaml --all \
  --accept-stripped --output export-results --runtime-evidence runtime-evidence.json
```

`describe_policy` and `load_actor` expose the equivalent keyword
`accept_stripped=True`. Acceptance never permits bare state dicts, unsupported
formats or unverified exports. The legacy depth convenience loader directs
exports to managed evaluation. Training loaders refuse them before resume.

The manifest is a producer receipt, not a cryptographic signature or an independent
proof that arbitrary tensors came from an original. Trust its hash only when it
came from the verified exporter/producer chain. A self-declared source SHA never
changes scientific identity.

## Re-score existing grids

For one run, store exports as `model_<transitions>.inference.pt` and their adjacent
manifests in a separate directory. Keep the run's `resolved_config.yaml` and
original `managed-grid/grid.json`. The latter supplies the independently expected
source hash at every selected transition; manifest declarations cannot supply it.

```bash
python scripts/eval_waves_rescore.py Unitree-Go2-Rough-G1Cmd-Depth \
  --run-dir /derived/run --checkpoints earlier \
  --stripped-directory /exports/run --accept-stripped
```

This uses the existing deployment receipts, suite, checkpoint selection and
re-score directory rules. Every selected time point still needs its own export.
Source SHA remains the grid/reader join key. Full evaluation without the export
options retains its existing behavior. Do not use this command against a running
migration or overwrite an existing re-score.
