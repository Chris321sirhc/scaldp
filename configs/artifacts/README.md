# Reproducibility bundle specifications

Each JSON file is an immutable selection recipe for `scripts/manage_artifacts.py`.
Paths are relative to the per-user scratch root and must retain one of the three
producer roots: `scaldp-logs`, `scaldp-dp-outputs`, or `scaldp-datasets`.

Validate every specification without accessing scratch:

```bash
python scripts/manage_artifacts.py validate-specs configs/artifacts
```

The specifications deliberately select final checkpoints, resumability state when it
exists, validated datasets actually consumed downstream, summaries/provenance, W&B
identity, and a small evidence-video set. They omit raw collection shards, caches,
TensorBoard streams, duplicate media, smokes, superseded runs, and intermediate
checkpoints. A bundle can depend on an earlier immutable bundle instead of duplicating
its inputs; that dependency is named in its description and config references.

These files define what should be backfilled. A specification is not evidence that its
bundle has been promoted; exact durable locations and verification state belong in
`docs/continuous/run-details.md` after the project and workstation copies have both passed
verification.
