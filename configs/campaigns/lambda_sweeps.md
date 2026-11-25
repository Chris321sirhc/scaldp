# Proposed Go2 depth λ sweeps

`go2_depth_trudi_kd_sweep.yaml`, `go2_depth_gaussian_kd_sweep.yaml` and
`go2_depth_trudi_am_sweep.yaml` own the plan 08 grids. Values, concrete seeds,
update budget and checkpoint cadence remain proposals. These files do not
release a campaign launch. No G-AM manifest is supplied by this lane brief.

In the repository's Python environment, resolve one manifest with:

```sh
python -m trudi.runs.lambda_sweep build-package \
  --manifest configs/campaigns/go2_depth_trudi_kd_sweep.yaml \
  --output configs/campaigns/lambda_sweep_packages
```

The command prints a content-addressed package directory. Each package contains
`cells/` with full overlays and the shared defaults, `intents/` with one strict
managed declaration per point, `records/` with exact decimal λ, seed, task,
teacher provenance, overrides and file hashes, and `campaign.env` with the
existing launcher's `CELL_<n>_*` exports. Rebuilding verifies existing bytes;
it refuses changed files. Rebuild before freezing or using a package.

A scratch output outside the repository requires `--container-root`, the
repository-relative path where that package root will be mounted in
`/workspace`. Copy or mount the entire package at that path: generated suite
references and launch exports use it. The source checkout and its evaluation
suite must match the inputs used to build the package.

The three date-first wrappers in `containers/kit/campaigns/` source
`$LAMBDA_SWEEP_PACKAGE/campaign.env`. The control plane supplies `PARTITION`
and `TIME`; the sweep resolver does not choose an allocation. A blocked package
stops at wrapper sourcing. The generated overlays own checkpoint/evaluation
cadences and final saving; exports carry media flags, exact intents and λ
purposes through the existing launcher. `RUN_PROFILE=go2-depth` preserves the
profile-derived groups. λ does not create a new group.

Both KD controls remove the complete guidance block and use the Base launcher
without a teacher. AM0 aliases its corresponding KD control only after the
resolver compares their complete effective configs for every seed. A changed
actor, reward, terrain, normalizer or RNG setting refuses reuse. CPU tests also
compare real trainer initialization and RNG state. AM0 never becomes a second
array cell. The historical action-matching runner's teacher-querying λ0 is not
used for this branch.

Positive T-AM points retain candidate configs, intents and recorded overrides,
but remain blocked by plan 03's missing depth action-matching admission. They
have no runnable array cells. The schema can represent conditional Gaussian AM
with its own Gaussian zero-control reference; it does not admit that arm or
settle O3.

Task identity is manifest data. The current manifests use
`Unitree-Go2-Stairs-G1Cmd-Depth`. Once plan 06 admits the mixed task, change the
task, matching group declaration and managed suite/intent in manifest data.
The resolver derives task family and naming through their existing owners.
Keep the privileged teacher path and hash explicit; the supplied job-7637730
stairs checkpoint is a mechanics stand-in, not a signed final teacher set.
