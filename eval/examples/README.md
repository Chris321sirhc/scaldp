EF4 adds one entry point, `scripts/eval_policy.py`. These examples use the approved local scan/depth checkpoints. They authorize no rollout or submission. Existing campaign env files remain frozen.

Preview and export are offline and do not deserialize checkpoints or build a simulator:

```bash
python scripts/eval_policy.py --spec eval/examples/native-pair-pinned.yaml
python scripts/eval_policy.py --operation export --spec eval/examples/native-pair-pinned.yaml --all \
  --device cuda:0 --output /workspace/logs/ef8/native-pair \
  --runtime-evidence /workspace/logs/ef8/runtime-receipt.json
```

Preview derives eight cells and 1,600 episodes from the suite. Depth uses the established `go2-depth` naming profile, separately from an algorithm profile such as `canonical_reverse_base`. An unknown Base producer family stays unavailable until a real loaded description establishes it. The exported campaign has `gpu_h100_short`, `00:30:00` **per cell**, and a derived array range. Its whitespace-free `--dispatch` token contains JSON/base64 arguments and the spec hash. The existing KIT `$ARGS` expansion delivers that token without interpreting embedded shell syntax. The positional task remains outside the token and must match the selected cell.

For a future runtime, explicitly select `--cell <ID>`, `--cell-index <index>` or `--all`, use `--operation run`, and supply a runtime receipt. A fresh actor is loaded and closed per cell. The output root contains one attempt directory per cell; reruns require a new root. Complete and failed attempts retain their exact population and metric validity counts. `--operation summary --result <attempt>` reads saved evidence. `--operation compare --result <left> --result <right> --analysis-seed 0` checks full identities and reports independent, unpaired **right-minus-left** bootstrap gaps. Invalid measurements and ineligible metrics carry null gaps and reasons.

`--operation publish --result <attempt> --wandb-project <project> --output <new-record>` is an explicit, separate publication operation. It refuses unverified/double runtime evidence, incomplete populations and missing gate measurements before opening W&B. It uses existing `eval/stratified/row_<n>` prefixes and the actual evaluation run ID for the native/frozen join. Disk operations never initialize W&B. There is no comparison-publication CLI: cross-fingerprint publication remains disabled pending ratification of the standards amendment.

Offline latest preparation takes an **existing supplied source index**, an ordinary spec template and a new output path:

```bash
python scripts/eval_policy.py --operation prepare-latest \
  --source-index /path/to/approved-offline-index.json \
  --spec eval/examples/native-pair-pinned.yaml --policy depth --output /path/to/new-pinned-spec.yaml
```

The index schema is `eval-source-index/v1`, with `runs` containing these exact fields:

| Run fields | Meaning |
|---|---|
| `id`, `site`, `kind`, `robot`, `observation_profile`, `purpose` | Unique run ID; selector requires `kisski`, `train`, `go2`, `depth`, `training`. Smokes/probes are excluded. |
| `started_at` | ISO timestamp with timezone from trusted source metadata. No filesystem mtime selection. |
| `training_task_id`, `training_seed` | Original producer identity, separate from every evaluation target. |
| `source` | `{path, sha256}` for the producer identity JSON. |
| `checkpoints` | Exact fields: `path`, `sha256`, `complete`, `iteration`, `num_envs`, `num_steps_per_env`, `transitions`, `files`. `files` is a list of verified `{path, sha256}` companion refs. |

PPO progress is `(iteration+1)*num_envs*num_steps_per_env`; this depth artifact represents `500072448`. The resolver selects newest run start, then greatest complete progress. A newest run without a complete checkpoint is **pending**, with no older-run fallback. Ambiguous starts/progress, corrupt copies and missing evidence fail. The resolver verifies existing local files; it performs no copy, refresh or remote access. The output spec and `.selection.json` are immutable by this operation. The selection sidecar records source index hash, criteria, time, companions and source identity. Replaying the spec does not read the index.

One policy can expand across several conditions using the existing spec format. The native stairs plus held-out slopes example needs EF6a's existing-terrain subset/profile extension. EF4 does not register a fabricated slopes task or claim that a repeated stairs condition is held out. The supplied artifact manifest does not establish a trusted run-start index; the latest tests use explicitly synthetic index metadata.

The runtime receipt schema is `eval-runtime-evidence/v1`. Its `kind` selects one of two explicit evidence routes:

1. `apptainer`: exact keys `schema`, `kind`, `tree`, `image`, `host_verification`. `tree` pins the deployed `.scaldp-tree.sha256` as `{path, sha256}`. The deployed root must contain `.scaldp-commit` and `.scaldp-mjlab-commit` matching the spec. Every listed byte hash is verified, and the evaluator/dependency source files must be listed. This reuses [deploy.md](../../docs/current/deploy.md)'s archive workflow; regenerate stamps/inventory from the reviewed integrated commit before deployment.
2. `oci`: exact keys `schema`, `kind`, `image`, `container`, `source_files`. Supply immutable current-host `podman image inspect` and `podman container inspect` objects. Image digest and image ID must match the current container ID/HOSTNAME. Git HEADs and tracked source must match both pins. `source_files` pins every required source byte, including files under `src/` and new framework files. Tests bind common Git metadata read-only.

For Apptainer, `image` has exact fields `oci_inspection`, `conversion`, `sif_path`, `sif_sha256`. The first two are pinned JSON file refs. `oci_inspection` records the approved OCI `Digest`; `conversion` has exact fields:

```json
{"schema":"eval-sif-conversion/v1","method":"docker-archive","oci_digest":"sha256:<approved digest>","archive_sha256":"<archive hash>","sif_sha256":"<actual SIF hash>"}
```

`host_verification` pins a JSON probe with exact fields:

```json
{"schema":"eval-host-image-verification/v1","sif_path":"/actual/host/image.sif","sif_sha256":"<current host SIF hash>","checked_at":"<UTC timestamp>"}
```

Before launching, the EF8 operator measures the actual SIF on the current host and supplies reviewed immutable inspection/conversion/transfer evidence. `APPTAINER_CONTAINER` must equal the receipt's actual SIF path. If SIF bytes are accessible inside the container, the CLI hashes them again. Otherwise it consumes the pinned current-host probe and records that limitation. OCI-to-SIF origin is **stated conversion provenance**, requiring review; a SIF hash alone cannot prove which OCI image produced it. Missing/mismatched stamps, inventory, hash/provenance or host-path evidence fails. Digest environment hints grant no admission. All receipt JSON files and the source inventory must be visible inside the existing repo/logs binds. No launcher engine or new source-stamping workflow is added.

EF8 must sync `eval/` along with `scripts/`, `trudi/`, configs and the environment sources. The separately approved KIT layout allowlist now accepts `eval/`; unexpected import-risk entries remain refused. H-E81's action descriptor correction is a separate owner round and must precede EF7/EF8. New rollout proof needs the reviewed final parent pin and actual SIF receipt; the example's dispatched parent is not a claim that uncommitted EF4 changes are already integrated.
