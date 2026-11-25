# Run reporting standard

## 2. The proposed standard: a run card

> **Rule.** A training campaign is not finished when the job exits `0:0`. It is finished
> when it has emitted a run card that a reader can use without opening a checkpoint, a
> log, or wandb.

Each card covers one campaign (a terrain × seed set, or a four-terrain sweep) and carries:

1. **Identity** — run ID, Slurm job IDs, wandb run IDs and project, dates, site, the
   commit the code was at, plus `algorithm`, profile, format version, and loader identity
   (`ctrudi` for both Base TruDi profiles).
2. **Configuration in human-readable form** — task IDs, env count, seeds, iteration or
   transition budget, and the parameters that would change the result if changed
   (sampler, curriculum, noise variant, minibatch layout). Not a config dump: the values
   someone would quote in a thesis paragraph.
3. **Evaluation metrics, final and intermediate** — the final number *and* the trajectory
   that produced it, under a named protocol, with the episode count and whether the
   terrain curriculum was on. Intermediate points are not decoration: the Stairs run
   looked like a failure at 20M and improved 7× by 35M, and Stairs peaks at 35M then
   regresses — neither fact is visible from a final number.
4. **How to run it** — the exact command to evaluate, to view in Viser, and to resume,
   with the checkpoint path that command needs.
5. **Provenance and integrity** — checkpoint SHA-256, input artifact hashes, where the
   artifact physically lives, and whether that location expires.
6. **What is *not* claimed** — the honest boundary. "Training artifacts, not a
   behavioural result" is a sentence that belongs on a card whose evaluation has not run.

### 2.1 Profile-aware evidence fields

For every new Base TruDi card and run-register row, record the following before submission:

| Field group | Required fields |
|---|---|
| Profile identity | `algorithm: trudi-base`, `profile`, `format_version`, `loader: ctrudi`, `objective_metric` |
| Run identity | run name, output/checkpoint root, task/terrain, seed, Slurm job ID, W&B entity/project/run ID |
| Trainer per-iteration metrics | `return_target_min`, `return_target_max`, `return_target_mean`, `policy_entropy`, `mean_q` |
| Reproducibility | parent commit, contract digest, resolved config path/hash, input artifact hashes, checkpoint SHA-256 |
| Forward source lock | archive SHA-256 and embedded commit when `profile=forward_trajectory_kl_base` |
| Evaluation/viewer | ODE sampler, protocol seeds, evaluation output path, Viser profile/version display fields |
| Gate status | dry-run result, per-terrain capacity-preflight paths, and explicit `NO-SUBMIT — W0d pre-compute gate` until authorized |

The canonical reverse profile uses `reverse_kl`. The archive-forward alternate uses only
the emitted `forward_kl_surrogate` label: it is a separately old-sampled, mean-only
archive-forward-cost surrogate, not full mathematical forward KL and not campaign evidence
until a separately authorized campaign exists.

### Why not just use the existing tiers

We already have `run-overview.md` (status), `run-details.md` (narrative), the ledgers
(chronology), and `run-inventory.md` (path↔ID map). They work, and the card does not
replace them — it is the *per-campaign reader-facing surface* they currently lack. Today,
answering "what exactly was this policy and how do I run it?" means reading three
documents plus a YAML on the cluster. The card is the one place that answers it.

---

## Presentation: timestamped, sourced overviews

Chris reads day-level summaries best in **timestamped, sourced overviews**: one table per
day, one row per lane or step, every row carrying its cause and its job/artifact id, with
a short "outstanding" block at the end. The format earned its place on 2026-08-24 ("these
are exactly the timestamped overviews that I can process as a human operator") and again
on 2026-09-15. Rules: label every such overview with its date and write it as a snapshot —
it is never updated afterwards; corrections go to the owner records
(`run-overview.md`, `run-details.md`) and, for Chris-flagged keepers, as a new top entry in
`docs/continuous/observation-log.md`. Examples: `docs/stale/day-overview-2026-09-15.md`,
`docs/continuous/observation-log.md`.
