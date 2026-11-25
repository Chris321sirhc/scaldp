# Task and mode axis — the authoritative naming record

**Status:** authoritative. Decided 2026-08-18 (D19, D25). This document is the single
source of truth for which G1 velocity tasks exist, what each one's observation mode
actually does, and which of them are in the evaluated matrix.

Any other document that describes the mode axis is either downstream of this one or
stale. Where they disagree, this file wins.

- Registrations: [`unitree_rl_mjlab/src/tasks/velocity/config/g1/__init__.py`](../../unitree_rl_mjlab/src/tasks/velocity/config/g1/__init__.py) (`register_mjlab_task` calls)
- Environment configs: `unitree_rl_mjlab/src/tasks/velocity/config/g1/env_cfgs.py`
- Noise models: `unitree_rl_mjlab/src/tasks/velocity/config/g1/noisy_scan.py`
- ADR: `.agent/decisions.md` 2026-08-18

---

## 1. The axis

**Four terrain families × four observation modes = 16 specialist registrations.**

Terrain families: `Stairs`, `Slopes`, `RandomRough`, `Waves`.

The mode is a suffix on the task id. **The bare id is not noise-free** — see §3.

| Task id | Actor `height_scan` observation | Critic | Mode role |
|---|---|---|---|
| `Unitree-G1-<Family>` | iid `Unoise(-0.1, +0.1)` added to all 187 rays | privileged, clean | **Headline contract.** The mode everything is trained and reported under |
| `Unitree-G1-<Family>-Clean` | no noise of any kind | privileged, clean | **Noise-free reference.** The falsifier: the gap to `Unoise` is what the noise model costs |
| `Unitree-G1-<Family>-Noisy` | v1 — memoryless FFS-reconstructor error model (`height_scan_noisy`); replaces the iid term | privileged, clean | Comparison mode (legacy v1) |
| `Unitree-G1-<Family>-Noisy2` | v2 — temporally persistent error (`height_scan_noisy_v2`); replaces the iid term | privileged, clean | Comparison mode (legacy v2) |

The critic is clean in every mode. Only the actor's scan is corrupted.

`-Noisy` and `-Noisy2` **replace** the iid term rather than stacking on it
(`_use_noisy_scan` sets `term.noise = None`). The four modes are mutually exclusive
descriptions of one observation term, not layers.

### Registrations that are not part of the axis

| Task id | What it is |
|---|---|
| `Unitree-G1-Rough`, `-Flat`, `-Pyramid`, `-Inverted-Pyramid` | Older single-terrain tasks, predate the family axis |
| `Unitree-G1-Rough-NoisyStudent` | Generalist student env: v2 scan **plus** a per-ray `scan_sigma` channel |
| `Unitree-G1-Rough-Blind` and the `-Safe` variants | Proprioception-only walker; constrained-RL variants (configuration 3, reserved) |

---

## 2. What is actually in use

Registered ≠ used. As of 2026-08-18:

| Mode | In use now | In the evaluated matrix | Note |
|---|---|---|---|
| bare (`Unoise`) | **yes — the only mode in active use** | **yes** — the `headline` condition | W-1 trains here; every reported number is here unless labelled otherwise |
| `-Clean` | not yet | **yes — planned** (D25, 2026-08-18) | Fills the `transfer_noisefree` condition. No training runs here; the same checkpoints are evaluated here |
| `-Noisy` | no | **no** | Kept registered. The inherited `wave_transfer` teachers were fine-tuned here (§4) |
| `-Noisy2` | no | **no** — explicitly excluded (D25, 2026-08-18) | Kept registered so it can be brought back without a code change |

**Consequence for the evaluation contract:** the condition list is `headline` +
`transfer_noisefree`. `robustness_v1` is **not** in the matrix for now. Because `-Clean`
is a registered task, `transfer_noisefree` is a **task-id swap** — it needs no build flag
and no config edit.

Training happens under **bare ids only**. Every other mode is an evaluation-time swap of
the same checkpoints.

---

## 3. The naming trap in older documents

Before 2026-08-18 the headline mode was called **`clean`**. It was never clean: it
carried `Unoise(±0.1)` on all 187 actor rays. Documents therefore say things like
"trained on clean, evaluated on noisy" where the "clean" condition was itself noisy,
and the sentence does not mean what it reads as.

D19 fixed this in two separate acts:

1. The label `clean` was retired. The headline mode is now named by the **bare task id**,
   and described as `Unoise`. **No `-Unoise` suffix was introduced** — task ids stayed bare.
2. A genuinely noise-free mode was registered under the **`-Clean`** suffix. This is a new
   environment, not a rename of the old one.

**Reading rule for any document dated before 2026-08-18:** "clean" means the bare
`Unoise` mode, *not* `-Clean`. It is a description of the headline contract, not of a
noise-free environment.

Known stale text carrying the old sense: parts of `docs/current/`, W1 §A.2's mode table
(understates the axis by one value), `docs/reports/2026-08-12-trudi-observation-contract-audit/README.md`,
`configs/eval_benchmark.yaml`'s `transfer_conditions:` block (retired-as-a-cell-set and
immutable — not edited).

---

## 4. Teacher checkpoints and their modes

Which mode a checkpoint belongs to is a property of the checkpoint, not of the task id it
is loaded against. Both `Unoise` and v1 observations are 285-D, so **no shape check
catches a mismatch** — a wrongly-loaded teacher simply performs worse.

| Teacher set | Trained under | Manifest | Status |
|---|---|---|---|
| `karam_specialists` (four families, `model_1999.pt`) | **bare `Unoise`** — matches the headline contract exactly | `configs/karam_specialists/artifacts.json` | **Current.** `task_id_as_trained` is recorded per specialist |
| `wave_transfer` (`ckpt_*_ft_v1`) | v1 FFS scan → the **`-Noisy`** ids | `configs/trudi/artifacts.json` | **Retired 2026-08-18** (D27). Superseded by `karam_specialists` |

Every teacher-loading path resolves the live set by default. `trudi.manifests` normalizes the
two schemas and **refuses the retired manifest unless `allow_retired=True`** is passed — it
still parses and still hash-verifies, so nothing else would notice the substitution.

**Aliases.** `stairs-spec`, `slopes-spec`, `rough-spec`, `waves-spec` name the live set. The
retired `stairs-ft`, `slopes-ft`, `roughonly-ft`, `waves-ft` and `teacher-v2` still resolve,
but only against the retired manifest named explicitly (`--manifest`), so the historical
PV1–PV3 recordings stay reproducible. Bare family names remain reserved for
`scripts/view_rsl_viser.sh`'s local run profiles.

---

## 5. Changing this axis

Adding or removing a mode is a child-repo write to `unitree_rl_mjlab` and needs explicit
approval. Moving a mode **into or out of the evaluated matrix** is a contract change and
must happen before the evaluation contract is ratified — never after numbers exist.
