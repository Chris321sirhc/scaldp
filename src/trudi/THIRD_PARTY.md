# Base TruDi third-party provenance

This directory is a focused, repository-owned PyTorch reimplementation. It does not
vendor the source archive, its JAX implementations, Hydra launch stack, results, or
environment packages.

**Terminology (Phase 1, 2026-08-23).** The canonical/current objective is **Base TruDi —
paper-aligned reverse-trajectory-KL**, repaired but with the seven ranked parity repairs landed 2026-08-24;
full paper parity is not claimed. `C-TruDi`, `CTrudi*`, and `ctrudi` remain compatibility
names across legacy/current/future checkpoint profiles. The forward-trajectory-KL profile
is implemented and locally smoke-verified from the hash-pinned archive launcher path, but
has not been trained/evaluated as a campaign. It reproduces the separately old-sampled,
mean-only `forward_kl_surrogate` archive-forward-cost calculation, not full mathematical
forward KL, and carries no reported upstream-run provenance. The action-matching student is
implemented: KIT mechanics smoke `6708727` completed `0:0` only, and `6708749` is **PENDING**
for the exploratory projected-PPO reward-shaping campaign. It is one canonical-reverse policy
with training-only oracle-routed PPO teacher action-distance reward, no deployment terrain
labels, per-teacher heads, or KD; no outcome claim is established. It remains separate from
the currently trainable retained multi-head KD candidate.

## REPPO / C-TruDi reference

- Input: local ignored `artifacts/trudi/trudi.zip`
- SHA-256: `b148b2c6a9ce368e3a31c1cf7168a3935f1173f4e725677125bf2482b46f0246`
- Git commit embedded in the archive: `b564c531575be7149a88a31f520f798bd32b3118`
- Upstream README declaration: “This project is licensed under the MIT License”.
- The archive contains a root `LICENCE` file with the MIT grant and copyright
  notice, but the README links to a root file named `LICENSE`, which is absent.

File-level design provenance:

| Local file | Reference files in the archive | Use |
|---|---|---|
| `diffusion.py` | `src/networks/reppo_dime/torch_dime_models.py`, `torch_dime_integrators.py` | prior-guided time-conditioned SDE/ODE transitions, reverse-KL trust term, DIME entropy structure |
| `networks.py` | `src/networks/torch_models.py`, `src/torchrl/reppo_dime_rev_kl.py` | action-conditioned distributional critic and auxiliary feature prediction |
| `algorithm.py` | `src/torchrl/reppo_dime_rev_kl.py` | separated actor/critic update and frozen reference actor |
| `dppo.py` | `src/torchrl/dppo.py` | diffusion-step PPO log-probability interface |

The local code is rewritten for the mjlab contract.

**Corrected 2026-08-23.** This section previously read: *"intentionally uses a
step-local objective: each actor-gradient term crosses one denoising transition, never
the complete sampled trajectory."* That was an accurate description of the code and an
unfaithful implementation of the method -- it dropped the trajectory-level trust region
that is the paper's contribution, and the bound it left behind never once fired in
training. `DiffusionActor.trajectory_dime_loss` now runs one differentiable chain,
accumulates the per-transition KLs into a per-state trajectory KL, applies the Eq. 19
split objective against it, evaluates the critic once on the denoised action, and
carries the Eq. 21/22 dual variables. Evidence, the five divergences and the
verification are in `docs/reports/2026-08-23-trust-region-fidelity/README.md`.

**No C-TruDi result produced before that date is comparable with one produced after
it.**

## Audited REPPO corrections

The correctness audit was taken from `safe_rl` remote branch `origin/reppo_test` at
commit `919308dd68994ee292ab97aedd9b237420af3561`. The relevant references are:

- `safe_rl/algorithms/reppo.py`
- `safe_rl/modules/reppo_actor_critic.py`
- `safe_rl/modules/normalizer.py`
- `safe_rl/storage/rollout_storage.py`
- `safe_rl/runners/on_policy_runner.py`

The local implementation carries collection-time normalized observations and
bootstraps, separate termination/truncation masks, the auxiliary predictor,
per-epoch reshuffling, episode-length storage, and `sqrt(var + eps)` normalization.

## Publication gate — **LIFTED 2026-08-27 (Chris)**

Chris's call, in response to the gate below: he is a member of the research group that
produced the archive, the thesis is published inside that group, and the root-license
naming gap therefore does not restrict this work. No author permission is outstanding.

The gate as it previously read, kept because the underlying naming gap is still a real
fact about the archive and a reader outside the group would still be bound by it:

> Local research and testing may proceed. Do not publish or push code copied or
> substantially derived from the archive until the upstream root-license naming gap is
> resolved by an authoritative `LICENSE` file or explicit author permission.

**Still in force, and not a licensing rule:** keep the archive and all supplied
checkpoints out of Git. They are large, we do not maintain them, and
`paper-repro/scripts/setup_vendor.py` reproduces the tree exactly from the hash-checked
archive, so a committed copy could only drift from it.
