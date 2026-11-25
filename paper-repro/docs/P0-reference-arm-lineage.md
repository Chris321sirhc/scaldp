# P0 — Which reference trainer is the DMC reverse-KL path

**Answer.** `src/torchrl/reppo_dime_rev_kl.py` driven by `config/reppo_dime_torch.yaml`:

```
python src/torchrl/reppo_dime_rev_kl.py \
    --config-name=reppo_dime_torch \
    env=mjx_dmc env.name=CartpoleBalance \
    hyperparameters.total_time_steps=1000000
```

All paths below are inside `artifacts/trudi/trudi.zip` (sha256 `b148b2c6a9ce…f0246`,
upstream commit `b564c531…3118`), read with `unzip -p`.

## Why this pair and not the obvious one

`experiments/dmc_reppo_dime_rev_kl.yaml` — the file that lists the 20 DMC tasks and the 10
seeds behind Figure 8 — sets `main_file: src/jaxrl/reppo_dime_rev_kl.py` and
`configs: [reppo_dime_rev_kl]`. **The paper's DMC curves came from the JAX path.**
`config/reppo_dime_rev_kl.yaml` matches that: its four `diffusion.*_integrator` keys point at
`src.networks.reppo_dime.jax_dime_integrators_rev_kl.*`, which the torch trainer cannot load.

The torch trainers do not carry a DMC config of their own. Both default to HumanoidBench —
`reppo_dime.py:917` → `reppo_dime_humanoid_bench`, `reppo_dime_rev_kl.py:869` →
`reppo_dime_rev_kl_humanoid_bench` — and `--config-name` overrides that. The torch DMC config
is `config/reppo_dime_torch.yaml`: `defaults: [env: mjx_dmc, platform: torch]`, integrators
pointing at `src.networks.reppo_dime.torch_dime_integrators.*`, `dt_schedule` at
`common.torch_schedulers.get_cosine_schedule`.

**Key coverage verified.** The trainer reads 29 distinct `cfg.hyperparameters.*` keys;
`reppo_dime_torch.yaml` defines 71. Missing: none.

## Which of the two torch trainers

`src/torchrl/reppo_dime.py` (1752 lines) is `reppo_dime_rev_kl.py` (1538 lines) plus two
things the reverse-KL file does not have: a staggered-reset experiment block and a rollout
"uniformity metric" diagnostic. The 238 diff lines are almost entirely those deletions plus a
reformat of the entropy-bonus expression. Neither touches the objective. `reppo_dime_rev_kl.py`
is the leaner one and is what our `trudi/THIRD_PARTY.md` already names as the design source,
so it is the arm.

`hyperparameters.dime_loss: "reverse_kl"` in `reppo_dime_torch.yaml` is **vestigial on the
torch path** — `torch_dime_models.py` never reads it. The reverse-KL choice is structural, in
which trainer file and which integrator module you pick, not a config switch. Same for
`hyperparameters.reverse_kl: false` in `reppo_dime_rev_kl.yaml`: the torch trainer never reads
it either. Do not infer the objective from either key.

## The actor update, for the record

`reppo_dime_rev_kl.py:316-352`. One call to `actor.sde_sample_and_kl(obs, old_actor)` returns
`(actions, run_cost, sto_cost, terminal_cost, kl)`; the Eq. 19 split objective is the
`actor_kl_clip_mode == "clipped"` branch at 327-332, and the Eq. 21/22 duals are
`entropy_loss` (346) and `lagrangian_loss` (348-351). Integrators are resolved at runtime by
`hydra.utils.get_method` (985), which is why the config choice above is load-bearing.

## Bonus: the objective statically matches ours

Not what P0 was for, but it was free while reading, and it lowers the odds that P3-P5 find a
gross divergence.

`torch_dime_integrators.py:62-149` accumulates the per-transition reverse KL as
`log(σ'/σ) + (σ² + (μ-μ')²)/(2σ'²) - 1/2`, summed over action dims.
`trudi/diffusion.py:410-415` computes exactly that expression, same accumulation.

Two things that look like divergences and are not:

- **Backward-kernel time index.** The reference uses `backward_model(step+1, x_new, obs)`;
  ours passes `step` to `_backward_residual`, which does `step + 1` internally
  (`trudi/diffusion.py:199`). Same index.
- **Missing backward model.** Our non-legacy `_backward_residual` returns zeros
  (`trudi/diffusion.py:200`). So does the reference — `learn_backward: false` in every DMC
  config leaves `bwd_model is None`, and `torch_dime_models.py:129-134` returns
  `zeros_like(x)`. Same for the prior drift: `learn_prior: false` reduces the reference's
  `drift_fn` to `-x / init_std²`, which is our `-latent / initial_std²`.

This is a static read of one term, not a verdict. The campaign still decides congruence.

## Consequence for the plan

Risk 1 fired, in the mild direction: the torch arm is not what produced Figure 8, but it is
the same algorithm, config-complete, and the closer twin of our code. Recommendation is to
keep it as the reference arm and treat Figure 8 as a shape check on the CartpoleBalance curve.
The JAX third arm stays available if the torch arm cannot reach the Figure-8 ceiling. Chris's
call at that point, per the plan's open item.
