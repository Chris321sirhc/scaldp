# P3 — The reference arm trains on CartpoleBalance

**Go.** The vendored upstream trainer runs, evaluates, and learns, on this machine, in the
P1 environment.

```
cd paper-repro/vendor/trudi-b564c531
PYTHONPATH=. WANDB_MODE=offline ../../.venv/bin/python src/torchrl/reppo_dime_rev_kl.py \
    --config-name=reppo_dime_torch \
    env=mjx_dmc env.name=CartpoleBalance \
    hyperparameters.num_envs=256 \
    hyperparameters.total_time_steps=500000 \
    hyperparameters.num_eval=5 \
    wandb.mode=offline
```

`PYTHONPATH=.` is required — `python src/torchrl/x.py` puts `src/torchrl` on `sys.path`, not
the repo root, so `import src.torchrl` fails without it.

## Result

500k env steps, 256 envs, RTX 4070 SUPER:

| eval | env steps | return |
|---|---|---|
| 1 | 98,304 | 239.02 |
| 2 | 196,608 | 389.04 |
| 3 | 294,912 | 493.36 |
| 4 | 393,216 | 608.81 |
| 5 | 491,520 | 535.12 |

Episode length pinned at 1000.00 throughout, which is correct for CartpoleBalance — it never
terminates early, so return is the only signal. The climb to ~600 in the first 1% of the
paper's 50M budget is the right shape against Figure 8's panel, which saturates near the DMC
ceiling of 1000.

## Throughput and memory

| envs | throughput | note |
|---|---|---|
| 256 | ~2,600 env steps/s | 500k steps in ~4.3 min |
| 1024 | **9,075 env steps/s** (the trainer's own `sps`) | the paper's count; no OOM on 12 GB |

Plan risk 3 is closed, and then some. The local card holds the paper-faithful 1024 envs and
is 3.5x faster there than at 256, so the small config was starving the GPU rather than fitting
it. Local smoke should use the real env count.

At 9,075 steps/s, 50M steps is **~90 minutes per run on the 4070**. That reprices the whole
campaign: 30 runs is roughly 45 GPU-hours, and an H100 will improve on it. Two consequences
worth acting on. Local is now viable as a fallback if the cluster queue is bad, and the extra
17 DMC tasks cost about 3 hours each for both arms, so widening the task table is cheap.

## Two things P4 has to handle

**1. Metrics only reach wandb.** The trainer prints `Eval return: …` to stdout and logs to
wandb; it writes no JSON. The comparison harness needs structured per-eval records, so
`patches/` gets a minimal appendix that mirrors each eval dict into a JSONL. It touches
logging only, never the objective, and stays reviewable as a patch file rather than an edit
to vendored code.

**2. A short run evaluates zero times, and the cause is `measure_burnin`, not the eval
interval.** One of my runs produced no evaluation at all. Tracing it:

- `total_env_steps` at line 1304 is an **iteration** count,
  `total_time_steps // (num_envs × num_steps) + 1`, despite the name.
- `eval_interval = total_env_steps // num_eval` (line 1314) is therefore also in iterations.
- The eval trigger at line 1394 is `eval_interval > 0 and global_step % eval_interval == 0`,
  and `global_step` counts iterations. The log line "Evaluating at global step 3" pairs with
  "env steps: 98304" = 3 × 256 × 128, which is how I confirmed the unit.
- The trigger sits inside `if start_time is not None:` (line 1343), and `start_time` is only
  set once `global_step >= cfg.measure_burnin`, which is **3**.

So any run of 3 iterations or fewer evaluates zero times regardless of `num_eval`. My 1024-env
300k run was exactly 3 iterations. The 256-env 500k run was 15, so it evaluated fine. A
50M campaign is 381 iterations and is nowhere near this, but a smoke config easily lands in
the dead zone, and a silent zero-eval run is the worst failure available here.

`recipe.py` must therefore derive the iteration budget itself, and assert both
`iterations > measure_burnin` and that the expected number of evals fires, rather than passing
the paper's env-step number through and trusting it.

## Weights & Biases is live

Confirmed end to end on 2026-08-27, not assumed. wandb 0.29.0 is in the environment, the
credential comes from `~/.netrc` (user `christopher-gabrian`), and an online run logged
cleanly to a new project:

```
https://wandb.ai/chrismitschmiss/paper-repro-trudi-base/runs/v0q2xigx
```

Overrides that put a run there:

```
name=p3-wandb-smoke 'tags=[smoke,reference-arm]' \
wandb.mode=online wandb.entity=chrismitschmiss wandb.project=paper-repro-trudi-base
```

The trainer builds the run name as `f"{cfg.name}-torch-{cfg.env.name}"` and tags it with
`cfg.name`, `env.name`, `env.type` plus whatever `cfg.tags` holds, so `name` and `tags` are the
two handles the harness needs. Nothing else about wandb has to be patched.

Metric keys that arrive, read back through the API:

| key | 2M-step smoke value |
|---|---|
| `eval/episode_return_ode_100` | 591.48 |
| `eval/episode_return` | 552.19 |
| `eval/episode_length_ode_100` | 1000 |
| `eval/episode_length` | 1000 |

`eval/episode_return_ode_100` is the one the comparison uses. It is the deterministic
probability-flow ODE at score scaling c = 1.0, which is what §4.4 of the paper evaluates with;
`eval/episode_return` is the SDE sample and is training-time exploration, not the reported
number. Top-level metric groups are `actor`, `critic`, `eval`, `train`.

Offline mode also works (`WANDB_MODE=offline`), which matters for compute nodes without
outbound network. `containers/kit-wandb-sync.sh` already exists for uploading those afterwards.
