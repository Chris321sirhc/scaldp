# paper-repro

Is our `trudi/` the same algorithm as the reference implementation?

Two arms, same environment, same config, same seeds:

| arm | what runs | status |
|---|---|---|
| `reference` | the upstream ALR trainer, vendored unmodified from `artifacts/trudi/trudi.zip` | works |
| `ours` | `trudi/` from the parent repo, via `trudi.base.registry.create_base_trainer` | **not built yet (P4)** |

Agreement within 5% on IQM episode return over 5 seeds means the translation is faithful.
Everything else here is scaffolding.

## Run it

```bash
./launch/setup.sh                  # once: sync, patch jaxlib, vendor the archive, verify
make dry-run                       # see the exact command, run nothing
make smoke                         # 2M steps, ~2 min, logs to wandb
make campaign TASK=CartpoleBalance SEED=0    # the real 50M run, ~90 min
```

Everything goes through `launch/train.sh`, so a Slurm job and your shell take the identical
path. Knobs are environment variables, the same contract `containers/kit-train.sbatch` uses:

```bash
TASK=WalkerWalk SEED=1 MODE=campaign WANDB=offline ./launch/train.sh
DRY_RUN=1 ./launch/train.sh                  # print and stop
./launch/train.sh -- --envs 256              # anything after -- reaches scripts/run_arm.py
```

| variable | default | values |
|---|---|---|
| `TASK` | `CartpoleBalance` | see `make tasks` |
| `ARM` | `reference` | `reference`, `ours` |
| `SEED` | `0` | any int |
| `MODE` | `smoke` | `smoke` (2M steps), `campaign` (50M) |
| `WANDB` | `online` | `online`, `offline`, `disabled` |
| `DRY_RUN` | `0` | `1` prints the command and exits |
| `VIDEO` | `0` | rollout videos logged to wandb over the run; `0` is off |

If the `--` passthrough starts carrying real weight, that is the signal to add `--config`
files rather than more environment variables.

## What is where

```
launch/setup.sh      one-shot environment setup, idempotent
launch/train.sh      THE entry point; everything else is called by it
Makefile             thin wrapper over launch/, run `make help`
repro/tasks.toml     the task table. Adding a task is a block here, not code
repro/registry.py    loads and validates that table
repro/recipe.py      budget maths, and the guard described below
repro/arms/          reference.py works; ours.py is P4
repro/backends/      mjx is upstream's own wrapper; mjlab is P6
scripts/run_arm.py     the CLI launch/train.sh calls
scripts/setup_vendor.py   hash-verified extraction of the archive
scripts/fix_execstack.py  jaxlib fix, required after every `uv sync`
docs/P0..P3          what each phase established, and how it was verified
vendor/              gitignored; the upstream tree, reproduced by setup_vendor.py
```

## Video

`VIDEO=n make smoke` logs n rollout videos to the wandb run as `render_video`, alongside the
metrics. The trainer already had the feature and had it switched off (`render_interval: 0`),
but the mjx path was also broken three ways, fixed in `patches/0001-mjx-render-video.patch`:
`envs.py` handed the render loop the *training* wrapper, which has no `.state`; neither
wrapper defined the `render_trajectory` the loop calls, and the trainer swallowed the
resulting `AttributeError`; and its `if renders and len(renders)` raises on a numpy array of
more than one frame. All three are logging-only and cannot touch a compared number.

## The guard that matters

Upstream's trainer evaluates zero times on a short run, and the resulting wandb run looks
perfectly healthy while carrying no result. It bit me during P3.

The cause is not the eval interval. `total_env_steps` (line 1304) is an *iteration* count
despite its name, and the eval call (line 1394) sits inside `if start_time is not None`, which
only becomes true once the iteration counter reaches `measure_burnin`, which is 3. So three
iterations or fewer means no evaluation, whatever `num_eval` says.

`repro/recipe.py` computes the schedule and refuses the run rather than launching it:

```
$ ./launch/train.sh -- --steps 300000 --evals 2
FAIL  CartpoleBalance: asked for 2 evals, this budget fires 1 (at iterations [3] of 3).
      Raise total_steps or lower num_eval.
```

That is the exact configuration that silently wasted a P3 run. `make test` pins it.

## What a run leaves behind

```
runs/<task>/<arm>/seed<N>/eval_<envsteps>.json    one record per evaluation
runs/<task>/ours/seed<N>/provenance.md            every value and its reference key
runs/<task>/comparison.md                         IQM, CI and the gate
```

Both arms write the same eval schema, keyed on env steps, so `compare.py` reads one
format. The metric is `episode_return_ode_100`.

Getting that metric out of the reference took care. Its trainer **prints** the SDE
evaluation and sends only the deterministic ODE evaluation to wandb. Scraping stdout
would have labelled an SDE number as ODE and compared the wrong quantity for the whole
campaign, so the reference arm harvests the ODE series from wandb after the run instead,
polls until the expected number of eval points has finished uploading, and warns rather
than writing a partial series.

## Numbers worth knowing

- 9,075 env steps/s at the paper's 1024 envs on the local RTX 4070 SUPER, so 50M is about
  90 minutes per run and the 30-run campaign is roughly 45 GPU-hours. Local is a viable
  fallback if the KIT queue is bad.
- The metric to compare is `eval/episode_return_ode_100`, the deterministic probability-flow
  ODE at c = 1.0 that section 4.4 of the paper evaluates with. `eval/episode_return` is the
  SDE sample and is not the reported number.
- wandb project `chrismitschmiss/paper-repro-trudi-base`. Both arms live there, separated by
  the `reference` / `ours` tag.

## Two things to keep straight

**`trudi/` is not modified or forked.** Our arm will import only the env-agnostic core:
`trudi/base/registry.py`, `trudi/base/engine.py`, `trudi/diffusion.py`, `trudi/networks.py`,
`trudi/normalizer.py`, `trudi/storage.py`. It imports none of `trudi/config.py`,
`trudi/mjlab.py`, `trudi/runner.py`, `trudi/action_bounds.py`, `trudi/teachers.py`,
`trudi/oracle*.py` or `trudi/student*.py`, all of which are welded to the G1 285/300/29
contract. W-0g is still moving inside `trudi/`, and a harness that had to patch the thing
under test would prove nothing.

**`Ant-Flat` is not a reproduction.** The paper never evaluates Ant, so it carries
`paper_anchor = "none"` and is a congruence check on our own simulator. A test asserts that
flag so nobody can quietly promote it to parity evidence.

## Vendoring and the license question

Chris settled the license on 2026-08-27: the work is published inside the research group that
wrote the archive, so the missing-`LICENSE` gate in `trudi/THIRD_PARTY.md` does not apply.
`vendor/` stays gitignored for unrelated reasons. It is 21 MB of code we do not maintain, and
`setup_vendor.py` reproduces it exactly from a hash-checked archive, so a committed copy could
only drift. Lifting this directory into its own repo works the same way: carry
`setup_vendor.py`, point it at the archive.

## Phases

| | | |
|---|---|---|
| P0 | which upstream trainer is the reference | done, `docs/P0-reference-arm-lineage.md` |
| P1 | one uv environment serves both stacks | done, `docs/P1-one-environment.md` |
| P2 | hash-verified vendoring | done, `scripts/setup_vendor.py` |
| P3 | reference arm trains, wandb live | done, `docs/P3-reference-arm-runs.md` |
| P4a | numerical equivalence, CPU, seconds | **done, 14/14 terms agree**, `equivalence/report.md` |
| P4b | config provenance + divergence register | done, `repro/provenance.py` + `docs/divergence-register.md` |
| P4c | our arm, under the reference's outer loop | done, `repro/arms/ours.py` |
| P5 | comparison harness and the 5% gate | done, `repro/compare.py` |
| P6 | mjlab backend, `Ant-Flat` | |
| P7 | cluster wiring | |
| P8 | the campaign | |
