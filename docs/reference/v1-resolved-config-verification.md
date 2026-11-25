# V1 — resolved-config equality dump (D14 evidence)

> **What this is:** the compute-free verification W1 item **V1** specifies, run 2026-08-18
> to settle **D14** — whether `8457c32` may replace `d9e1f11` as the canonical
> `unitree_rl_mjlab` pin. **Verdict: byte-equal. The condition of D14 option A is met.**
> Authorized by Chris as **D24** (container-local, read-only).
> ADR: `.agent/decisions.md` 2026-08-18.

## What was compared

Three trees, four terrain families each, every resolved field of the env config:

| Point | What it is |
|---|---|
| `d9e1f11` | The canonical pin named by the task-suite ADR |
| `8457c32` | The live pin — `12691f0` (karam's `noisy_scan` rework) + `8457c32` (karam's structural `env_cfg` cleanup, without the ccd cap) on top |
| working tree | `8457c32` **plus the uncommitted MoE work** (`unitree_g1_moe_env_cfg`, `rl_cfg.py`, and the two untracked `mdp/` files) |

The first two came from clean `git worktree` checkouts; the third is the tree as it stands.

## Result

All three dumps are **identical**, 209333 bytes, SHA-256:

```
9743ad1eb5a56a427a6b16922405645bcd8312e0792d36b7253c5310260cb21d
```

Two conclusions, and they are separate claims:

1. **`8457c32` is a contract-equivalent successor to `d9e1f11`** for all four families. The
   two commits are contract-preserving in fact, not only by assertion, which is exactly
   what D14 option A required before the pin moves.
2. **The uncommitted MoE work does not perturb the four families' contracts.** It is purely
   additive — a new factory plus new modules. That is a precondition for item **I0**
   committing it, not a licence to launch against an uncommitted tree.

## V4 rides along — the field spot-check

The dump also discharges verification item **V4**. Every field of the shared specialist
contract (W1 §A.2) resolves as documented, on all four families:

| Field | Resolved | §A.2 expects |
|---|---|---|
| `sim.mujoco.ccd_iterations` | **500** | 500 — upstream's `min(.., 250)` cap stays rejected (approval item 1.1) |
| `sim.mujoco.timestep` / `decimation` | 0.005 / 4 → **50 Hz** | 50 Hz |
| `episode_length_s` | **20.0** → 1000 steps max | 20.0 |
| `sim.nconmax` | **140** | ≥ 140 train |
| `commands.twist.ranges.lin_vel_y` | **[0.0, 0.0]** | the lateral lock holds (G4) |
| `commands.twist.ranges.lin_vel_x` / `ang_vel_z` | [0.0, 1.0] / [−1.0, 1.0] | as documented |
| `scene.terrain.max_init_terrain_level` | **2** | the G1 override of the base 5 |
| `terrain_generator.difficulty_range` | **[0.0, 1.0]** | lifted from (0.0, 0.6) by the specialist helper |
| `curriculum` terms | `['terrain_levels']` | `command_vel` popped |
| actor `height_scan` | `mjlab.envs.mdp.observations.height_scan`, `noise = Unoise(-0.1, 0.1, operation=add)` | the mode §A.2 calls `clean` |

**One naming correction for §A.2:** the velocity command term resolves as `commands.twist`,
not `commands.base_velocity`. Cosmetic, but any script reaching for the ranges by path
needs the real key.

**The last row is the D19 fact, in machine-readable form.** The mode §A.2 and the ratified
contract call `clean` carries `Unoise(±0.1)` on every one of the actor's 187 rays. That is
why the label was renamed and why a genuinely noise-free path is now registered separately
(ADR 2026-08-18).

## Extension: `b9ca950`, the live pin (2026-08-24)

Re-run to close the gap between the last dumped tree and the pin the repository actually
sits on. Three commits separate them — `fe9b39a`, `f3979fb`, `b9ca950` — and only the first
two had partial diff-based verification. `b9ca950` had none, and it touches
`src/tasks/velocity/mdp/curriculums.py` (+256/−1) where `terrain_levels` is a live
curriculum term for all four families, so contract-neutrality could not be assumed from the
diff.

| Point | Bytes | SHA-256 |
|---|---:|---|
| `d9e1f11` / `8457c32` | 209333 | `9743ad1eb5a56a427a6b16922405645bcd8312e0792d36b7253c5310260cb21d` |
| `b9ca950` | 209336 | `6c8fef4669fa24ea455b34ad6c9d6023dbe1a2a2997ce988193cc9c9b4cd628a` |

**Not byte-equal — and the entire difference is one key name.** The three-byte delta is the
family key `roughonly` (9 chars) → `random_rough` (12 chars), which is the documented D19
rename landed in `f3979fb`. Renaming that single top-level key and re-serializing both
dumps with sorted keys yields **identical** documents:

```python
a['families']['random_rough'] = a['families'].pop('roughonly')
json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)   # True
```

**Zero value differences on any field of any family.** So `b9ca950` is a contract-equivalent
successor to `d9e1f11` for all four families, on the same standard D14 required. The opt-in
`TerrainCurriculumAudit` recorder added by that commit is contract-neutral **in fact**, not
only by the claim in its docstring — it is attached to the environment rather than to the
curriculum term's parameters, so the curriculum arithmetic is untouched when auditing is
disabled.

This is load-bearing beyond bookkeeping: the D1 diagnostic hard-pins to `b9ca950` and
refuses any other value (`containers/kit-trudi-d1-slopes.sbatch:20`, exit 2), so D1's
evidence rests on this tree.

ADR: `.agent/decisions.md` 2026-08-24, *Q13 and Q16 are closed*.

## Reproducing it

`scripts/dump_resolved_env_config.py` constructs each family's config and serializes every
field deterministically. It does not create a simulation, step physics, roll out, or train
— which is what keeps it container-local work under the 2026-08-14 hold.

```bash
git -C unitree_rl_mjlab worktree add --detach /tmp/tree-<commit> <commit>
podman run --rm --network none --device nvidia.com/gpu=all --ipc=host \
  -e MUJOCO_GL=egl -e PYTHONPATH=/tree \
  -v "$PWD/scripts":/workspace/scripts:ro -v /tmp/tree-<commit>:/tree:ro -v /tmp/out:/out \
  -v "$PWD/.cache/warp":/root/.cache/warp \
  -w /workspace localhost/unitree-rl-mjlab:latest \
  python scripts/dump_resolved_env_config.py --out /out/resolved-<commit>.json
```

`MUJOCO_GL=osmesa` fails on this image (`OpenGL.raw.GL._errors` cannot initialise);
`egl` with the GPU device works. The GPU is used to satisfy the import chain, not to
compute — the run is offline (`--network none`) and takes seconds.

The three JSON dumps are retained locally at `artifacts/v1-resolved-config/`, which is
gitignored. They are reproducible from the script above, and the SHA-256 stated here is
the claim; the files are the convenience copy.
