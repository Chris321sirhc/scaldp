# P1 — One environment serves both stacks

**Answer: yes.** The two-profile fallback in the plan is not needed.
`paper-repro/pyproject.toml` + `uv.lock` resolve 177 packages on CPython 3.11, and both
halves import together and share the GPU.

| | resolved |
|---|---|
| torch | 2.7.1+cu126 (the reference's pin) |
| jax / jaxlib | 0.5.2 / 0.5.1 (the reference's pin) |
| mjlab | 1.2.0 |
| mujoco | 3.5.0 (shared by mjx and mujoco-warp) |
| mujoco-mjx | 3.5.0 |
| mujoco-warp | 3.5.0 |
| warp-lang | 1.12.0 |
| numpy | 1.26.4 (satisfies the reference's `numpy<2.0`) |
| tensordict | 0.14.0 |
| playground | git `1699a6d3d9996f2e8391791d55c2d91eccbe33ba` |

The offline worry was `numpy<2.0` in the reference core against `numpy 2.4.6` in
`containers/uv.lock`. It was a false alarm: nothing in the mjlab half *requires* numpy ≥ 2,
so the resolver simply picked 1.26.4 for everything. mjlab also declares `torch` with no
version bound, which is what lets the reference's 2.7.1 pin stand.

Verify with `uv run python scripts/stack_smoke.py`.

## Two things that will bite on the cluster

**1. jaxlib 0.5.1 will not load on a modern kernel without a fix.**
`jaxlib/xla_extension.so` ships with `GNU_STACK` marked `RWE`. Kernels from roughly 6.x on
refuse it:

```
ImportError: .../jaxlib/xla_extension.so: cannot enable executable stack
as shared object requires: Invalid argument
```

The marker is a build artifact — an assembly object missing a `.note.GNU-stack` section makes
the linker mark the whole library conservatively — not a real requirement.
`scripts/fix_execstack.py` clears it with `patchelf --clear-execstack`, verifies the flag is
gone, and is idempotent. It scans the whole environment; today exactly one library is marked.

**This must run after every `uv sync`**, so it belongs in the Containerfile and in any cluster
setup path, not in a README step someone forgets. Local kernel here is 7.1.9-arch1-2.
bwUniCluster's is older and may accept the flag as-is, but the script is a no-op there, so run
it unconditionally rather than branching on the site.

**2. `import mujoco_playground` git-clones `mujoco_menagerie` on first use.**
It lands *inside site-packages*, at
`.venv/lib/python3.11/site-packages/mujoco_playground/external_deps/mujoco_menagerie`,
pinned to commit `14ceccf557cc47240202f2354d684eca58ff8de4`. A compute node with no outbound
network will fail here, and the failure looks like an env-construction error rather than a
download error. Warm it at image-build time — one `import mujoco_playground` in the
Containerfile — so it is baked into the image rather than fetched per job. It is not needed
for the DMC tasks themselves (menagerie holds robot models), but the import path fetches it
regardless.

## Consequence for the plan

Plan risk 2 ("`playground` is an unpinned git dependency") is closed: the fork resolved
cleanly and `pyproject.toml` now pins the rev explicitly. Plan risk 3 (12 GB local GPU) is
untouched and still gets tested at P3. The two-profile fallback is dropped.
