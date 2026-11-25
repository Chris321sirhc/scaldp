#!/usr/bin/env python3
"""P1 artifact: prove the DMC and mjlab stacks coexist in one environment.

Imports are ordered deliberately. JAX must not preallocate the GPU before torch
and warp get a look at it, and mujoco_warp initialises CUDA on import, so the
order here is the order the trainers use.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import sys

failures: list[str] = []


def report(label: str, fn) -> None:
    try:
        print(f"  ok    {label:22s} {fn()}")
    except Exception as exc:  # noqa: BLE001 - the point is to collect every failure
        failures.append(label)
        print(f"  FAIL  {label:22s} {type(exc).__name__}: {exc}")


print("torch half")
import torch

report("torch", lambda: torch.__version__)
report("torch.cuda", lambda: f"available={torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")
report("tensordict", lambda: __import__("tensordict").__version__)

print("jax / playground half")
import jax

report("jax", lambda: jax.__version__)
report("jax devices", lambda: str(jax.devices()))
report("mujoco", lambda: __import__("mujoco").__version__)
report("mujoco_mjx", lambda: __import__("mujoco.mjx", fromlist=["mjx"]).__name__)
report("mujoco_playground", lambda: __import__("mujoco_playground").__name__)

print("mjlab half")
report("warp", lambda: __import__("warp").config.version)
report("mujoco_warp", lambda: __import__("mujoco_warp").__name__)
report("mjlab", lambda: __import__("mjlab").__name__)
report("rsl_rl", lambda: __import__("rsl_rl").__name__)

print("cross-stack allocation")


def cross() -> str:
    import jax.numpy as jnp

    j = jnp.ones((256, 256)) @ jnp.ones((256, 256))
    t = (torch.ones(256, 256, device="cuda") @ torch.ones(256, 256, device="cuda")).sum().item()
    return f"jax_sum={float(j.sum()):.0f} torch_sum={t:.0f}"


report("jax+torch on GPU", cross)

print()
if failures:
    print(f"FAILED: {', '.join(failures)}")
    sys.exit(1)
print("all imports clean - one environment serves both stacks")
