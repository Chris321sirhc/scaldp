"""Scope: evaluation.latency; composes existing policy, environment and publication interfaces.
Non-goals: No algorithm, protocol, logging or validation changes.
Shapes: Existing family observation/action and report shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve sampling and restore order; no added draws.
Gradients: Existing evaluation detach/no-grad boundaries.
State identity: No new module nesting or checkpoint keys.
Configuration: Existing family settings and frozen versioned contracts.

Policy inference latency against the control period.

Deployability is a two-sided claim. `eval_trudi_mjlab.py` has measured C-TruDi's
p95 against the 20 ms control period since the first campaign; the PPO half had no
equivalent, so every comparison of the two was missing half its data. The
measurement is identical for both -- warm up, then time single-environment policy
calls -- so it lives here once rather than being written twice and drifting.

The protocol: a fixed observation, `warmup` untimed calls to settle lazy CUDA
initialisation and kernel autotuning, then `samples` timed calls. The device
synchronise sits INSIDE the timed window, because a CUDA launch returns before the
work is done and timing without it measures queueing, not inference.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import torch


def measure_policy_latency(
    call: Callable[[], Any],
    device: str,
    *,
    warmup: int = 20,
    samples: int = 200,
    validate: Callable[[Any], None] | None = None,
) -> list[float]:
    """Time ``samples`` policy calls in milliseconds.

    ``call`` takes no arguments and returns the action; ``validate`` may raise on a
    malformed one. Validation runs inside the loop but outside the timed window.
    """
    synchronise = device.startswith("cuda")
    with torch.inference_mode():
        for _ in range(warmup):
            call()
        if synchronise:
            torch.cuda.synchronize()
        latencies: list[float] = []
        for _ in range(samples):
            started = time.perf_counter()
            action = call()
            if synchronise:
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000.0)
            if validate is not None:
                validate(action)
    return latencies


def latency_report(latencies: list[float], target_ms: float) -> dict[str, Any]:
    """The report fields both evaluators publish for a latency measurement.

    ``samples`` is included deliberately: a "p95" over one observation is not a p95,
    and the reader has to be able to tell the difference without reading the script.
    """
    import numpy as np

    p95 = float(np.percentile(latencies, 95))
    return {
        "policy_latency_p95_ms": p95,
        "policy_latency_mean_ms": float(np.mean(latencies)),
        "policy_latency_samples": len(latencies),
        "latency_target_ms": target_ms,
        "latency_pass": bool(p95 < target_ms),
    }


__all__ = [
    "Any",
    "Callable",
    "latency_report",
    "measure_policy_latency",
    "time",
    "torch",
]
