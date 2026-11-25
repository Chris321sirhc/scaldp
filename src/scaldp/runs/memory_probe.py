"""Scope: Opt-in process and GPU memory lines at learner update boundaries.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

PF4b memsmoke: stdout GPU memory probe (ruling PF4 item 7a, fix P1).

The window memory smoke (containers/kit/campaigns/2026-10-12-go2-depth-window-memsmoke.env)
must report, to stdout: torch.cuda.max_memory_allocated and
torch.cuda.max_memory_reserved after every update, and nvidia-smi's used GPU
memory at the end of the run. The trainer had no such logging (no
``max_memory_allocated`` anywhere under trudi/ before this file), so the probe
lives here and trudi/runner.py calls :func:`log_update_memory` once per update.

Every per-update line also carries ``torch_cuda_mem_used_bytes`` (P1):
``torch.cuda.mem_get_info()``'s ``total - free``, the device-wide used figure
that includes the simulator -- the 93 GiB measurement. On CPU the field is
omitted; the line must never crash a CPU run.

Everything is gated on ``SCALDP_MEMORY_PROBE=1`` (the campaign .env exports it;
containers/kit/train.sbatch forwards every ``SCALDP_*`` variable into the
container). Without the variable the probe is a no-op: no stdout, no CUDA query,
no subprocess -- existing runs are byte-identical. With it, the probe still only
prints and resets CUDA peak statistics; it touches no tensor, no RNG and no
metric, so numerics are unchanged.

The end-of-run nvidia-smi line is registered at the first probe call and fires
from ``atexit`` -- one call site in the trainer, no launcher hook. A killed
process skips it; a normal or exception exit prints it.
"""

from __future__ import annotations

import atexit
import os
import subprocess

ENV_FLAG = "SCALDP_MEMORY_PROBE"
_final_registered = False


def enabled() -> bool:
    """True when the campaign asked for memory probes (SCALDP_MEMORY_PROBE=1)."""
    return os.environ.get(ENV_FLAG, "") == "1"


def log_update_memory(update=None) -> None:
    """Print one update's torch.cuda peak memory to stdout; silent unless enabled.

    Peaks are the maxima since the previous call (the stats are reset after
    printing), so one line is one update's peak. ``torch_cuda_mem_used_bytes``
    is the device-wide ``total - free`` of ``torch.cuda.mem_get_info()``, the
    simulator included; it is omitted on CPU. Registers the end-of-run
    nvidia-smi line on first use.
    """
    if not enabled():
        return
    import torch

    if not torch.cuda.is_available():
        print(
            f"[memprobe] update={update} torch_cuda_max_memory_allocated_bytes=0 "
            f"torch_cuda_max_memory_reserved_bytes=0 cuda=unavailable",
            flush=True,
        )
        _register_final()
        return
    free, total = torch.cuda.mem_get_info()
    print(
        f"[memprobe] update={update} "
        f"torch_cuda_max_memory_allocated_bytes={torch.cuda.max_memory_allocated()} "
        f"torch_cuda_max_memory_reserved_bytes={torch.cuda.max_memory_reserved()} "
        f"torch_cuda_mem_used_bytes={total - free}",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    _register_final()


def log_gpu_memory() -> None:
    """Print nvidia-smi's used GPU memory to stdout (the run's final probe line)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        used = (
            result.stdout.strip().replace("\n", ", ")
            or f"no output (exit {result.returncode})"
        )
    except (OSError, subprocess.SubprocessError) as error:
        used = f"unavailable ({error})"
    print(f"[memprobe] final nvidia_smi_memory_used={used}", flush=True)


def _register_final() -> None:
    global _final_registered
    if _final_registered:
        return
    atexit.register(log_gpu_memory)
    _final_registered = True


__all__ = ["enabled", "log_update_memory", "log_gpu_memory", "ENV_FLAG"]
