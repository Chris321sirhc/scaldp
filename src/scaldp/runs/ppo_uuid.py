"""Scope: Preserve scheduler GPU UUID masks at native PPO startup on KISSKI.
Non-goals: No environment, PPO algorithm or observation changes.
Shapes: GPU selector returns the selected mask tokens and device count.
Dtype/device: Preserve the scheduler's GPU or MIG UUIDs without ordinal remapping.
RNG: No random draws.
Gradients: No tensor operations or training graphs.
State identity: Native producer owns run identity, checkpoints and continuation.
Configuration: Existing native PPO CLI; UUID masks come from Slurm.

Keep scheduler UUID masks intact for native PPO on KISSKI MIG devices.
"""

from __future__ import annotations

import os
import re
import runpy

__all__ = ["uuid_selection", "main"]


def uuid_selection(gpu_ids, visible: str):
    """Select within a UUID mask without replacing it with physical ordinals."""
    devices = [token.strip() for token in visible.split(",") if token.strip()]
    if not devices or not all(re.fullmatch(r"(?:MIG|GPU)-[0-9a-fA-F-]+", token) for token in devices):
        raise ValueError("expected a scheduler GPU UUID mask")
    if gpu_ids is None:
        return None, 0
    selected = devices if gpu_ids == "all" else [devices[index] for index in gpu_ids]
    return selected, len(selected)


def main():
    import mjlab.utils.gpu as gpu

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible.startswith(("MIG-", "GPU-")):
        # Validate before loading the producer; CUDA keeps the assigned slice.
        uuid_selection("all", visible)
        gpu.select_gpus = lambda ids: uuid_selection(ids, visible)
        print(f"[kisski-gpu] preserving scheduler UUID mask: {visible}", flush=True)
    runpy.run_path("scripts/train.py", run_name="__main__")


if __name__ == "__main__":
    main()
