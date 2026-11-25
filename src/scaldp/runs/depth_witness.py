"""Scope: depth_smoke_witness records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.

Write the opt-in initial encoder snapshot for the Go2 depth smoke.
"""

import os
from pathlib import Path

import torch


TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
TASKS = frozenset({TASK, "Unitree-Go2-Stairs-G1Cmd-Depth"})
FLAG = "SCALDP_DEPTH_SMOKE_WITNESSES"


# R9 retained: trudi.depth_smoke_witness.write_initial_encoder only in VelocityOnPolicyRunner.learn.
# The pinned native caller may invoke only trudi.depth_smoke_witness.write_initial_encoder, our
# historical witness delegate. Never import learner assembly, teacher loading, managed evaluation or
# analysis from native training. The nested source remains read-only. Proxy caveat for pinned caller
# unitree_rl_mjlab/src/tasks/velocity/rl/runner.py; the native source is unchanged.
def write_initial_encoder(*, task_id, encoder, run_dir, dry_run=False):
    enabled = os.environ.get(FLAG, "")
    if enabled not in ("", "1"):
        raise ValueError(f"{FLAG} must be unset or '1'")
    if not enabled or dry_run:
        return None
    if task_id not in TASKS:
        raise ValueError(
            "depth smoke witness requires the declared depth task and encoder"
        )
    directory = Path(run_dir) if run_dir is not None else Path()
    if run_dir is None or not directory.is_absolute() or not directory.is_dir():
        raise ValueError(
            "depth smoke run directory must be an existing absolute directory"
        )
    encoder = (
        encoder()
        if callable(encoder) and not hasattr(encoder, "state_dict")
        else encoder
    )
    if encoder is None:
        raise ValueError(
            "depth smoke witness requires the declared depth task and encoder"
        )
    state = encoder.state_dict()
    if not state or any(
        not isinstance(value, torch.Tensor) for value in state.values()
    ):
        raise ValueError("depth smoke encoder must have a tensor-only state_dict")
    snapshot = {key: value.detach().cpu().clone() for key, value in state.items()}
    path = directory / "depth_encoder_init.pt"
    with path.open("xb") as stream:
        torch.save(snapshot, stream)
    return path


__all__ = ["FLAG", "Path", "TASK", "TASKS", "os", "torch", "write_initial_encoder"]
