"""Compatibility forwarder. Logic lives in trudi.runs.depth_witness.
Kept because: Pinned nested native PPO runner imports the depth witness; nested source is untouched in P6a.
Do not edit or patch this module."""

# R9 retained: trudi.depth_smoke_witness.write_initial_encoder only in VelocityOnPolicyRunner.learn.
# The pinned native caller may invoke only trudi.depth_smoke_witness.write_initial_encoder, our
# historical witness delegate. Never import learner assembly, teacher loading, managed evaluation or
# analysis from native training. The nested source remains read-only. Proxy caveat for pinned caller
# unitree_rl_mjlab/src/tasks/velocity/rl/runner.py; the native source is unchanged.
from scaldp.runs.depth_witness import (
    FLAG,
    Path,
    TASK,
    TASKS,
    os,
    torch,
    write_initial_encoder,
)

__all__ = ["FLAG", "Path", "TASK", "TASKS", "os", "torch", "write_initial_encoder"]
