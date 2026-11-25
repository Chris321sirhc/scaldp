"""Scope: Actor, score, critic and constructor owners.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: No tensors allocated.
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: No draws.
Gradients: No graph.
State identity: No registered state.
Configuration: Submodule APIs.
"""

__all__ = []
