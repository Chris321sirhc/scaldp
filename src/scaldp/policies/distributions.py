"""Scope: Elementwise diagonal Normal KL.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Broadcast normal parameters; caller owns reduction axes.
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: No draws.
Gradients: Inputs retain gradients; caller owns reference detach.
State identity: No state.
Configuration: No estimator or entropy merging.
"""

from __future__ import annotations
import torch


def diagonal_normal_kl(mean, std, reference_mean, reference_std):
    """Elementwise KL(N(mean,std) || N(reference_mean,reference_std))."""
    return (
        torch.log(reference_std / std)
        + (std.square() + (mean - reference_mean).square())
        / (2.0 * reference_std.square())
        - 0.5
    )


__all__ = ["diagonal_normal_kl"]
