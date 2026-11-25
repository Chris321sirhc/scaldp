"""Scope: Affine policy action map and stable Gaussian tanh Jacobian.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: (B,A) to (B,A); log determinant (B,).
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: No draws.
Gradients: Attached gradients, unchanged operation order.
State identity: No state or module nesting.
Configuration: Explicit center and positive half-range; no teacher projection clamp.
"""

from __future__ import annotations
import math
import torch
from torch import nn


def affine_action(squashed, center, half_range):
    """Preserve dtype conversion, multiplication, then addition."""
    return (
        center.to(dtype=squashed.dtype) + half_range.to(dtype=squashed.dtype) * squashed
    )


def tanh_log_det(x):
    """Stable Gaussian tanh Jacobian; diffusion retains TanhTransform's call form."""
    return (2.0 * (math.log(2.0) - x - nn.functional.softplus(-2.0 * x))).sum(dim=-1)


__all__ = ["affine_action", "tanh_log_det"]
