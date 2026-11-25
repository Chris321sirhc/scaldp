"""Scope: Ordered MLP construction.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: (B,in_dim) to (B,out_dim).
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: nn.Linear constructors consume the global torch stream in historical order; forward draws nothing.
Gradients: Forward retains gradients; hl_gauss targets use caller detach policy.
State identity: Historical attribute names, constructor order and buffer names remain unchanged.
Configuration: Existing widths, layers, activation, time and support options.
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def _mlp(
    in_dim: int,
    out_dim: int,
    width: int,
    layers: int,
    final: nn.Module | None = None,
    *,
    norm: type[nn.Module] | None = None,
    norm_positions: set[int] | None = None,
    input_activation: bool = False,
    output_init: float | None = None,
    activation: type[nn.Module] = nn.SiLU,
) -> nn.Sequential:
    modules: list[nn.Module] = []
    current = in_dim
    if input_activation:
        modules.append(activation())
    norm_positions = norm_positions or set(range(layers))
    for index in range(layers):
        modules.append(nn.Linear(current, width))
        if norm is not None and index in norm_positions:
            modules.append(norm(width))
        modules.append(activation())
        current = width
    output = nn.Linear(current, out_dim)
    if output_init is not None:
        with torch.no_grad():
            output.weight.mul_(output_init)
            output.bias.zero_()
    modules.append(output)
    if final is not None:
        modules.append(final)
    return nn.Sequential(*modules)


__all__ = ["_mlp"]
