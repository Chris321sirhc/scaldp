"""Existing grouped actor input adaptation; no teacher or critic view selection."""

from __future__ import annotations
from collections.abc import Mapping
import torch


def _groups(groups):
    if not isinstance(groups, Mapping) or not {"actor", "camera"} <= groups.keys():
        raise ValueError("depth policy requires actor and camera observation groups")
    a, c = groups["actor"], groups["camera"]
    if (
        not torch.is_tensor(a)
        or a.ndim != 2
        or a.shape[1] != 47
        or not torch.is_tensor(c)
        or c.ndim != 4
        or tuple(c.shape[1:]) != (1, 58, 87)
        or a.shape[0] != c.shape[0]
        or a.device != c.device
    ):
        raise ValueError(
            "depth policy groups must be actor (N,47) and camera (N,1,58,87)"
        )
    if (
        not torch.isfinite(a).all()
        or not torch.isfinite(c).all()
        or torch.any(c < -0.5)
        or torch.any(c > 0.5)
    ):
        raise ValueError(
            "depth policy groups contain non-finite values or out-of-range depth"
        )
    from tensordict import TensorDict

    return TensorDict(
        {"actor": a, "camera": c}, batch_size=[a.shape[0]], device=a.device
    )
