"""Historical expert-disagreement distances, moved unchanged from the package-1 probe.

``distances`` and ``summarize`` keep the arithmetic of
``scripts/probe_expert_disagreement.py`` at 3ba2ccb: torch tensors, directed pairs
normalized by the on-family std, the training box projection with interior margin
``delta``. Which states enter (oracle family, first episode, state weighting) is the
collector's job in ``expert_disagreement``. This is the existing diagnostic, not a
final metric; H-E95 owns any successor.
"""

from __future__ import annotations

import torch

# The probe commit these kernels come from. Recorded here only: the saved
# disagreement.json schema stays as it was, so the version is not written into it.
DISAGREEMENT_METRIC_VERSION = "ct-expert-probe-package1@3ba2ccb"


def distances(actions, std, center, half_range, delta, action_scale=None):
    """All experts on identical states; normalized boxed and policy-unit distances."""
    if (half_range <= 0).any() or not 0 < delta < 1:
        raise ValueError("positive support and interior margin required")
    if (
        not torch.isfinite(actions).all()
        or not torch.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("actions and positive std must be finite")
    q = ((actions - center) / half_range).clamp(-1 + delta, 1 - delta)
    diff = q[:, None, :, :] - q[None, :, :, :]
    standardized = diff / (std[:, None, None, :] / half_range)
    return {
        "box_rms": diff.square().mean(-1).sqrt(),
        "policy_rms": (diff * half_range).square().mean(-1).sqrt(),
        "joint_target_rms": (
            diff * half_range * (1 if action_scale is None else action_scale)
        )
        .square()
        .mean(-1)
        .sqrt(),
        "policy_l2": (diff * half_range).square().sum(-1).sqrt(),
        "std_rms": standardized.square().mean(-1).sqrt(),
        "std_l2": standardized.square().sum(-1).sqrt(),
        "std_max_joint": standardized.abs().amax(-1),
    }


def summarize(chunks):
    result = {}
    for name, parts in chunks.items():
        values = torch.cat(parts).float()
        result[name] = {
            "mean": float(values.mean()),
            "p50": float(values.quantile(0.5)),
            "p90": float(values.quantile(0.9)),
            "p99": float(values.quantile(0.99)),
        }
        if name.startswith("std_"):
            result[name]["share_above"] = {
                str(t): float((values > t).float().mean()) for t in (1, 2, 3)
            }
    return result


PAIRWISE_BOX_METRIC_VERSION = "pairwise-box-rms/v1"


def mean_pairwise_box_rms(actions, center, half_range, delta):
    """Per-state mean over unordered pairs, using the historical box projection.

    Input is (states, experts, joints). Self-pairs never enter the reduction.
    Unlike the historical directed std metric, this distance is symmetric.
    """
    if actions.ndim != 3 or actions.shape[1] < 2 or actions.shape[2] == 0:
        raise ValueError("expected (states, at least two experts, joints)")
    center = torch.as_tensor(center, device=actions.device, dtype=actions.dtype)
    half_range = torch.as_tensor(half_range, device=actions.device, dtype=actions.dtype)
    if (
        center.shape != (actions.shape[2],)
        or half_range.shape != center.shape
        or not torch.isfinite(center).all()
        or not torch.isfinite(half_range).all()
        or (half_range <= 0).any()
        or not 0 < delta < 1
        or not torch.isfinite(actions).all()
    ):
        raise ValueError("finite actions, positive box and interior margin required")
    q = ((actions - center) / half_range).clamp(-1 + delta, 1 - delta)
    pairs = torch.triu_indices(
        actions.shape[1], actions.shape[1], 1, device=actions.device
    )
    return (q[:, pairs[0]] - q[:, pairs[1]]).square().mean(-1).sqrt().mean(-1)
