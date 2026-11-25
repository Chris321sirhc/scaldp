"""Scope: Consumer stream selection and reset-clamped window indices.
Non-goals: No logging or evaluation protocol changes.
Shapes: Explicit schema dimensions; batched depth rows and per-env windows.
Dtype/device: Preserve caller dtype/device.
RNG: Preserve privfb construction and sampling order.
Gradients: Preserve collection detach and training graphs.
State identity: Preserve privfb parameter names and checkpoint fields.
Configuration: Optional observation history and explicit encoder schemas.

Consumer stream selection and window index math.

The window rule, used by every function here: a ``done`` at step t means step
t+1 starts a new episode. Window rows are ordered oldest first: row j of an
n-frame window with stride k reads step ``t - (n-1-j)*k``, so the last row is
step t itself. A row that reaches before the episode start repeats the first
frame of the episode (``reset: repeat_first``): the index clamps to ``ep_start``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from scaldp.observations.specs import ObservationSpec


from scaldp.observations.specs import select_inputs

def actor_camera_shape(config):
    """Actor transport from the resolved run contract, with legacy task fallback."""
    if config.get("contract", {}).get("actor_reads_camera") is False:
        return None
    from scaldp.tasks import get_task_spec

    task = config.get("task_id")
    return get_task_spec(task).camera_shape if task is not None else None


def window_indices(
    t: int, ep_start: int, stride: int, n_frames: int
) -> tuple[int, ...]:
    """Window indices for one (step, env) as plain python ints, oldest first.

    Row j reads ``max(t - (n-1-j)*stride, ep_start)``: the offsets ``0, k, ...,
    (n-1)k`` are generated newest first and returned oldest first, and the clamp
    to ``ep_start`` is the ``repeat_first`` reset semantics.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    return tuple(
        max(t - (n_frames - 1 - j) * stride, ep_start) for j in range(n_frames)
    )


def window_gather_indices(
    time_idx: torch.Tensor,
    ep_start: torch.Tensor,
    stride: int,
    n_frames: int,
) -> torch.Tensor:
    """Vectorised :func:`window_indices` over torch tensors.

    ``time_idx`` and ``ep_start`` broadcast against each other; the result has
    shape ``(*broadcast, n_frames)`` with the oldest frame first along the final
    axis, the same order as :func:`window_indices`. Index helper only: no model
    code.
    """
    import torch

    offsets = (
        n_frames - 1 - torch.arange(n_frames, device=time_idx.device, dtype=torch.long)
    ) * stride
    times = time_idx.to(torch.long).unsqueeze(-1)
    starts = ep_start.to(torch.long).unsqueeze(-1)
    return torch.maximum(times - offsets, starts)


def episode_start(
    dones: torch.Tensor, carry: torch.Tensor | None = None
) -> torch.Tensor:
    """First index of the current episode per (t, env).

    ``dones`` is a (T, N) bool tensor; ``carry`` is a (N,) long tensor of
    episode-start indices entering step 0 (default zeros). Rule: a ``done`` at
    step t means step t+1 starts a new episode, so step t+1's episode start is
    t+1 while step t itself still belongs to the ending episode. The boundary
    candidates go through a ``cummax``; a ``where`` keeps the carry for the
    leading stretch before the first boundary, so the carry may be any index,
    including one from before this rollout.
    """
    import torch

    if dones.ndim != 2:
        raise ValueError(f"dones must be (T, N), got shape {tuple(dones.shape)}")
    steps, envs = dones.shape
    device = dones.device
    if carry is None:
        carry = torch.zeros(envs, dtype=torch.long, device=device)
    # shifted[t] = dones[t-1]: a new episode starts at t exactly when step t-1 ended one.
    shifted = torch.zeros((steps, envs), dtype=torch.long, device=device)
    if steps > 1:
        shifted[1:] = dones[:-1].to(torch.long)
    positions = (
        torch.arange(steps, dtype=torch.long, device=device).unsqueeze(1) * shifted
    )
    last_boundary = torch.cummax(positions, dim=0).values
    seen = torch.cumsum(shifted, dim=0) > 0
    return torch.where(
        seen, last_boundary, carry.to(torch.long).unsqueeze(0).expand(steps, envs)
    )


__all__ = ["select_inputs", "window_indices", "window_gather_indices", "episode_start"]
