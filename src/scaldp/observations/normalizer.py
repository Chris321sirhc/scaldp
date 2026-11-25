"""Scope: EmpiricalNormalizer owns streaming statistics; DepthNormalizer inherits
that implementation and adds packed-depth prefix selection and schema metadata.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: (B,O); depth (B,5093) statistics cover 47 columns.
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: No draws.
Gradients: Statistics update under no_grad; forward retains input gradients.
State identity: mean, var, count buffers and pre/post Chan semantics unchanged.
Configuration: eps and chan_delta; fixed depth camera shape.
"""

from __future__ import annotations

import contextlib

import torch
from torch import nn
from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM, TRANSPORT_DIM


class EmpiricalNormalizer(nn.Module):
    """Streaming normalizer using the corrected ``sqrt(var + eps)`` convention."""

    # Shape adapters may override these hooks and delegate the statistics math.
    __hooks__ = ("update", "forward")

    def __init__(
        self, size: int, eps: float = 1e-2, *, chan_delta: str = "pre"
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        if chan_delta not in {"pre", "post"}:
            raise ValueError(f"chan_delta must be 'pre' or 'post', got {chan_delta!r}")
        # ``pre`` is Chan's correct offset, read before the running mean moves.
        # ``post`` reproduces the reference's offset calculation for a parity rerun.
        self.chan_delta = chan_delta
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.updates_enabled = True

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        if not self.updates_enabled or values.numel() == 0:
            return
        values = values.detach().reshape(-1, self.mean.numel()).to(self.mean.dtype)
        batch_count = values.shape[0]
        batch_mean = values.mean(dim=0)
        batch_var = values.var(dim=0, unbiased=False)
        if self.count.item() == 0:
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var)
            self.count.fill_(batch_count)
            return
        total = self.count + batch_count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (batch_count / total)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        if self.chan_delta == "post":
            # The reference reads its running mean after updating it. This deliberately
            # retains that underestimating variant behind an explicit switch.
            delta = batch_mean - new_mean
        m2 = m_a + m_b + delta.square() * self.count * batch_count / total
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / torch.sqrt(self.var + self.eps)

    @contextlib.contextmanager
    def frozen(self):
        previous = self.updates_enabled
        self.updates_enabled = False
        try:
            yield self
        finally:
            self.updates_enabled = previous


class DepthNormalizer(EmpiricalNormalizer):
    """Normalize the proprioception prefix and pass normalized depth through."""

    def __init__(
        self,
        eps: float = 1e-2,
        *,
        chan_delta: str = "pre",
        camera_shape: tuple[int, int, int] = CAMERA_SHAPE,
    ) -> None:
        if tuple(camera_shape) != CAMERA_SHAPE:
            raise ValueError(f"depth normalizer requires camera_shape={CAMERA_SHAPE}")
        super().__init__(PROPRIO_DIM, eps=eps, chan_delta=chan_delta)

    @staticmethod
    def _validate(values: torch.Tensor) -> None:
        if (
            not torch.is_tensor(values)
            or values.ndim != 2
            or values.shape[1] != TRANSPORT_DIM
        ):
            raise ValueError(f"depth observations must have shape (B,{TRANSPORT_DIM})")

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        self._validate(values)
        super().update(values[:, :PROPRIO_DIM])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        self._validate(values)
        proprio = super().forward(values[:, :PROPRIO_DIM])
        return torch.cat((proprio, values[:, PROPRIO_DIM:]), dim=1)

    def schema(self) -> dict[str, object]:
        """Versioned checkpoint metadata; tensor statistics stay in state_dict."""
        return {
            "version": 1,
            "kind": "proprio_camera_identity",
            "statistic_width": PROPRIO_DIM,
            "camera_shape": list(CAMERA_SHAPE),
            "eps": self.eps,
            "chan_delta": self.chan_delta,
        }


__all__ = ["EmpiricalNormalizer", "DepthNormalizer"]
