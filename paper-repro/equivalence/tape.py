"""A shared, deterministic noise tape.

The two actors draw their randomness through different entry points. Ours calls
`torch.randn(..., generator=g)` for both the prior and each transition. The
reference draws its prior through `Independent(Normal(...)).rsample()`, which
bottoms out in `Tensor.normal_`, and each transition through `torch.randn_like`.

Seeding the global RNG identically is therefore not enough: the two sides consume
different numbers and kinds of RNG calls. The tape replaces all three entry points
with a fixed sequence of pre-drawn blocks, handed out in call order.

If the two sides request different shapes, or a different number of draws, the tape
raises instead of quietly returning something plausible. That mismatch would itself
be a finding, and a silent one is worse than a loud one.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch


@dataclass
class NoiseTape:
    """A fixed list of standard-normal blocks, replayed in order."""

    blocks: list[torch.Tensor]
    label: str = ""
    index: int = 0
    requested: list[tuple[int, ...]] = field(default_factory=list)

    @classmethod
    def draw(cls, shapes: list[tuple[int, ...]], seed: int = 0, label: str = "") -> "NoiseTape":
        generator = torch.Generator().manual_seed(seed)
        return cls(
            blocks=[torch.randn(*shape, generator=generator) for shape in shapes],
            label=label,
        )

    def rewind(self) -> None:
        self.index = 0
        self.requested = []

    def next(self, shape: tuple[int, ...]) -> torch.Tensor:
        shape = tuple(shape)
        self.requested.append(shape)
        if self.index >= len(self.blocks):
            raise RuntimeError(
                f"{self.label}: asked for noise draw #{self.index + 1} of shape {shape}, "
                f"but the tape holds {len(self.blocks)}. The two implementations disagree "
                f"on how many random draws a chain takes."
            )
        block = self.blocks[self.index]
        if tuple(block.shape) != shape:
            raise RuntimeError(
                f"{self.label}: noise draw #{self.index + 1} asked for shape {shape}, "
                f"tape holds {tuple(block.shape)}. The two implementations disagree on "
                f"draw order or shape."
            )
        self.index += 1
        return block


@contextlib.contextmanager
def replayed(tape: NoiseTape):
    """Route torch.randn, torch.randn_like and Tensor.normal_ through `tape`."""
    tape.rewind()
    real_randn = torch.randn
    real_randn_like = torch.randn_like
    real_normal_ = torch.Tensor.normal_

    def fake_randn(*size, **kwargs):
        if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
            size = tuple(size[0])
        return tape.next(tuple(size)).to(dtype=kwargs.get("dtype") or torch.get_default_dtype())

    def fake_randn_like(tensor, **kwargs):
        return tape.next(tuple(tensor.shape)).to(dtype=tensor.dtype)

    def fake_normal_(self, mean=0.0, std=1.0, generator=None):
        with torch.no_grad():
            self.copy_(tape.next(tuple(self.shape)))
        return self

    torch.randn = fake_randn
    torch.randn_like = fake_randn_like
    torch.Tensor.normal_ = fake_normal_
    try:
        yield tape
    finally:
        torch.randn = real_randn
        torch.randn_like = real_randn_like
        torch.Tensor.normal_ = real_normal_
