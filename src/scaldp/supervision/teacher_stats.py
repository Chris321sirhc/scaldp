"""Scope: Per-family teacher action statistics.
Non-goals: No run lifecycle or writer ownership.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws.
Gradients: Reporting adds no graph.
State identity: Preserve historical serialized lookup paths.
Configuration: Existing settings and validation contracts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class TeacherActionStats:
    """Literal PPO means over valid routed samples, weighted by coordinates.

    Control-plane P3 amendment: unbounded teacher means have nominal exceedance,
    not saturation. Call before any teacher-box coordinate conversion.
    """

    def __init__(self, families: Sequence[str]) -> None:
        self.families = tuple(families)
        if (
            not self.families
            or any(
                not isinstance(family, str) or not family for family in self.families
            )
            or len(set(self.families)) != len(self.families)
        ):
            raise ValueError(
                "teacher action stats require distinct configured families"
            )
        self.reset()

    def reset(self) -> None:
        self.counts = [0] * len(self.families)
        self.absolute = [0.0] * len(self.families)
        self.exceedances = [0] * len(self.families)

    def observe(self, actions: Any, labels: Any = None, valid: Any = None) -> None:
        import torch

        with torch.no_grad():
            if actions.ndim != 2 or actions.shape[1] == 0:
                raise ValueError(
                    "teacher action stats require an [environment, joint] tensor"
                )
            if labels is None:
                if len(self.families) != 1:
                    raise ValueError("multiple teacher families require oracle labels")
                labels = torch.zeros(
                    actions.shape[0], dtype=torch.long, device=actions.device
                )
            if valid is None:
                valid = torch.ones(
                    actions.shape[0], dtype=torch.bool, device=actions.device
                )
            if (
                labels.shape != actions.shape[:1]
                or valid.shape != actions.shape[:1]
                or valid.dtype != torch.bool
            ):
                raise ValueError(
                    "teacher labels and validity must match environment rows"
                )
            if labels.dtype not in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                raise ValueError("teacher oracle labels must be integer indices")
            if bool((valid & ((labels < 0) | (labels >= len(self.families)))).any()):
                raise ValueError("valid teacher samples require a configured family")
            for index in range(len(self.families)):
                selected = actions[(labels == index) & valid].detach().abs()
                if selected.numel():
                    self.counts[index] += selected.numel()
                    self.absolute[index] += float(selected.sum())
                    self.exceedances[index] += int((selected > 1.0).sum())

    def drain(self) -> dict[str, float]:
        metrics = {}
        for index, family in enumerate(self.families):
            if self.counts[index]:
                metrics[f"teacher/{family}/action_abs_mean"] = (
                    self.absolute[index] / self.counts[index]
                )
                metrics[f"teacher/{family}/action_nominal_exceedance"] = (
                    self.exceedances[index] / self.counts[index]
                )
        self.reset()
        return metrics


# Preserve the historical pickle lookup path.
TeacherActionStats.__module__ = "scaldp.runs.telemetry"
TeacherActionStats.__init__.__module__ = "scaldp.runs.telemetry"
TeacherActionStats.reset.__module__ = "scaldp.runs.telemetry"
TeacherActionStats.observe.__module__ = "scaldp.runs.telemetry"
TeacherActionStats.drain.__module__ = "scaldp.runs.telemetry"

__all__ = ["Any", "Sequence", "TeacherActionStats"]
