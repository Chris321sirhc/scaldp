"""Versioned raw diagnostic panels. No simulator or analysis dependencies."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from scaldp.eval.results import atomic_write_json, sha256_facts
from .disagreement_metrics import PAIRWISE_BOX_METRIC_VERSION, mean_pairwise_box_rms

SCHEMA = "expert-disagreement/v2"
LABELS = (
    "state_id",
    "episode_id",
    "episode_step",
    "env_id",
    "family_index",
    "row",
    "column",
)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_records(records, families, action_dim, observation_dim=234):
    """Reject inconsistent raw arrays before publishing a chunk."""
    required = {*LABELS, "valid", "observations", "expert_actions"}
    if required - records.keys():
        raise ValueError(
            "missing raw fields: " + str(sorted(required - records.keys()))
        )
    n = len(records["state_id"])
    if not n or any(len(v) != n for v in records.values()):
        raise ValueError("empty or inconsistent raw state count")
    for key in LABELS:
        x = records[key]
        if x.shape != (n,) or not np.issubdtype(x.dtype, np.integer):
            raise ValueError("invalid integer label: " + key)
    if len(np.unique(records["state_id"])) != n:
        raise ValueError("duplicate state id")
    if any(
        np.any(records[key] < 0)
        for key in ("state_id", "episode_id", "episode_step", "env_id")
    ):
        raise ValueError("negative state/episode label")
    if records["valid"].shape != (n,) or records["valid"].dtype != np.bool_:
        raise ValueError("valid must be a boolean vector")
    if np.any(
        (records["family_index"] < 0) | (records["family_index"] >= len(families))
    ):
        raise ValueError("family index out of range")
    if type(observation_dim) is not int or observation_dim not in (234, 388):
        raise ValueError("unsupported scan observation width")
    if records["observations"].shape != (n, observation_dim):
        raise ValueError(f"scan experts require raw observations (N,{observation_dim})")
    if records["expert_actions"].shape != (n, len(families), action_dim):
        raise ValueError("expert action shape mismatch")
    if "student_actions" in records and records["student_actions"].shape != (
        n,
        action_dim,
    ):
        raise ValueError("student action shape mismatch")
    for key, value in records.items():
        if value.dtype.kind not in "bifu" or not np.isfinite(value).all():
            raise ValueError("raw records must be finite numeric arrays: " + key)
    return n


class PanelWriter:
    """An exclusive directory; failed attempts cannot masquerade as fixed panels."""

    def __init__(self, output, metadata):
        self.path = Path(output)
        self.metadata = dict(metadata)
        m = self.metadata
        for key in (
            "panel_id",
            "panel_kind",
            "families",
            "action_center",
            "action_half_range",
            "projection_delta",
            "joint_order",
            "sources",
            "condition",
            "suite",
            "controller",
        ):
            if key not in m:
                raise ValueError("missing panel metadata: " + key)
        if m["panel_kind"] not in ("headline", "student"):
            raise ValueError("unsupported panel kind")
        if len(m["families"]) != 4 or len(set(m["families"])) != 4:
            raise ValueError("four unique expert families required")
        if len(m["joint_order"]) != 12 or len(set(m["joint_order"])) != 12:
            raise ValueError("Go2 joint order requires 12 unique joints")
        if m["panel_kind"] == "student" and any(
            m.get(k) is None for k in ("cell_id", "seed")
        ):
            raise ValueError("student panel requires cell_id and seed")
        if m["panel_kind"] == "headline" and any(
            m.get(k) is not None for k in ("cell_id", "seed")
        ):
            raise ValueError("headline cannot carry student cell/seed")
        mean_pairwise_box_rms(
            torch.zeros(1, 4, 12),
            m["action_center"],
            m["action_half_range"],
            m["projection_delta"],
        )
        self.manifest = {
            **m,
            "schema": SCHEMA,
            "metric_version": PAIRWISE_BOX_METRIC_VERSION,
            "state": "collecting",
            "chunks": [],
            "summary": [],
            "sampling": "all active first-episode states; state-weighted; invalid retained but excluded",
            "replay": "metric recomputation from stored inputs/actions; no simulator replay guarantee",
        }
        self.path.mkdir(parents=True, exist_ok=False)
        self._next_id = 0
        self._totals = {f: [0, 0.0] for f in m["families"]}
        self._save()

    def _save(self):
        atomic_write_json(self.path / "manifest.json", self.manifest)

    def append(self, records):
        if self.manifest["state"] != "collecting":
            raise ValueError("fixed panel is already complete")
        records = {k: np.asarray(v) for k, v in records.items()}
        m = self.metadata
        n = validate_records(records, m["families"], 12, m.get("observation_dim", 234))
        if not np.array_equal(
            records["state_id"], np.arange(self._next_id, self._next_id + n)
        ):
            raise ValueError("state IDs must be sequential across chunks")
        if ("student_actions" in records) != (m["panel_kind"] == "student"):
            raise ValueError("student action presence differs from panel kind")
        values = mean_pairwise_box_rms(
            torch.from_numpy(records["expert_actions"]),
            m["action_center"],
            m["action_half_range"],
            m["projection_delta"],
        ).numpy()
        chunk = self.path / f"states-{len(self.manifest['chunks']):06d}.npz"
        np.savez_compressed(chunk, **records)
        self.manifest["chunks"].append(
            {"path": chunk.name, "sha256": file_hash(chunk), "states": n}
        )
        for i, f in enumerate(m["families"]):
            kept = records["valid"] & (records["family_index"] == i)
            self._totals[f][0] += int(kept.sum())
            self._totals[f][1] += float(values[kept].astype(np.float64).sum())
        self._next_id += n
        self._save()

    def finish(self):
        if self.manifest["state"] != "collecting":
            raise ValueError("fixed panel is already complete")
        if not self.manifest["chunks"]:
            raise ValueError("cannot finish an empty panel")
        self.manifest["summary"] = [
            {
                "family": f,
                "states": n,
                "mean_pairwise_box_rms": total / n if n else None,
            }
            for f, (n, total) in self._totals.items()
        ]
        self.manifest["state"] = "complete"
        self.manifest["panel_fingerprint"] = sha256_facts(
            {
                k: v
                for k, v in self.manifest.items()
                if k not in ("summary", "panel_fingerprint")
            }
        )
        self._save()
        return self.manifest
