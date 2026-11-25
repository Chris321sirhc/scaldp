"""Saved action diagnostic records: precomputed action JSON from
action_distribution_probe.py, read as whole-cell typed assets.
"""

from __future__ import annotations

from ..errors import AnalysisError
from ..hashing import file_identity
from ..metrics import AdapterResult
from ..selector import RunRecord, SourceRef
from .common import _read_json


def read_action_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    """Precomputed action JSON from action_distribution_probe.py.

    Preserves pre-clip, post-clip, raw, tanh, and physical stages as typed
    assets (never scalar averages). PPO binding and tanh saturation stay
    distinct. G1 assets are never relabeled as Ant: the observed
    action_dim/joint_order must agree with the run's profile metadata.
    """
    path = source.resolved_path
    if path is None:
        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")
    payload = _read_json(path, what="action probe cell")
    if not isinstance(payload, dict) or not (
        "action_statistics" in payload or "rows" in payload
    ):
        raise AnalysisError(
            f"source {source.source_id!r}: action probe JSON must be an object with "
            "'action_statistics' or 'rows'"
        )
    result = AdapterResult(source_id=source.source_id)
    result.inputs = [file_identity(path, declared_path=source.declared_path)]
    result.producer = {"name": "action_distribution_probe", "parser": "cell_v1"}
    result.raw_row_refs = [{"path": source.declared_path, "line": None}]
    result.typed_assets["cell"] = payload
    return result
