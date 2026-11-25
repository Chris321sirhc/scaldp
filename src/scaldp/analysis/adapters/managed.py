"""Verified managed-attempt reader backed by the P1 saved-results contract."""

from __future__ import annotations

from dataclasses import asdict

from ..metrics import AdapterResult
from ..selector import RunRecord, SourceRef


def read_managed_attempt_source(source: SourceRef, run: RunRecord) -> AdapterResult:
    """Attach P1's verified attempt facts as a typed asset.

    P1 owns all admission and verification. This adapter does not derive
    analysis metrics from managed evaluation records.
    """
    if source.resolved_path is None:
        from ..errors import AnalysisError

        raise AnalysisError(f"source {source.source_id!r}: path was not resolved")

    # R9 retained: scaldp.eval.saved_results.read_verified_attempt only. This stdlib saved-result
    # reader verifies saved bytes only. Never import eval.runner, tensor/actor loading or a live
    # collector into offline analysis.
    from scaldp.eval.saved_results import read_verified_attempt

    verified = read_verified_attempt(source.resolved_path, source.artifact_map or None)
    result = AdapterResult(source_id=source.source_id)
    result.producer = {"name": "scaldp.eval.saved_results.read_verified_attempt"}
    result.typed_assets["verified_attempt"] = asdict(verified)
    return result
