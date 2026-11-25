"""Read only available, declared artifacts from F0's analysis-bundle/v1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ...analysis.hashing import sha256_file
from ...analysis.results.schema import Scope


class BundleError(ValueError):
    """A bundle is malformed or a section asked for an undeclared artifact."""


@dataclass(frozen=True)
class Bundle:
    root: Path
    record: dict
    scope: Scope

    @classmethod
    def load(cls, root: Path, scope: Scope) -> "Bundle":
        """The publisher supplies its Scope; F0 does not serialize it in the bundle."""
        root = Path(root)
        record_path = root / "analyses.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("schema_version") != "analysis-bundle/v1":
            raise BundleError(f"{record_path}: expected schema_version 'analysis-bundle/v1'")
        return cls(root, record, scope)

    def table(self, analysis: str, artifact: str):
        """Read a listed CSV with round-trip floats, checking its recorded hash."""
        path = self._artifact_path(analysis, artifact, "csv")
        import pandas as pd

        frame = pd.read_csv(path, float_precision="round_trip")
        if "scope_id" in frame and not frame["scope_id"].eq(self.scope.scope_id).all():
            raise BundleError(f"{analysis}/{artifact}: scope_id disagrees with supplied scope")
        return frame

    def figure(self, analysis: str, artifact: str, ext: str) -> Path:
        extension = ext.lower().lstrip(".")
        if extension not in {"svg", "png"}:
            raise BundleError(f"unsupported figure extension {ext!r}")
        return self._artifact_path(analysis, artifact, extension)

    def _artifact_path(self, analysis: str, artifact: str, media: str) -> Path:
        entries = [entry for entry in self.record.get("analyses", []) if entry.get("name") == analysis]
        if len(entries) != 1 or entries[0].get("status") != "available":
            raise BundleError(f"bundle does not list one available analysis {analysis!r}")
        declared = [entry for entry in entries[0].get("artifacts", [])
                    if (entry.get("artifact_id"), entry.get("media")) == (artifact, media)]
        if len(declared) != 1 or declared[0].get("status") != "available":
            raise BundleError(f"bundle does not list one available artifact {analysis}/{artifact}.{media}")
        records = [entry for entry in self.record.get("artifacts", [])
                   if (entry.get("analysis"), entry.get("artifact_id"), entry.get("media"))
                   == (analysis, artifact, media)]
        if len(records) != 1 or records[0].get("status") != "available":
            raise BundleError(f"bundle does not list one available file for {analysis}/{artifact}.{media}")
        record = records[0]
        raw = record.get("relative_path")
        if not isinstance(raw, str) or not raw:
            raise BundleError("artifact record has no relative_path")
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise BundleError(f"artifact path must stay inside the bundle: {raw!r}")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise BundleError(f"artifact path escapes the bundle: {raw!r}")
        valid_extension = (
            path.name.lower().endswith((".csv", ".csv.gz"))
            if media == "csv"
            else path.suffix.lower() == f".{media}"
        )
        if not valid_extension or not path.is_file():
            raise BundleError(f"artifact file missing or wrong media: {raw!r}")
        if sha256_file(path)[0] != record.get("sha256"):
            raise BundleError(f"artifact sha256 mismatch: {raw!r}")
        return path
