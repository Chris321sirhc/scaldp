"""Select representative final runs for the registered variant clips."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..hashing import sha256_file
from ..registry_results import CPE, NATIVE_RETURN
from ..results.seed_values import final_seed_values
from ..results.table import scoped, table_inputs
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload

_COLUMNS = (
    "scope_id",
    "student",
    "arm",
    "run_id",
    "lambda",
    "seed",
    "transitions",
    NATIVE_RETURN,
    "cpe",
    f"{NATIVE_RETURN}_rank",
    "cpe_rank",
    "rank_sum",
    "clip_path",
    "clip_sha256",
)


def _rank(group: pd.DataFrame) -> pd.DataFrame:
    """Competition ranks, with native return as the declared tie-breaker."""
    ranked = group.copy()
    ranked[f"{NATIVE_RETURN}_rank"] = [
        1 + sum(other > value for other in ranked[NATIVE_RETURN])
        for value in ranked[NATIVE_RETURN]
    ]
    ranked["cpe_rank"] = [
        1 + sum(other > value for other in ranked[CPE]) for value in ranked[CPE]
    ]
    ranked["rank_sum"] = ranked[f"{NATIVE_RETURN}_rank"] + ranked["cpe_rank"]
    return ranked


def _clip_index(clips_dir: Path) -> tuple[dict[str, dict], list[dict]]:
    selection_path = clips_dir / "selection.json"
    manifest_path = clips_dir / "manifest.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "variant-clips/v1":
        raise ValueError(f"unsupported clip manifest schema in {manifest_path}")

    variants = {}
    for variant in manifest.get("variants", []):
        run_id = variant.get("run_id")
        output = variant.get("output")
        if not run_id or not isinstance(output, dict):
            raise ValueError(f"invalid clip manifest entry in {manifest_path}")
        relative = Path(output.get("path", ""))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe clip path {relative!s} in {manifest_path}")
        video = (clips_dir / relative).resolve()
        if not video.is_file():
            raise ValueError(f"clip file is missing: {video}")
        digest, _ = sha256_file(video)
        if digest != output.get("sha256"):
            raise ValueError(f"clip sha256 mismatch: {video}")
        if run_id in variants:
            raise ValueError(f"duplicate clip manifest run_id {run_id!r}")
        variants[run_id] = {"path": str(video), "sha256": digest}

    selected_ids = {row["run_id"] for row in selection.get("selected", [])}
    if selected_ids != set(variants):
        raise ValueError("clip manifest run_ids differ from selection.json")
    inputs = []
    for path in (selection_path, manifest_path):
        digest, _ = sha256_file(path)
        inputs.append({"role": "clip-selection-source", "path": str(path), "sha256": digest})
    return variants, inputs


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    values = final_seed_values(st, (NATIVE_RETURN, CPE))
    values = values.loc[
        (values["condition"] == st.scope.headline_condition)
        & (values["metric"].isin((NATIVE_RETURN, CPE)))
    ]
    wide = values.pivot(
        index=["student", "arm", "run_id", "lambda", "seed", "transitions"],
        columns="metric",
        values="value",
    ).reset_index()
    status = values.pivot(
        index=["student", "arm", "run_id", "lambda", "seed", "transitions"],
        columns="metric",
        values="status",
    ).reset_index()
    key_columns = ["student", "arm", "run_id", "lambda", "seed", "transitions"]
    status_by_run = status.set_index(key_columns)
    statuses = [status_by_run.loc[tuple(row[k] for k in key_columns)] for row in wide.to_dict("records")]
    if any(any(value != "available" for value in row.loc[[NATIVE_RETURN, CPE]]) for row in statuses):
        raise ValueError("clip selection requires available final native-return and CPE values")

    clips_dir = Path(ctx.parameters["clips_dir"])
    clips, clip_inputs = _clip_index(clips_dir)
    rows = []
    for (student, arm), candidates in wide.groupby(["student", "arm"], sort=True):
        ranked = _rank(candidates)
        if ranked.empty:
            raise ValueError(f"no final values for clip selection group {(student, arm)}")
        # The final run_id key makes exact two-metric ties deterministic.
        winner = ranked.sort_values(
            ["rank_sum", NATIVE_RETURN, "run_id"],
            ascending=[True, False, True],
            kind="stable",
        ).iloc[0]
        clip = clips.get(winner["run_id"])
        rows.append(
            {
                "scope_id": st.scope.scope_id,
                "student": winner["student"],
                "arm": winner["arm"],
                "run_id": winner["run_id"],
                "lambda": winner["lambda"],
                "seed": winner["seed"],
                "transitions": winner["transitions"],
                NATIVE_RETURN: winner[NATIVE_RETURN],
                "cpe": winner[CPE],
                f"{NATIVE_RETURN}_rank": winner[f"{NATIVE_RETURN}_rank"],
                "cpe_rank": winner["cpe_rank"],
                "rank_sum": winner["rank_sum"],
                "clip_path": clip["path"] if clip else None,
                "clip_sha256": clip["sha256"] if clip else None,
            }
        )

    frame = pd.DataFrame(rows, columns=_COLUMNS)
    output = AnalysisOutput(analysis="results_clip_selection")
    payload = table_payload(
        ctx=ctx,
        analysis=output.analysis,
        run_id=None,
        frames=[],
        run_ids=frame["run_id"].tolist(),
        inputs=table_inputs(st) + clip_inputs,
        metadata={"scope_id": st.scope.scope_id, "headline_condition": st.scope.headline_condition},
    )
    output.tables.append(
        TableArtifact("clip-selection", payload, frame.astype(object).where(frame.notna(), None).to_dict("records"))
    )
    return output
