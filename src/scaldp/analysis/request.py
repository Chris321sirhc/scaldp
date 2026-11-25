"""analysis-request/v1: the resolved request object and its validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import RequestError
from .registry import REGISTRY, get_spec
from .registry_results import RUN_TABLE_CAPABILITY
from . import REQUEST_SCHEMA

MILESTONE_POLICIES = (
    "recorded_step_at_or_after",  # default: first recorded step at or after the value
    "nearest_recorded_step",  # nearest recorded step (term-size readout parity)
)


@dataclass
class Options:
    fetch_wandb: bool = False
    source_preference: dict[str, str] = field(default_factory=dict)
    dry_run: bool = False
    milestone_policy: str = "recorded_step_at_or_after"
    cache_dir: Path | None = None  # W&B frozen-cache root; default set by the runner


@dataclass(frozen=True)
class RunTableInput:
    """A run-table request's evidence (H-R2): a trusted local run-table/v2
    pickle, checked against `sha256` before unpickling, and a scope YAML."""

    path: Path
    sha256: str
    scope: Path


@dataclass
class AnalysisRequest:
    analyses: list[str]
    selector: Any  # selector.Selection; typed loosely to avoid a cycle
    output_dir: Path
    options: Options = field(default_factory=Options)
    parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    schema_version: str = REQUEST_SCHEMA
    run_table: RunTableInput | None = None

    def validate(self) -> None:
        """Reject unknown analysis names, unknown parameters, an empty
        analysis list, a missing or doubled evidence source, analyses that
        do not fit the request mode, and bad milestone policies."""
        if not isinstance(self.analyses, list) or not self.analyses:
            raise RequestError(
                "analyses must be a non-empty list of registered analysis names"
            )
        if not all(isinstance(name, str) and name for name in self.analyses):
            raise RequestError("analysis names must be non-empty strings")
        for name in self.analyses:
            get_spec(name)
        for name in self.parameters:
            if name not in REGISTRY:
                raise RequestError(
                    f"parameters name unknown analysis {name!r}; known: {', '.join(sorted(REGISTRY))}"
                )
        if not isinstance(self.output_dir, Path) or str(self.output_dir) == "":
            raise RequestError("output_dir is required")
        if self.run_table is not None:
            if self.selector is not None:
                raise RequestError(
                    "a request names either a selector or a run table, not both"
                )
            if not isinstance(self.run_table, RunTableInput):
                raise RequestError("run_table must be a RunTableInput")
        elif self.selector is None:
            raise RequestError(
                "a selector is required (explicit run dirs or a runs manifest)"
            )
        # Run-table analyses read the scoped table; selection analyses read
        # sources. One request never mixes the two.
        needs_table = sorted(
            name
            for name in self.analyses
            if RUN_TABLE_CAPABILITY in get_spec(name).required_capabilities
        )
        if self.run_table is not None and len(needs_table) != len(self.analyses):
            other = sorted(set(self.analyses) - set(needs_table))
            raise RequestError(
                f"a run-table request may name only run-table analyses; got {', '.join(other)}"
            )
        if self.run_table is None and needs_table:
            raise RequestError(
                f"{', '.join(needs_table)} need a run-table request (--run-table and --scope)"
            )
        if self.options.milestone_policy not in MILESTONE_POLICIES:
            raise RequestError(
                f"unknown milestone_policy {self.options.milestone_policy!r}; "
                f"known: {', '.join(MILESTONE_POLICIES)}"
            )


def load_options_json(path: Path) -> dict[str, dict[str, Any]]:
    """Read --analysis-options-json: one JSON object keyed by analysis name."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RequestError(f"cannot read analysis options {path}: {error}") from error
    if not isinstance(payload, dict) or not all(
        isinstance(v, dict) for v in payload.values()
    ):
        raise RequestError(
            "--analysis-options-json must be a JSON object keyed by analysis name"
        )
    return payload
