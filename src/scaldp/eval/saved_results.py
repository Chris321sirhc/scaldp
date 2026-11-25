"""Offline verified saved-attempt reader (H-E89 P1).

`digest`, `saved_trial` and `saved` are extracted verbatim from `eval.cli` so
analysis consumers (P2 managed adapter) reuse the exact existing verifier
instead of a parallel one. `read_verified_attempt` adds complete-status,
metric-count, runtime-receipt binding and declared producer/checkpoint
admission on top of `saved`, with explicit relocation maps for copied attempt
trees. Reading performs no writes, loads no actor, unpickles no checkpoint,
constructs no environment and opens no W&B client or network connection.
Heavy imports stay inside function bodies, exactly as in `eval.cli`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import posixpath
import re
from pathlib import Path
from typing import Any, Mapping, NoReturn, cast

# Reserved artifact_map key: local path of the runtime evidence receipt that
# the recorded `runtime-verification.json` binds to via `evidence_sha256`.
# Saved attempts record the receipt hash, never its location, so the caller
# supplies the location and the hash supplies the binding.
EVIDENCE_MAP_KEY = "runtime-evidence"


@dataclasses.dataclass(frozen=True)
class VerifiedAttempt:
    """Verified facts of one managed attempt directory plus relocated local paths.

    All fields are JSON-able plain facts; `records` holds EF1 `EpisodeRecord`
    instances parsed by the unchanged `saved` reduction. `checkpoint.local_path`
    and `producer.local_path` are the admitted local files; nothing else in the
    return depends on where bytes actually live.
    """

    directory: str
    status: dict
    summary: dict
    identity: dict
    resolved: dict
    policy: dict
    records: tuple
    runtime_receipt: dict
    checkpoint: dict
    producer: dict
    bindings: dict


class VerifiedAttemptRefused(ValueError):
    """Structured refusal. Missing evidence refuses; it is never proxied."""

    def __init__(self, reason: str, detail: Mapping[str, Any] | None = None):
        text = (
            reason
            if not detail
            else f"{reason}: {json.dumps(detail, sort_keys=True, default=str)}"
        )
        super().__init__(text)
        self.reason = reason
        self.detail = dict(detail or {})


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def saved_trial(resolved):
    """Rehydrate only serializable facts for EF3 identity and publication assembly."""
    from types import SimpleNamespace as NS

    cell = dict(resolved["cell"])
    cell["policy"] = NS(
        **{**cell["policy"], "checkpoint": NS(**cell["policy"]["checkpoint"])}
    )
    cell["condition"] = NS(**cell["condition"])
    return NS(
        **{
            **resolved,
            "cell": NS(**cell),
            "policy": NS(**resolved["policy"]),
            "pins": NS(**resolved["pins"]),
            "runtime_options": NS(**resolved["runtime_options"]),
            "batches": tuple(NS(**b) for b in resolved["batches"]),
        }
    )


def saved(directory):
    """Verify saved input/summary hashes before summary, comparison or publication."""
    path = Path(directory)
    status = json.loads((path / "status.json").read_text())
    if status.get("schema") != "eval-status/v1":
        raise ValueError("saved status schema mismatch")
    for key, name in (
        ("requested_spec_sha256", "requested-spec.yaml"),
        ("resolved_sha256", "resolved.json"),
        ("policy_sha256", "policy.json"),
    ):
        if digest(path / name) != status.get("input_hashes", {}).get(key):
            raise ValueError("saved input hash mismatch")
    summary = json.loads((path / "summary.json").read_text())
    if digest(path / "summary.json") != status.get("summary_sha256"):
        raise ValueError("saved summary hash mismatch")
    resolved = json.loads((path / "resolved.json").read_text())
    identity = json.loads((path / "identity.json").read_text())
    # Bind ALL identity facts to the hash-checked resolved record. A self-hash
    # alone would let edited runtime/protocol/policy facts authorize comparison.
    from .identity import build_trial_identity

    trial = saved_trial(resolved)
    if identity != build_trial_identity(cast(Any, trial)):
        raise ValueError("saved identity/resolved mismatch")
    if any(
        status.get(key) != summary.get(key)
        for key in (
            "state",
            "requested_count",
            "actual_count",
            "failure_reason",
            "input_hashes",
        )
    ):
        raise ValueError("saved status/summary mismatch")
    from .interfaces import EpisodeRecord
    from .metrics import summarize_records

    records = (
        [
            EpisodeRecord(**json.loads(line))
            for line in (path / "episodes.jsonl").read_text().splitlines()
        ]
        if (path / "episodes.jsonl").exists()
        else []
    )
    if (
        len(records) != status["actual_count"]
        or len({r.trial_id for r in records}) != len(records)
        or any(r.cell_id != resolved["cell"]["id"] for r in records)
    ):
        raise ValueError("saved episode population mismatch")
    analysis = summary["analysis"]
    reduction = summarize_records(
        records,
        resolved["cell"]["condition"]["metrics"],
        requested_count=status["requested_count"],
        failure_reason=status["failure_reason"],
        analysis_seed=analysis["analysis_seed"],
        bootstrap_replicates=analysis["replicates"],
    )
    if reduction["metrics"] != summary["metrics"]:
        raise ValueError("saved episode/summary metrics mismatch")
    return status, summary, identity


def _refuse(reason: str, detail: Mapping[str, Any]) -> NoReturn:
    raise VerifiedAttemptRefused(reason, detail)


def _refuse_spawn_faults(resolved, records):
    """A cell scored under the evaluator spawn rule must have no step-1 terminations.

    Before the rule (H-E157), waves rows 6/9 spawned the Go2 inside the wave
    crest and `illegal_contact` ended 69-112 of 200 episodes at step 1. Records
    without a `spawn_rule` predate the fix and keep their old reading.
    """
    exposure = (resolved.get("provenance") or {}).get("terrain_exposure") or {}
    rule = exposure.get("spawn_rule")
    if rule is None:
        return
    faults = [r.trial_id for r in records if r.terminated and r.steps == 1]
    if faults:
        _refuse(
            "spawn_fault_step1",
            {
                "spawn_rule": rule.get("id"),
                "step1_terminations": len(faults),
                "trial_ids": faults[:20],
            },
        )


def _validate_map(artifact_map):
    if artifact_map is None:
        return {}, None
    if not isinstance(artifact_map, Mapping):
        _refuse("artifact_map_invalid", {"artifact_map": str(artifact_map)})
    validated, evidence_reference = {}, None
    for key, value in artifact_map.items():
        if key == EVIDENCE_MAP_KEY:
            path = Path(str(value))
            if not path.is_absolute():
                _refuse(
                    "artifact_map_invalid",
                    {
                        EVIDENCE_MAP_KEY: str(value),
                        "required": "absolute path to the evidence file",
                    },
                )
            evidence_reference = path
            continue
        prefix = posixpath.normpath(str(key))
        root = Path(value)
        if not posixpath.isabs(prefix) or not root.is_absolute() or not root.is_dir():
            _refuse("artifact_map_invalid", {"prefix": str(key), "root": str(value)})
        validated["" if prefix == "/" else prefix] = root
    return validated, evidence_reference


def _match_prefixes(prefix, declared):
    return declared == prefix or declared.startswith(prefix + "/")


def _raw_path_escape(declared):
    # Reject traversal on the raw recorded string, before any normalization
    # could silently collapse it away.
    return ".." in declared.split("/") or "\x00" in declared


def _resolve_declared(declared, expected, artifact_map, what):
    """Resolve one declared `{path, sha256}` reference against the relocation map.

    Exactly one matching prefix relocates; overlapping prefixes refuse. A path
    no prefix covers is admitted verbatim only when it exists locally and
    hashes to its declared value. Resolution stays in memory; saved bytes are
    never rewritten.
    """
    if (
        not isinstance(declared, str)
        or not declared
        or not isinstance(expected, str)
        or not re.fullmatch("[a-f0-9]{64}", expected)
    ):
        _refuse(
            "artifact_reference_malformed",
            {"what": what, "declared": declared, "sha256": expected},
        )
    if _raw_path_escape(declared):
        _refuse("artifact_path_escape", {"what": what, "declared_path": declared})
    normalized = posixpath.normpath(declared)
    if not posixpath.isabs(normalized) or ".." in normalized.split("/"):
        _refuse("artifact_path_escape", {"what": what, "declared_path": declared})
    matches = [
        (prefix, root)
        for prefix, root in artifact_map.items()
        if _match_prefixes(prefix, normalized)
    ]
    if len(matches) > 1:
        _refuse(
            "artifact_map_ambiguous",
            {
                "what": what,
                "declared_path": declared,
                "prefixes": sorted(prefix for prefix, _ in matches),
            },
        )
    if matches:
        prefix, root = matches[0]
        relative = "" if normalized == prefix else normalized[len(prefix) + 1 :]
        local = root / relative
        admitted_root = root.resolve()
        resolved_local = local.resolve()
        if resolved_local != admitted_root and not resolved_local.is_relative_to(
            admitted_root
        ):
            _refuse(
                "artifact_path_escape",
                {
                    "what": what,
                    "declared_path": declared,
                    "local_path": str(local),
                    "admitted_root": str(admitted_root),
                },
            )
    else:
        local = Path(normalized)
    if not local.is_file():
        _refuse(
            "artifact_unavailable",
            {"what": what, "declared_path": declared, "local_path": str(local)},
        )
    if digest(local) != expected:
        _refuse(
            "artifact_hash_mismatch",
            {
                "what": what,
                "declared_path": declared,
                "local_path": str(local),
                "declared_sha256": expected,
                "actual_sha256": digest(local),
            },
        )
    return {"declared_path": declared, "local_path": str(local), "sha256": expected}


def _metric_means_complete(summary):
    """Metric counts must be exact over the complete population.

    Shapes follow `eval.metrics.summarize_records`: scalar metrics carry
    `mean`; `survival_v1` carries two named means; `travel_v1` nests per-field
    aggregates under `fields`. A null mean refuses unless the accepted data
    contract reason carries it (`invalid_reasons` non-empty); exact
    `valid_count == actual_count` is mandatory either way.
    """
    actual = summary.get("actual_count")

    def _has_null_mean(item):
        return item.get("mean") is None and not item.get("invalid_reasons")

    incomplete = []
    for metric_id, item in summary.get("metrics", {}).items():
        if not isinstance(item, Mapping) or item.get("valid_count") != actual:
            incomplete.append(metric_id)
            continue
        if metric_id == "survival_v1":
            if (
                item.get("survived_to_horizon_fraction") is None
                or item.get("survival_seconds_mean") is None
            ) and not item.get("invalid_reasons"):
                incomplete.append(metric_id)
        elif metric_id == "travel_v1":
            fields = item.get("fields")
            if not isinstance(fields, Mapping) or any(
                _has_null_mean(field)
                for field in fields.values()
                if isinstance(field, Mapping)
            ):
                incomplete.append(metric_id)
        elif _has_null_mean(item):
            incomplete.append(metric_id)
    return incomplete


def _cross_check(checks, name, evidence_value, recorded_value):
    """Compare one fact both sides may carry; contradiction refuses, absence records."""
    if evidence_value is None or recorded_value is None:
        checks[name] = "not_recorded_on_both_sides"
    elif evidence_value != recorded_value:
        _refuse(
            "receipt_evidence_mismatch",
            {"fact": name, "evidence": evidence_value, "recorded": recorded_value},
        )
    else:
        checks[name] = "match"


def _read_nested_ref(ref, base, artifact_map):
    """Read a hash-pinned `{path, sha256}` reference inside an evidence receipt.

    Relative paths resolve against the receipt's own directory, absolute paths
    through the relocation map. Mapped and receipt-relative references are
    containment-checked after resolution before any read/hash/parse; a symlink
    escaping the admitted root refuses with `artifact_path_escape`. Returns
    the parsed document, or None when the bytes are unavailable offline; an
    available-but-mismatched file is treated as tampering and refuses.
    """
    if (
        not isinstance(ref, Mapping)
        or not isinstance(ref.get("path"), str)
        or not isinstance(ref.get("sha256"), str)
    ):
        return None
    declared = ref["path"]
    if _raw_path_escape(declared):
        _refuse(
            "artifact_path_escape",
            {"what": "runtime_evidence_nested_ref", "declared_path": declared},
        )
    normalized = posixpath.normpath(declared)
    local = None
    admitted_root = None
    if posixpath.isabs(normalized):
        if ".." in normalized.split("/"):
            _refuse(
                "artifact_path_escape",
                {"what": "runtime_evidence_nested_ref", "declared_path": declared},
            )
        matches = [
            (prefix, root)
            for prefix, root in artifact_map.items()
            if _match_prefixes(prefix, normalized)
        ]
        if len(matches) == 1:
            prefix, root = matches[0]
            local = root / (
                "" if normalized == prefix else normalized[len(prefix) + 1 :]
            )
            admitted_root = root.resolve()
        elif len(matches) > 1:
            _refuse(
                "artifact_map_ambiguous",
                {"what": "runtime_evidence_nested_ref", "declared_path": declared},
            )
        else:
            local = Path(normalized)
    else:
        local = base / declared
        admitted_root = base.resolve()
    # Resolved containment before any read/hash/parse: a symlink inside the
    # admitted root must not escape it, exactly as for declared artifact refs.
    if admitted_root is not None:
        resolved_local = local.resolve()
        if resolved_local != admitted_root and not resolved_local.is_relative_to(
            admitted_root
        ):
            _refuse(
                "artifact_path_escape",
                {
                    "what": "runtime_evidence_nested_ref",
                    "declared_path": declared,
                    "local_path": str(local),
                    "admitted_root": str(admitted_root),
                },
            )
    if not local.is_file() or digest(local) != ref["sha256"]:
        if local.is_file():
            _refuse(
                "receipt_evidence_mismatch",
                {
                    "fact": f"nested_ref:{declared}",
                    "evidence": digest(local),
                    "recorded": ref["sha256"],
                },
            )
        return None
    try:
        return json.loads(local.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _bind_runtime_evidence(receipt, resolved, artifact_map, evidence_reference):
    """Bind the recorded receipt result to the actual evidence bytes.

    The caller supplies the receipt location; the recorded `evidence_sha256`
    supplies the binding — no self-declared hash is trusted without the bytes.
    Only cheap available-fact cross-checks run; `verify_runtime` is never
    re-executed and no deployment/source/environment check is repeated.
    """
    if evidence_reference is None:
        _refuse(
            "runtime_evidence_unbound",
            {
                "hint": f"pass '{EVIDENCE_MAP_KEY}': <local receipt path> in artifact_map",
                "recorded_evidence_sha256": receipt.get("evidence_sha256"),
            },
        )
    if not evidence_reference.is_file():
        _refuse(
            "runtime_evidence_missing", {"runtime-evidence": str(evidence_reference)}
        )
    if digest(evidence_reference) != receipt.get("evidence_sha256"):
        _refuse(
            "runtime_evidence_hash_mismatch",
            {
                "local_path": str(evidence_reference),
                "recorded_evidence_sha256": receipt.get("evidence_sha256"),
                "actual_sha256": digest(evidence_reference),
            },
        )
    try:
        evidence = json.loads(evidence_reference.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        _refuse(
            "runtime_evidence_malformed",
            {"local_path": str(evidence_reference), "error": str(exc)},
        )
    if (
        not isinstance(evidence, Mapping)
        or evidence.get("schema") != "eval-runtime-evidence/v1"
    ):
        _refuse(
            "runtime_evidence_malformed",
            {
                "local_path": str(evidence_reference),
                "schema": evidence.get("schema")
                if isinstance(evidence, Mapping)
                else None,
            },
        )
    checks = {"evidence_sha256": "match"}
    kind = evidence.get("kind")
    if kind == "apptainer":
        image = evidence.get("image", {})
        _cross_check(
            checks, "sif_sha256", image.get("sif_sha256"), receipt.get("sif_sha256")
        )
        _cross_check(
            checks,
            "tree_sha256",
            (evidence.get("tree") or {}).get("sha256"),
            receipt.get("tree_sha256"),
        )
        inspection = _read_nested_ref(
            image.get("oci_inspection"), evidence_reference.parent, artifact_map
        )
        if inspection is None:
            checks["image_digest_vs_oci_inspection"] = "unavailable"
        else:
            _cross_check(
                checks,
                "image_digest_vs_oci_inspection",
                inspection.get("Digest"),
                receipt.get("image_digest"),
            )
        conversion = _read_nested_ref(
            image.get("conversion"), evidence_reference.parent, artifact_map
        )
        if conversion is None:
            checks["oci_digest_vs_conversion"] = "unavailable"
        else:
            _cross_check(
                checks,
                "oci_digest_vs_conversion",
                conversion.get("oci_digest"),
                receipt.get("image_digest"),
            )
    elif kind == "oci":
        _cross_check(
            checks,
            "container_id",
            (evidence.get("container") or {}).get("Id"),
            receipt.get("container_id"),
        )
    else:
        # Unknown or absent kinds cannot be bound to a VerifiedAttempt; the
        # existing runtime verifier admits only oci and apptainer.
        _refuse(
            "runtime_evidence_malformed",
            {
                "local_path": str(evidence_reference),
                "kind": kind,
                "supported": ["apptainer", "oci"],
            },
        )
    return checks, str(evidence_reference)


def read_verified_attempt(directory, artifact_map=None):
    """Offline verified managed attempt for analysis consumers.

    Runs the unchanged `saved` verifier first, then enforces complete status,
    exact metric counts, runtime receipt binding (recorded receipt result
    hashed against the caller-located evidence file, with available-fact
    cross-checks) and declared producer/checkpoint references through
    `artifact_map`. Refusals raise `VerifiedAttemptRefused`; missing evidence
    never downgrades. No actor load, checkpoint unpickling, environment
    construction, W&B client or network access; no writes.
    """
    path = Path(directory)
    status, summary, identity = saved(path)
    if status.get("state") != "complete":
        _refuse(
            "attempt_not_complete",
            {"directory": str(path), "state": status.get("state")},
        )
    incomplete = _metric_means_complete(summary)
    if incomplete:
        _refuse(
            "metric_population_incomplete",
            {
                "directory": str(path),
                "metrics": sorted(incomplete),
                "actual_count": summary.get("actual_count"),
            },
        )
    resolved = json.loads((path / "resolved.json").read_text())
    policy = json.loads((path / "policy.json").read_text())
    receipt_path = path / "runtime-verification.json"
    if not receipt_path.is_file():
        _refuse("runtime_receipt_missing", {"path": str(receipt_path)})
    try:
        receipt = json.loads(receipt_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        _refuse(
            "runtime_receipt_missing", {"path": str(receipt_path), "error": str(exc)}
        )
    if not isinstance(receipt, Mapping) or receipt.get("verified") is not True:
        _refuse(
            "runtime_receipt_unverified",
            {
                "path": str(receipt_path),
                "verified": receipt.get("verified")
                if isinstance(receipt, Mapping)
                else None,
            },
        )
    kind, evidence_sha256 = receipt.get("kind"), receipt.get("evidence_sha256")
    if (
        not isinstance(kind, str)
        or not kind
        or not isinstance(evidence_sha256, str)
        or not re.fullmatch("[a-f0-9]{64}", evidence_sha256)
    ):
        _refuse(
            "runtime_receipt_malformed",
            {"kind": kind, "evidence_sha256": evidence_sha256},
        )
    artifact_map, evidence_reference = _validate_map(artifact_map)
    evidence_checks, evidence_local_path = _bind_runtime_evidence(
        receipt, resolved, artifact_map, evidence_reference
    )
    image_digest_bound = None
    if "image_digest" in receipt:
        pins_digest = resolved.get("pins", {}).get("image_digest")
        if receipt["image_digest"] != pins_digest:
            _refuse(
                "receipt_image_digest_mismatch",
                {
                    "receipt_image_digest": receipt["image_digest"],
                    "resolved_pins_image_digest": pins_digest,
                },
            )
        image_digest_bound = True
    provenance = resolved.get("policy", {}).get("provenance", {})
    declared_checkpoint = resolved.get("cell", {}).get("policy", {}).get("checkpoint")
    declared_source = provenance.get("source")
    checkpoint = _resolve_declared(
        declared_checkpoint.get("path")
        if isinstance(declared_checkpoint, Mapping)
        else None,
        declared_checkpoint.get("sha256")
        if isinstance(declared_checkpoint, Mapping)
        else None,
        artifact_map,
        "checkpoint",
    )
    if provenance.get("checkpoint_sha256") != checkpoint["sha256"]:
        _refuse(
            "checkpoint_reference_inconsistent",
            {
                "provenance_checkpoint_sha256": provenance.get("checkpoint_sha256"),
                "declared_checkpoint_sha256": checkpoint["sha256"],
            },
        )
    producer = _resolve_declared(
        declared_source.get("path") if isinstance(declared_source, Mapping) else None,
        declared_source.get("sha256") if isinstance(declared_source, Mapping) else None,
        artifact_map,
        "producer",
    )
    producer_document = json.loads(Path(producer["local_path"]).read_text())
    if isinstance(producer_document, Mapping) and producer_document.get(
        "checkpoint_sha256"
    ) not in (None, checkpoint["sha256"]):
        _refuse(
            "producer_checkpoint_mismatch",
            {
                "producer_checkpoint_sha256": producer_document.get(
                    "checkpoint_sha256"
                ),
                "declared_checkpoint_sha256": checkpoint["sha256"],
                "producer_path": producer["local_path"],
            },
        )
    from .interfaces import EpisodeRecord

    records = (
        tuple(
            EpisodeRecord(**json.loads(line))
            for line in (path / "episodes.jsonl").read_text().splitlines()
        )
        if (path / "episodes.jsonl").exists()
        else ()
    )
    _refuse_spawn_faults(resolved, records)
    bindings = {
        "receipt_verified": True,
        "receipt_kind": kind,
        "receipt_evidence_sha256": evidence_sha256,
        "image_digest_bound": image_digest_bound,
        "evidence_path": evidence_local_path,
        "evidence_checks": evidence_checks,
        "producer_declares_checkpoint_sha256": producer_document.get(
            "checkpoint_sha256"
        )
        if isinstance(producer_document, Mapping)
        else None,
    }
    return VerifiedAttempt(
        directory=str(path),
        status=status,
        summary=summary,
        identity=identity,
        resolved=resolved,
        policy=policy,
        records=records,
        runtime_receipt=dict(receipt),
        checkpoint=checkpoint,
        producer=producer,
        bindings=bindings,
    )
