"""EF4 native CLI and offline artifact preparation. Heavy imports are run-only."""

from __future__ import annotations
import argparse
import base64
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from .spec import load_spec, load_suite, expand_cells, _read, _keys, DeclarationError

# H-E89 P1: saved-verifier bodies live in eval.saved_results; these re-exports
# keep every existing `eval.cli` consumer source-compatible.
from .saved_results import digest, saved, saved_trial

ROOT = Path(__file__).resolve().parents[3]


def file_ref(ref, base):
    _keys(ref, {"path", "sha256"})
    if not isinstance(ref["sha256"], str) or not re.fullmatch(
        "[a-f0-9]{64}", ref["sha256"]
    ):
        raise ValueError("missing/malformed artifact hash")
    path = (Path(base) / ref["path"]).resolve()
    if digest(path) != ref["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def selection(path, ids=(), indices=(), all_cells=False):
    spec = load_spec(path)
    suite = load_suite(spec.suite.path)
    cells = expand_cells(spec, suite)
    if all_cells and (ids or indices):
        raise ValueError("--all conflicts with cell selection")
    if len(set(ids)) != len(ids) or len(set(indices)) != len(indices):
        raise ValueError("duplicate cell selection")
    if set(ids) - {c.id for c in cells} or any(
        i < 0 or i >= len(cells) for i in indices
    ):
        raise ValueError("unknown cell selection")
    chosen = (
        cells
        if all_cells
        else tuple(c for i, c in enumerate(cells) if c.id in ids or i in indices)
    )
    return spec, suite, chosen


def task_guard(cells, task):
    if task and any(
        task
        != c.condition.observation_profiles[c.policy.observation_profile]["task_id"]
        for c in cells
    ):
        raise ValueError("positional task contradicts selected evaluation cell")


def preview(spec, suite, cells):
    # Static reviewed capabilities; no checkpoint reads, config resolution or actors.
    from .metrics import REGISTRY
    from .publish import naming

    rows = []
    for c in cells:
        caps = {"task_reward", "end_flags"} | (
            {"twist", "fall", "travel"} if c.condition.robot == "go2" else set()
        )
        blocked = {
            m: {
                "reason": "metric_capability_unavailable",
                "missing": sorted(set(REGISTRY[m].capabilities) - caps),
            }
            for m in c.condition.metrics
            if set(REGISTRY[m].capabilities) - caps
        }
        rows.append(
            {
                "cell_id": c.id,
                "policy": c.policy.id,
                "condition": c.condition.id,
                "row": c.row,
                "episodes": c.episodes,
                "task_id": c.condition.observation_profiles[
                    c.policy.observation_profile
                ]["task_id"],
                "training_task_id": c.policy.provenance["training_task_id"],
                "loader": c.policy.loader,
                "checkpoint": {
                    "path": str(c.policy.checkpoint.path),
                    "sha256": c.policy.checkpoint.sha256,
                },
                "source": {
                    "path": str(c.policy.provenance["source"].path),
                    "sha256": c.policy.provenance["source"].sha256,
                },
                "provenance": {
                    "training_seed": c.policy.provenance["training_seed"],
                    "transitions": c.policy.provenance["transitions"],
                },
                "sampler": c.policy.sampling,
                "sensor_intervention": dict(
                    c.condition.observation_profiles[c.policy.observation_profile]
                ),
                "metrics_unavailable": blocked,
                "metric_capabilities": sorted(caps),
                "capability_status": "declared; runtime snapshots still require verification",
                "naming": naming(c),
            }
        )
    return {
        "schema": "eval-preview/v1",
        "spec_id": spec.id,
        "spec_sha256": spec.source.sha256,
        "suite_sha256": suite.source.sha256,
        "runtime": vars(spec.runtime),
        "cells": rows,
        "cell_count": len(cells),
        "episodes_requested": sum(c.episodes for c in cells),
        "publication": "disk_only; cross-fingerprint publication disabled",
    }


def encode_dispatch(value):
    return base64.urlsafe_b64encode(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).decode()


def decode_dispatch(token):
    if not re.fullmatch("[A-Za-z0-9_=-]+", token):
        raise ValueError("invalid dispatch encoding")
    value = json.loads(base64.b64decode(token, altchars=b"-_", validate=True))
    required = {"spec", "spec_sha256", "cell", "output", "device", "runtime_evidence"}
    _keys(value, required, {"accept_stripped"})
    if any(not isinstance(value[k], str) or not value[k] for k in required):
        raise ValueError("invalid dispatch fields")
    if type(value.get("accept_stripped", False)) is not bool:
        raise ValueError("dispatch accept_stripped must be a boolean")
    value.setdefault("accept_stripped", False)
    if not re.fullmatch("[a-f0-9]{64}", value["spec_sha256"]):
        raise ValueError("dispatch requires immutable spec hash")
    return value


def export_campaign(
    spec, cells, *, campaign, purpose, spec_path, output, device, runtime_evidence,
    accept_stripped=False,
):
    if type(accept_stripped) is not bool:
        raise ValueError("export accept_stripped must be a boolean")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}-[a-z0-9-]+", campaign or ""):
        raise ValueError("invalid campaign slug")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", purpose or ""):
        raise ValueError(
            "export requires an explicit purpose (RUN_PURPOSE or --purpose); "
            "refusing to default it"
        )
    if not cells:
        raise ValueError("export requires selected cells")
    lines = [
        "# Generated dry run. EF7 review and EF8 dispatch required before execution.",
        f"export CAMPAIGN={shlex.quote(campaign)}",
        f"export RUN_CAMPAIGN={shlex.quote(campaign)}",
        'export RUN_SITE="${RUN_SITE:-${SITE:-kit}}"',
        "export PARTITION=gpu_h100_short",
        "export TIME=00:30:00",
        f"export RUN_PURPOSE={shlex.quote(purpose)}",
        "export PROFILE=''",
        "export ENTRY_POINT=eval_policy.py",
        f"export ARRAY=0-{len(cells) - 1}",
    ]
    for i, c in enumerate(cells):
        task = c.condition.observation_profiles[c.policy.observation_profile]["task_id"]
        payload = {
            "spec": str(spec_path),
            "spec_sha256": spec.source.sha256,
            "cell": c.id,
            "output": str(output),
            "device": device,
            "runtime_evidence": str(runtime_evidence),
            "accept_stripped": accept_stripped,
        }
        # Only these two whitespace-free tokens reach the existing $ARGS split.
        args = "--dispatch " + encode_dispatch(payload)
        lines += [
            f"export CELL_{i}_TASK={shlex.quote(task)}",
            f"export CELL_{i}_ARGS={shlex.quote(args)}",
        ]
    return "\n".join(lines) + "\n"


def verify_deployed_source(root, pins, tree_ref, receipt_base):
    """Reuse deploy.md's gitless archive stamps and byte inventory."""
    root = Path(root).resolve()
    for name, expected in (
        (".scaldp-commit", pins.parent_commit),
        (".scaldp-mjlab-commit", pins.env_commit),
    ):
        if (root / name).read_text().strip() != expected:
            raise ValueError("deployment source stamp mismatch: " + name)
    inventory = file_ref(tree_ref, receipt_base)
    if inventory != root / ".scaldp-tree.sha256":
        raise ValueError("receipt must pin deployed .scaldp-tree.sha256")
    listed = set()
    for line in inventory.read_text().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
        if not match:
            raise ValueError("invalid deployed tree inventory")
        sha, name = match.groups()
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path in listed or path == inventory:
            raise ValueError("duplicate/escaping deployment inventory path")
        if digest(path) != sha:
            raise ValueError("deployment byte inventory mismatch: " + name)
        listed.add(path)
    required = {
        p.resolve()
        for directory in (
            "eval",
            "trudi",
            "src",
            "unitree_rl_mjlab",
            "scripts",
            "configs",
        )
        for p in (root / directory).rglob("*")
        if p.is_file() and not {"__pycache__", ".git"} & set(p.parts)
    }
    required |= {
        root / ".scaldp-commit",
        root / ".scaldp-mjlab-commit",
        root / "scripts/eval_policy.py",
        root / "eval/configs/native-facts-v1.json",
    }
    if not required <= listed:
        raise ValueError("deployment byte inventory incomplete")
    return digest(inventory)


def _verify_docker_archive(image, pins, base):
    """Method A: an OCI image converted to SIF through a docker archive."""
    _keys(image, {"oci_inspection", "conversion", "sif_path", "sif_sha256"})
    inspection = json.loads(file_ref(image["oci_inspection"], base).read_text())
    conversion = json.loads(file_ref(image["conversion"], base).read_text())
    if inspection.get("Digest") != pins.image_digest:
        raise ValueError("runtime OCI image origin mismatch")
    _keys(
        conversion,
        {"schema", "method", "oci_digest", "archive_sha256", "sif_sha256"},
    )
    if (
        conversion["schema"] != "eval-sif-conversion/v1"
        or conversion["method"] != "docker-archive"
    ):
        raise ValueError("SIF conversion provenance missing/unsupported")
    if (
        conversion["oci_digest"] != pins.image_digest
        or conversion["sif_sha256"] != image["sif_sha256"]
    ):
        raise ValueError("SIF conversion image origin mismatch")
    for key in ("archive_sha256", "sif_sha256"):
        if not isinstance(conversion[key], str) or not re.fullmatch(
            "[a-f0-9]{64}", conversion[key]
        ):
            raise ValueError("SIF conversion hash missing/malformed")
    return "stated docker-archive conversion provenance; reviewed receipt required"


def _verify_definition_build(image, pins, root, base):
    """A SIF built on site from the deployed containers/Apptainer.def.

    No OCI image exists, so the pinned image digest is the SIF's own sha256 and
    the build record binds it to the definition and lock files deployed beside
    the source. The record is the builder's statement, as Method A's is.
    """
    _keys(image, {"build", "sif_path", "sif_sha256"})
    build = json.loads(file_ref(image["build"], base).read_text())
    _keys(
        build,
        {"schema", "method", "definition", "inputs", "bootstrap", "builder", "built_at", "sif_sha256"},
    )
    if build["schema"] != "eval-sif-build/v1" or build["method"] != "apptainer-definition":
        raise ValueError("SIF build provenance missing/unsupported")
    sif = build["sif_sha256"]
    if not isinstance(sif, str) or not re.fullmatch("[a-f0-9]{64}", sif):
        raise ValueError("SIF build hash missing/malformed")
    if sif != image["sif_sha256"] or pins.image_digest != "sha256:" + sif:
        raise ValueError("SIF build image origin mismatch")
    root = Path(root).resolve()
    inputs = build["inputs"]
    if not isinstance(inputs, dict) or build["definition"] not in inputs:
        raise ValueError("SIF build record must hash its definition file")
    for name, sha in inputs.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("SIF build input missing from deployment: " + str(name))
        if digest(path) != sha:
            raise ValueError("SIF build input differs from deployment: " + name)
    return "stated on-site apptainer definition build; definition and lock files match the deployment"


def verify_runtime(pins, evidence_path, *, root=ROOT):
    """Check source bytes and immutable host image/transfer evidence.

    Receipts are reviewed deployment evidence, not a security credential. OCI
    inspection and Method-A SIF conversion retain their distinct provenance.
    """
    receipt_path = Path(evidence_path).resolve()
    base = receipt_path.parent
    evidence = json.loads(receipt_path.read_text())
    if evidence.get("schema") != "eval-runtime-evidence/v1":
        raise ValueError("runtime evidence schema mismatch")
    kind = evidence.get("kind")
    if kind == "apptainer":
        _keys(evidence, {"schema", "kind", "tree", "image", "host_verification"})
        tree_hash = verify_deployed_source(root, pins, evidence["tree"], base)
        image = evidence["image"]
        if "build" in image:
            image_origin = _verify_definition_build(image, pins, root, base)
        else:
            image_origin = _verify_docker_archive(image, pins, base)
        host = json.loads(file_ref(evidence["host_verification"], base).read_text())
        _keys(host, {"schema", "sif_path", "sif_sha256", "checked_at"})
        if host["schema"] != "eval-host-image-verification/v1":
            raise ValueError("host image probe schema mismatch")
        checked = datetime.fromisoformat(host["checked_at"].replace("Z", "+00:00"))
        if checked.tzinfo is None:
            raise ValueError("host image probe timestamp must include timezone")
        actual_path = os.environ.get("APPTAINER_CONTAINER")
        if (
            not actual_path
            or actual_path != image["sif_path"]
            or actual_path != host["sif_path"]
        ):
            raise ValueError("actual Apptainer SIF path mismatch/unavailable")
        if host["sif_sha256"] != image["sif_sha256"]:
            raise ValueError("actual host SIF hash mismatch")
        # The SIF need not be mounted inside itself. In that case consume the
        # supplied immutable current-host hash probe and state that boundary.
        if Path(actual_path).is_file():
            if digest(actual_path) != image["sif_sha256"]:
                raise ValueError("actual SIF bytes mismatch")
            image_check = "current accessible SIF bytes plus host probe"
        else:
            image_check = "supplied immutable host SIF hash probe; SIF bytes unavailable inside container"
        return {
            "verified": True,
            "kind": "gitless deployment stamps/inventory and "
            + ("definition-build" if "build" in image else "Method-A")
            + " SIF receipt",
            "tree_sha256": tree_hash,
            "image_check": image_check,
            "image_origin": image_origin,
            "image_digest": pins.image_digest,
            "sif_sha256": image["sif_sha256"],
            "evidence_sha256": digest(receipt_path),
        }
    if kind != "oci":
        raise ValueError("runtime receipt kind must be oci or apptainer")
    _keys(evidence, {"schema", "kind", "image", "container", "source_files"})
    image, container = evidence["image"], evidence["container"]
    if image.get("Digest") != pins.image_digest:
        raise ValueError("runtime image digest mismatch")
    image_id = image.get("Id", "").removeprefix("sha256:")
    if (
        not re.fullmatch("[a-f0-9]{64}", image_id)
        or container.get("Image", "").removeprefix("sha256:") != image_id
    ):
        raise ValueError("actual container image ID mismatch")
    container_id = container.get("Id", "")
    if (
        not re.fullmatch("[a-f0-9]{64}", container_id)
        or os.environ.get("HOSTNAME") != container_id[:12]
    ):
        raise ValueError("runtime container identity unavailable/mismatch")
    for directory, expected in (
        (root, pins.parent_commit),
        (root / "unitree_rl_mjlab", pins.env_commit),
    ):
        actual = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != expected:
            raise ValueError("runtime source commit mismatch")
        if subprocess.check_output(
            ["git", "-C", str(directory), "diff", "--name-only", "HEAD"], text=True
        ).strip():
            raise ValueError("runtime tracked source differs from pinned commit")
    if not isinstance(evidence["source_files"], dict) or not evidence["source_files"]:
        raise ValueError("runtime source inventory required")
    required = {
        str(p.relative_to(root))
        for directory in (
            "eval",
            "trudi",
            "src",
            "unitree_rl_mjlab",
            "scripts",
            "configs",
        )
        for p in (root / directory).rglob("*")
        if p.is_file() and not {"__pycache__", ".git"} & set(p.parts)
    }
    required |= {"scripts/eval_policy.py", "eval/configs/native-facts-v1.json"}
    if not required <= set(evidence["source_files"]):
        raise ValueError("runtime source inventory incomplete")
    for name, sha in evidence["source_files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != sha:
            raise ValueError("runtime source file mismatch: " + name)
    return {
        "verified": True,
        "kind": "host OCI/container inspection plus source hashes",
        "evidence_sha256": digest(receipt_path),
        "container_id": container_id,
    }


class JoinedSink:
    def __init__(self, metrics, writer):
        self.metrics, self.writer = metrics, writer

    def begin(self, *args):
        self.metrics.begin(*args)

    def observe(self, *args):
        self.metrics.observe(*args)

    def finish(self, *args):
        return self.metrics.finish(*args)

    def episode(self, record):
        self.metrics.episode(record)
        self.writer.episode(record)  # runner has already attached finished metrics

    def outcome(self, outcome):
        self.metrics.outcome(outcome)
        self.writer.outcome(outcome)


def run(spec, suite, cells, args):
    if not cells:
        raise ValueError("run requires --cell, --cell-index or --all")
    verification = verify_runtime(spec.runtime, args.runtime_evidence)
    from .adapters import describe_policy, load_actor
    from .resolve import resolve_cell
    from .interfaces import RuntimeOptions, RunOutcome
    from .runner import run_cell
    from .metrics import MetricSink
    from .results import ResultWriter, atomic_write_json
    from .identity import build_trial_identity
    from .publish import naming

    # Admit every selected cell before any rollout; no late invalid sibling starts.
    acceptance = {"accept_stripped": True} if getattr(args, "accept_stripped", False) else {}
    descriptions = {
        p.id: describe_policy(p, **acceptance)
        for p in {c.policy.id: c.policy for c in cells}.values()
    }
    trials = [
        resolve_cell(
            c,
            descriptions[c.policy.id],
            spec.runtime,
            runtime_options=RuntimeOptions(args.device),
        )
        for c in cells
    ]
    outcomes = []
    for trial_index, trial in enumerate(trials):
        directory = Path(args.output) / trial.cell.id
        writer = ResultWriter(
            directory,
            requested=_read(spec.source.path)[1],
            resolved=trial,
            policy=trial.policy,
            metric_ids=trial.cell.condition.metrics,
            requested_count=trial.cell.episodes,
            analysis_seed=args.analysis_seed,
        )
        atomic_write_json(directory / "identity.json", build_trial_identity(trial))
        atomic_write_json(directory / "runtime-verification.json", verification)
        atomic_write_json(
            directory / "naming.json",
            naming(
                trial.cell,
                trial.policy,
                uid=(
                    None
                    if os.environ.get("SLURM_JOB_ID")
                    or os.environ.get("SLURM_ARRAY_JOB_ID")
                    else f"pid{os.getpid()}{trial_index}"
                ),
                campaign=args.campaign,
                purpose=args.purpose,
            ),
        )
        try:
            actor = load_actor(
                trial.cell.policy, trial, args.device,
                **acceptance
            )  # fresh; run_cell owns close
        except Exception as exc:
            writer.outcome(
                RunOutcome(
                    trial.cell.id,
                    "failed",
                    trial.cell.episodes,
                    (),
                    trial.batches,
                    str(exc),
                )
            )
            raise
        outcome = run_cell(
            trial, actor, JoinedSink(MetricSink(trial.cell.condition.metrics), writer)
        )
        outcomes.append(
            {
                "cell_id": outcome.cell_id,
                "state": outcome.state,
                "requested": outcome.requested,
                "actual": len(outcome.records),
                "error": outcome.error,
            }
        )
        if outcome.state != "complete":
            break
    return {"schema": "eval-cli-run/v1", "runs": outcomes}, (
        0 if all(o["state"] == "complete" for o in outcomes) else 1
    )


def compare(directories, rule, output, analysis_seed=0):
    from .identity import compare_trials
    from .results import write_comparison

    if len(directories) != 2:
        raise ValueError("comparison requires exactly two cell attempts")
    inputs = [saved(d) for d in directories]
    if any(s["state"] != "complete" for s, _, _ in inputs):
        raise ValueError("comparison input is not complete")
    metrics = list(inputs[0][1]["metrics"])
    identities = [{**i, "state": s["state"]} for s, _, i in inputs]
    eligibility = compare_trials(rule, identities, metrics)
    from .metrics import REGISTRY, _values, bootstrap_difference
    from .interfaces import EpisodeRecord

    records = [
        [
            EpisodeRecord(**json.loads(line))
            for line in (Path(d) / "episodes.jsonl").read_text().splitlines()
        ]
        for d in directories
    ]
    differences = {}
    for metric in metrics:
        fields = (
            REGISTRY[metric].fields
            if metric == "travel_v1"
            else ("survived_to_horizon", "survival_seconds")
            if metric == "survival_v1"
            else (None,)
        )
        entries = {}
        for field in fields:
            values = [_values(rr, metric, field) for rr in records]
            eligible = eligibility["metrics"][metric]["eligible"]
            if eligible:
                gap = bootstrap_difference(
                    values[0][0], values[1][0], analysis_seed=analysis_seed
                )
            else:
                gap = {
                    "estimate": None,
                    "ci_95": None,
                    "pairing": "unpaired",
                    "analysis_seed": analysis_seed,
                    "valid_counts": [len(v[0]) for v in values],
                    "reason": "metric_comparison_ineligible",
                    "eligibility": eligibility["metrics"][metric],
                }
            gap.update(
                direction="right_minus_left", invalid_reasons=[v[1] for v in values]
            )
            entries[field or "value"] = gap
        differences[metric] = entries if fields != (None,) else entries["value"]
    result = {
        "eligibility": eligibility,
        "differences": differences,
        "direction": "right_minus_left",
        "left_cell_id": identities[0]["cell"]["id"],
        "right_cell_id": identities[1]["cell"]["id"],
        "analysis_seed": analysis_seed,
        "summaries": [x[1] for x in inputs],
        "publication": "disabled for cross-fingerprint comparisons; standards amendment unratified",
    }
    if output:
        files = [
            Path(d) / name
            for d in directories
            for name in (
                "status.json",
                "summary.json",
                "resolved.json",
                "policy.json",
                "requested-spec.yaml",
                "episodes.jsonl",
                "identity.json",
            )
        ]
        write_comparison(output, result, files)
    return result


def publish_saved(directory, project, output):
    status, summary, identity = saved(directory)
    path = Path(directory)
    verification = json.loads((path / "runtime-verification.json").read_text())
    if verification.get("verified") is not True:
        raise ValueError("publication refuses runtime double/unverified evidence")
    trial = saved_trial(json.loads((path / "resolved.json").read_text()))
    from .interfaces import EpisodeRecord
    from .publish import naming, publication_report, publish

    records = [
        EpisodeRecord(**json.loads(line))
        for line in (path / "episodes.jsonl").read_text().splitlines()
    ]
    report = publication_report(
        trial, summary, records
    )  # admission BEFORE logger initialization
    from scaldp.runs.telemetry import RunLogger

    naming_path = path / "naming.json"
    if naming_path.exists():
        saved_naming = json.loads(naming_path.read_text())
        if not isinstance(saved_naming, dict):
            raise ValueError("publication refuses invalid saved naming record")
        fields = naming(
            trial.cell,
            trial.policy,
            uid=saved_naming.get("uid"),
            campaign=saved_naming.get("campaign"),
            site=saved_naming.get("site"),
            purpose=saved_naming.get("purpose"),
        )
        if fields != saved_naming:
            raise ValueError("publication refuses saved naming mismatch")
    else:
        fields = naming(trial.cell, trial.policy)
    namespace = (
        f"stratified/row_{trial.cell.row}"
        if trial.cell.row is not None
        else trial.cell.condition.id
    )
    destination = Path(output)
    if destination.exists():
        raise FileExistsError("publication record already exists")
    logger = RunLogger(
        True,
        project=project,
        run_name=fields["name"],
        group=fields["group"],
        job_type=fields["job_type"],
        tags=fields["tags"],
        config={"trial_identity": identity},
        log_root=destination.parent / "wandb",
    )
    try:
        result = publish(
            report,
            logger,
            namespace=namespace,
            step=trial.cell.policy.provenance["transitions"],
        )
        from .results import atomic_write_json

        atomic_write_json(destination, result)
        return result
    finally:
        logger.finish()


def prepare_latest(index_path, template_path, policy_id, output):
    """Strict offline source index. No remote refresh and no mutable paths in output."""
    index_path, index, _ = _read(index_path)
    _keys(index, {"schema", "runs"})
    if index["schema"] != "eval-source-index/v1" or not isinstance(index["runs"], list):
        raise ValueError("source index schema mismatch")
    candidates = []
    seen = set()
    for r in index["runs"]:
        _keys(
            r,
            {
                "id",
                "site",
                "kind",
                "robot",
                "observation_profile",
                "purpose",
                "started_at",
                "training_task_id",
                "training_seed",
                "source",
                "checkpoints",
            },
        )
        if not isinstance(r["id"], str) or r["id"] in seen:
            raise ValueError("ambiguous source run ID")
        seen.add(r["id"])
        if (
            r["site"],
            r["kind"],
            r["robot"],
            r["observation_profile"],
            r["purpose"],
        ) != ("kisski", "train", "go2", "depth", "training"):
            continue
        started = datetime.fromisoformat(r["started_at"].replace("Z", "+00:00"))
        if started.tzinfo is None:
            raise ValueError("run start must include timezone")
        candidates.append((started, r))
    if not candidates:
        raise ValueError("no matching KISSKI Go2 depth training run")
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        raise ValueError("ambiguous newest run; select a concrete run")
    _, run_info = candidates[0]
    complete = []
    for cp in run_info["checkpoints"]:
        _keys(
            cp,
            {
                "path",
                "sha256",
                "complete",
                "iteration",
                "num_envs",
                "num_steps_per_env",
                "transitions",
                "files",
            },
        )
        if type(cp["complete"]) is not bool:
            raise ValueError("checkpoint completion must be explicit")
        if not cp["complete"]:
            continue
        for key in ("iteration", "num_envs", "num_steps_per_env", "transitions"):
            if type(cp[key]) is not int or cp[key] < (0 if key == "iteration" else 1):
                raise ValueError("invalid checkpoint progress")
        if (
            cp["transitions"]
            != (cp["iteration"] + 1) * cp["num_envs"] * cp["num_steps_per_env"]
        ):
            raise ValueError("PPO checkpoint clock mismatch")
        complete.append(cp)
    if not complete:
        raise ValueError("pending: newest matching run has no complete checkpoint")
    complete.sort(key=lambda cp: cp["transitions"], reverse=True)
    if len(complete) > 1 and complete[0]["transitions"] == complete[1]["transitions"]:
        raise ValueError("ambiguous checkpoint progress")
    cp = complete[0]
    checkpoint = file_ref(
        {"path": cp["path"], "sha256": cp["sha256"]}, index_path.parent
    )
    source = file_ref(run_info["source"], index_path.parent)
    companions = [
        {"path": str(file_ref(ref, index_path.parent)), "sha256": ref["sha256"]}
        for ref in cp["files"]
    ]
    if not companions:
        raise ValueError(
            "source architecture/schema/normalizer companion files required"
        )
    # Verify only approved existing local copies; no copying/download side effects.
    template_path, template, _ = _read(template_path)
    if policy_id not in template.get("policies", {}):
        raise ValueError("selected policy absent from template")
    p = template["policies"][policy_id]
    if p["loader"] != "go2_depth_ppo" or p["observation_profile"] != "depth":
        raise ValueError("latest selector requires depth PPO")
    p["checkpoint"] = {"path": str(checkpoint), "sha256": cp["sha256"]}
    p["provenance"] = {
        "training_seed": run_info["training_seed"],
        "transitions": cp["transitions"],
        "training_task_id": run_info["training_task_id"],
        "source": {"path": str(source), "sha256": run_info["source"]["sha256"]},
    }
    # Anchor all existing references to their original document before relocating.
    template["suite"]["path"] = str(
        (template_path.parent / template["suite"]["path"]).resolve()
    )
    for other in template["policies"].values():
        for ref in (other["checkpoint"], other["provenance"]["source"]):
            ref["path"] = str((template_path.parent / ref["path"]).resolve())
    output = Path(output)
    if (
        output.exists()
        or output.with_suffix(output.suffix + ".selection.json").exists()
    ):
        raise FileExistsError("resolved spec is immutable; choose a new path")
    import yaml

    payload = yaml.safe_dump(template, sort_keys=False)
    # Validate before persistence via temporary file in destination; cleanup on refusal.
    output.parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", dir=output.parent, delete=False
    ) as tmp:
        tmp.write(payload)
        temp_path = Path(tmp.name)
    try:
        load_spec(temp_path)
    finally:
        temp_path.unlink()
    from .results import atomic_write_json, _atomic_bytes

    _atomic_bytes(output, payload.encode())
    selected = {
        "schema": "eval-source-selection/v1",
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "source_index": {"path": str(index_path), "sha256": digest(index_path)},
        "run_id": run_info["id"],
        "started_at": run_info["started_at"],
        "checkpoint": p["checkpoint"],
        "transitions": cp["transitions"],
        "clock_convention": "(iteration+1)*num_envs*num_steps_per_env",
        "files": companions,
        "training_task_id": run_info["training_task_id"],
        "criteria": "kisski/train/go2/depth; excludes smoke/probe; newest run start then complete progress",
        "spec_path": str(output),
        "spec_sha256": digest(output),
    }
    atomic_write_json(output.with_suffix(output.suffix + ".selection.json"), selected)
    return selected


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task", nargs="?", help="KIT positional task; must match every selected cell"
    )
    p.add_argument(
        "--operation",
        choices=(
            "preview",
            "run",
            "export",
            "summary",
            "compare",
            "prepare-latest",
            "publish",
        ),
        default="preview",
    )
    p.add_argument("--spec")
    p.add_argument("--cell", action="append", default=[])
    p.add_argument("--cell-index", action="append", type=int, default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--output")
    p.add_argument("--device", default="cpu")
    p.add_argument("--accept-stripped", action="store_true", help="admit separately pinned inference-only exports")
    p.add_argument("--analysis-seed", type=int, default=0)
    p.add_argument("--runtime-evidence")
    p.add_argument("--dispatch", help="encoded scheduler invocation (implies run)")
    p.add_argument("--campaign", help="campaign slug; defaults to RUN_CAMPAIGN")
    p.add_argument("--purpose", help="run purpose token; defaults to RUN_PURPOSE")
    p.add_argument("--result", action="append", default=[])
    p.add_argument("--rule", default="scan_depth_native_v1")
    p.add_argument("--wandb-project")
    p.add_argument("--source-index")
    p.add_argument("--policy", default="depth")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.dispatch:
            if (
                args.spec
                or args.cell
                or args.cell_index
                or args.all
                or args.output
                or args.runtime_evidence
                or args.operation != "preview"
                or args.accept_stripped
            ):
                raise ValueError("dispatch conflicts with explicit invocation")
            value = decode_dispatch(args.dispatch)
            if digest(value["spec"]) != value["spec_sha256"]:
                raise ValueError("dispatch spec SHA-256 mismatch")
            args.accept_stripped = value["accept_stripped"]
            args.spec, args.cell, args.output = (
                value["spec"],
                [value["cell"]],
                value["output"],
            )
            args.device, args.runtime_evidence, args.operation = (
                value["device"],
                value["runtime_evidence"],
                "run",
            )
        if args.operation == "summary":
            if len(args.result) != 1:
                raise ValueError("summary requires one --result")
            status, summary, identity = saved(args.result[0])
            result = {"status": status, "summary": summary, "identity": identity}
            code = 0
        elif args.operation == "publish":
            if len(args.result) != 1 or not args.wandb_project or not args.output:
                raise ValueError(
                    "explicit publication requires one result, W&B project and new output"
                )
            result = publish_saved(args.result[0], args.wandb_project, args.output)
            code = 0
        elif args.operation == "compare":
            result = compare(args.result, args.rule, args.output, args.analysis_seed)
            code = 0
        elif args.operation == "prepare-latest":
            if not args.source_index or not args.spec or not args.output:
                raise ValueError(
                    "prepare-latest requires source index, spec template and output"
                )
            result = prepare_latest(
                args.source_index, args.spec, args.policy, args.output
            )
            code = 0
        else:
            if not args.spec:
                raise ValueError("--spec required")
            spec, suite, cells = selection(
                args.spec,
                args.cell,
                args.cell_index,
                args.all
                or (args.operation == "preview" and not (args.cell or args.cell_index)),
            )
            task_guard(cells, args.task)
            if args.operation == "preview":
                result = preview(spec, suite, cells)
                code = 0
            elif args.operation == "export":
                if not args.output or not args.runtime_evidence:
                    raise ValueError(
                        "export requires output root and runtime evidence path"
                    )
                print(
                    export_campaign(
                        spec,
                        cells,
                        campaign=args.campaign
                        or os.environ.get("RUN_CAMPAIGN")
                        or "",
                        purpose=args.purpose or os.environ.get("RUN_PURPOSE") or "",
                        spec_path=args.spec,
                        output=args.output,
                        device=args.device,
                        runtime_evidence=args.runtime_evidence,
                        accept_stripped=args.accept_stripped,
                    ),
                    end="",
                )
                return 0
            else:
                if not args.output or not args.runtime_evidence:
                    raise ValueError(
                        "run requires output and verified runtime evidence"
                    )
                result, code = run(spec, suite, cells, args)
        print(json.dumps(result, sort_keys=True, indent=2))
        return code
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"eval-policy: {exc}", file=sys.stderr)
        return 2
