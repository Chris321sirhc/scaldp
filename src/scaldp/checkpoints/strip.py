"""Scope: Exact versioned Go2 depth actor export and source-bound manifest decoding.
Non-goals: No trainer, target environment or transport construction.
Shapes: Actor and normalizer state keys and tensors remain exact.
Dtype/device: CPU export without casts.
RNG: Validation preserves CPU RNG and uses no GPU.
Gradients: No training or parameter updates.
State identity: Artifact bytes and original trained source have separate hashes.
Configuration: Retain the complete saved inference configuration and contracts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import torch

from scaldp.checkpoints.verification import (
    sha256,
    verify_file,
    validate_normalizer_state,
)

FORMAT = "scaldp-depth-inference/v1"
MANIFEST = "scaldp-depth-inference-manifest/v1"
RETAIN = frozenset(
    {
        "format_version",
        "profile",
        "action_bounds",
        "score_architecture",
        "observation_schema",
        "actor_normalizer_schema",
        "actor",
        "actor_normalizer",
        "global_transitions",
        "iteration",
        "support_restarts",
        "resolved_config",
        "metadata",
        "training_mode",
        "objective",
    }
)
DROP = frozenset(
    {
        "reference_actor",
        "critic",
        "auxiliary_predictor",
        "critic_normalizer",
        "actor_optimizer",
        "critic_optimizer",
        "scaler",
        "storage",
        "rng",
        "diagnostic_value_heads",
        "guided_kd",
    }
)


def _plain(value):
    if isinstance(value, dict):
        if not all(type(k) is str for k in value):
            raise ValueError("export metadata requires string keys")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"unsupported export metadata type: {type(value).__name__}")


def metadata(payload):
    return _plain(
        {
            k: v
            for k, v in payload.items()
            if k not in {"actor", "actor_normalizer", "inference_only"}
        }
    )


def validate(payload):
    from scaldp.checkpoints.contracts import validate_base_checkpoint_payload
    from scaldp.checkpoints.contracts import base_score_architecture
    from scaldp.policies.factory import build_actor
    from scaldp.policies.specs import actor_spec_from_checkpoint

    config = payload.get("resolved_config", {})
    if (
        payload.get("format_version") != 5
        or payload.get("profile")
        not in {"canonical_reverse_base", "gaussian_reverse_base"}
        or config.get("task_id")
        not in {"Unitree-Go2-Rough-G1Cmd-Depth", "Unitree-Go2-Stairs-G1Cmd-Depth"}
    ):
        raise ValueError(
            "strip supports only format-5 Go2 depth Gaussian/TruDi checkpoints"
        )
    if (
        type(payload.get("global_transitions")) is not int
        or payload["global_transitions"] < 0
    ):
        raise ValueError("invalid checkpoint transitions")
    profile = validate_base_checkpoint_payload(payload)
    profile.config_validator(config)
    if payload.get("score_architecture") != base_score_architecture(config):
        raise ValueError("checkpoint score architecture mismatch")
    validate_normalizer_state(payload.get("actor_normalizer"), 47)
    # Actor constructors draw during initialization; export must not advance RNG.
    with torch.random.fork_rng(devices=[]):
        actor = build_actor(actor_spec_from_checkpoint(payload))
        actor.load_state_dict(payload["actor"], strict=True)
        if any(not torch.isfinite(v).all() for v in actor.state_dict().values()):
            raise ValueError("nonfinite actor state")
    metadata(payload)


def _publish(path, writer):
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # atomic, refuses replacement including symlinks
    finally:
        os.unlink(temporary)


def export_checkpoint(checkpoint, source_sha256, output):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).absolute()
    manifest = output.with_suffix(output.suffix + ".json")
    if checkpoint == output.resolve() or output.exists() or manifest.exists():
        raise FileExistsError(
            "export requires distinct unused artifact and manifest paths"
        )
    verify_file({"path": checkpoint, "sha256": source_sha256})
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "inference_only" in payload:
        raise ValueError("strip requires an original full Base checkpoint")
    unknown = set(payload) - RETAIN - DROP
    if unknown:
        raise ValueError(f"unclassified checkpoint fields: {sorted(unknown)}")
    if not DROP.intersection(payload):
        raise ValueError("strip requires training state in the original checkpoint")
    retained = {k: v for k, v in payload.items() if k in RETAIN}
    validate(retained)
    retained["inference_only"] = {"format": FORMAT, "resumable": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    _publish(output, lambda stream: torch.save(retained, stream))
    receipt = {
        "schema": MANIFEST,
        "source": {
            "sha256": source_sha256,
            "name": checkpoint.name,
            "bytes": checkpoint.stat().st_size,
        },
        "artifact": {
            "path": output.name,
            "sha256": sha256(output),
            "bytes": output.stat().st_size,
        },
        "metadata": metadata(retained),
        "retained_fields": sorted(retained),
        "dropped_fields": sorted(set(payload) & DROP),
    }
    try:
        _publish(
            manifest,
            lambda stream: stream.write(
                (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode()
            ),
        )
    except BaseException:
        output.unlink()  # only this call's newly linked export
        raise
    return manifest, receipt


def read_export(manifest_ref, expected_source_sha256):
    if not isinstance(expected_source_sha256, str) or not re.fullmatch(
        "[0-9a-f]{64}", expected_source_sha256
    ):
        raise ValueError("required source SHA-256 is missing or malformed")
    verify_file(manifest_ref)
    manifest_path = Path(
        manifest_ref.path if hasattr(manifest_ref, "path") else manifest_ref["path"]
    )
    receipt = json.loads(manifest_path.read_text())
    if (
        receipt.get("schema") != MANIFEST
        or receipt.get("source", {}).get("sha256") != expected_source_sha256
    ):
        raise ValueError("inference export source identity/manifest mismatch")
    artifact = receipt["artifact"]
    path = manifest_path.parent / artifact["path"]
    verify_file({"path": path, "sha256": artifact["sha256"]})  # before safe decode
    if path.stat().st_size != artifact["bytes"]:
        raise ValueError("inference export byte count mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("inference_only") != {"format": FORMAT, "resumable": False}
        or set(payload) - RETAIN - {"inference_only"}
    ):
        raise ValueError("unsupported inference-only export format")
    if (
        sorted(payload) != receipt.get("retained_fields")
        or set(receipt.get("dropped_fields", ())) - DROP
    ):
        raise ValueError("inference export field inventory mismatch")
    if metadata(payload) != receipt["metadata"]:
        raise ValueError("inference export metadata mismatch")
    validate(payload)
    return payload, receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest, receipt = export_checkpoint(
        args.checkpoint, args.source_sha256, args.output
    )
    print(
        json.dumps(
            {"manifest": str(manifest), "manifest_sha256": sha256(manifest), **receipt},
            indent=2,
        )
    )
    return 0


__all__ = [
    "FORMAT",
    "MANIFEST",
    "RETAIN",
    "DROP",
    "metadata",
    "validate",
    "export_checkpoint",
    "read_export",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
