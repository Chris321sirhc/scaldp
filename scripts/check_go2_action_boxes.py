#!/usr/bin/env python3
"""Read-only check of Go2 campaign support and its preserved measurement lineage.

No teacher weights, simulator, selected H1a lambda or writable output is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FAMILIES = ("stairs", "slopes", "rough", "waves")
MAX_BUNDLE_BYTES = 20_000_000
JOINTS = tuple(
    f"{leg}_{joint}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for joint in ("hip", "thigh", "calf")
)


def recipe_inventory() -> tuple[str, ...]:
    return tuple(
        [
            f"configs/trudi/final_go2_depth_mixed_{actor}_{cell}.yaml"
            for actor in ("trudi", "gaussian")
            for cell in ("zero_kd", "kd1", "kd2", "kd3", "am1", "am2", "am3")
        ]
        + [
            f"configs/trudi/h1a_go2_depth_{family}_{actor}_{cell}.yaml"
            for family in FAMILIES
            for actor in ("trudi", "gaussian")
            for cell in ("zero", "kd_selected", "am_selected")
        ]
        + [
            f"configs/trudi/smoke_go2_depth_mixed_{actor}_{mode}.yaml"
            for actor in ("trudi", "gaussian")
            for mode in ("kd", "am")
        ]
    )


def checked_file(root: Path, reference: dict) -> Path:
    name, expected = reference["path"], reference["sha256"]
    path = (root / name).resolve()
    if not path.is_relative_to((root / "configs").resolve()):
        raise ValueError(f"provenance path escapes configs: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"provenance hash mismatch: {name}")
    return path


def check_record(
    root: Path, record: dict, *, archive_payloads: dict[Path, bytes] | None = None
) -> None:
    """Reproduce the complete box from compact, versioned measurement evidence."""
    if record.get("schema_version") != 1 or record.get("robot") != "go2":
        raise ValueError("expected a schema-1 Go2 action-box record")
    bounds = record["action_bounds"]
    if bounds["joints"] != list(JOINTS):
        raise ValueError("box joint order differs from Go2 action coordinates")
    manifest = json.loads(checked_file(root, record["teacher_manifest"]).read_text())
    archive = record["measurement_archive"]
    if len(archive) != 8 or set(record["experts"]) != set(FAMILIES):
        raise ValueError("box needs four experts and eight measurement reports")
    original = record["measurements"]
    pooled, seen = {}, set()
    for name, digest in archive.items():
        if archive_payloads is None:
            raw = checked_file(root, {"path": name, "sha256": digest}).read_bytes()
        else:
            raw = archive_payloads[root / name]
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"archive hash mismatch: {name}")
        measurement = json.loads(raw)
        matches = [
            f
            for f, e in record["experts"].items()
            if e["task_id"] == measurement["task_id_as_trained"]
        ]
        if len(matches) != 1:
            raise ValueError(f"measurement expert identity is ambiguous: {name}")
        family = matches[0]
        expert = record["experts"][family]
        candidates = [
            e
            for e in manifest["specialists"].values()
            if e["task_id_as_trained"] == expert["task_id"]
        ]
        if len(candidates) != 1 or candidates[0]["checkpoint"] != expert["checkpoint"]:
            raise ValueError(f"selected manifest expert differs: {family}")
        if measurement["checkpoint_sha256"] != expert["checkpoint"]["sha256"]:
            raise ValueError(f"measurement teacher hash differs: {family}")
        condition = measurement["condition"]
        if (
            condition not in ("play_headline", "training_bridge")
            or (family, condition) in seen
        ):
            raise ValueError("duplicate or unknown measurement condition")
        seen.add((family, condition))
        if (
            measurement["mode"] != "raw"
            or measurement["clip"] is not None
            or measurement["episodes"] != 100
            or measurement["task_id"] != expert["task_id"]
        ):
            raise ValueError(f"measurement protocol differs: {name}")
        source = measurement["source_report"]
        if original.get(source["path"]) != source["sha256"]:
            raise ValueError(f"original measurement lineage differs: {name}")
        entries = measurement["per_joint"]
        if [x["joint"] for x in entries] != list(JOINTS):
            raise ValueError(f"measurement joint order differs: {name}")
        for entry in entries:
            lo, hi = float(entry["p1"]), float(entry["p99"])
            if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                raise ValueError(f"invalid p1/p99: {name}")
            joint = entry["joint"]
            previous = pooled.get(joint, (lo, hi))
            pooled[joint] = [min(lo, previous[0]), max(hi, previous[1])]
    if pooled != record["demand"]:
        raise ValueError("pooled archived demand differs from box record")
    rule = record["rule"]
    if rule != {
        "margin": 0.2,
        "floor": 1.0,
        "cap": "ctrlrange",
        "pool": "min p1, max p99",
    }:
        raise ValueError("box derivation rule differs from the ratified rule")
    cap = record["ctrlrange"]
    if len(cap["lower"]) != 12 or len(cap["upper"]) != 12:
        raise ValueError("ctrlrange must cover all twelve joints")
    expected_b, expected_c = [], []
    for i, joint in enumerate(JOINTS):
        lo, hi = pooled[joint]
        width = hi - lo
        lo = max(min(lo - rule["margin"] * width, -rule["floor"]), cap["lower"][i])
        hi = min(max(hi + rule["margin"] * width, rule["floor"]), cap["upper"][i])
        expected_b.append((lo + hi) / 2)
        expected_c.append((hi - lo) / 2)
    if bounds["b"] != expected_b or bounds["c"] != expected_c:
        raise ValueError("box does not rederive from the archived measurements")
    if not math.isclose(
        record["log_det"], math.fsum(math.log(c) for c in expected_c), abs_tol=1e-12
    ):
        raise ValueError("box log determinant differs")


def check_campaign(root: Path = ROOT) -> int:
    from scaldp.config import load_config_mapping
    from scaldp.config_action_boxes import resolve_action_box_reference

    root = root.resolve()
    expected = set(recipe_inventory())
    actual = {
        str(p.relative_to(root))
        for pattern in (
            "final_go2_depth_*.yaml",
            "h1a_go2_depth_*.yaml",
            "smoke_go2_depth_mixed_*.yaml",
        )
        for p in (root / "configs/trudi").glob(pattern)
    }
    if actual != expected:
        raise ValueError(
            f"recipe inventory differs: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    selected = None
    routed_manifests = set()
    for name in recipe_inventory():
        config = load_config_mapping(root / name)
        reference = config["diffusion"]["action_bounds"]
        if not isinstance(reference, dict) or set(reference) != {"record", "sha256"}:
            raise ValueError(f"recipe must inherit a pinned box reference: {name}")
        identity = (reference["record"], reference["sha256"])
        if selected is not None and identity != selected:
            raise ValueError(f"recipe box differs from campaign: {name}")
        selected = identity
        for guidance in ("guided_distillation", "action_matching"):
            block = config.get(guidance)
            if isinstance(block, dict) and isinstance(block.get("teacher"), dict):
                manifest = block["teacher"].get("manifest")
                if manifest:
                    routed_manifests.add(manifest)
        if config.get("teacher_manifest"):
            routed_manifests.add(config["teacher_manifest"])
        resolved = resolve_action_box_reference(config, config_root=root / "configs")
        if set(resolved["diffusion"]["action_bounds"]) != {"b", "c", "joints"}:
            raise ValueError(f"box did not materialize: {name}")
    assert selected is not None
    record_path = checked_file(root, {"path": selected[0], "sha256": selected[1]})
    record = json.loads(record_path.read_text())
    if routed_manifests != {record["teacher_manifest"]["path"]}:
        # Draft-only migration: the action support still comes from the immutable
        # standard-scan measurement chain. The forward teachers may now be selected
        # and packaged for the box measurement, but this does not admit a measured
        # forward box or a final campaign gate.
        pending_path = "configs/go2_teachers/fwdscan/artifacts.json"
        if routed_manifests != {pending_path}:
            raise ValueError("recipe teacher manifest differs from box provenance")
        pending = json.loads((root / pending_path).read_text())
        expected_selected = {
            "go2_stairs_g1cmd": (1, "7822394_1", "Unitree-Go2-Stairs-G1Cmd-FwdScan", "ziem341e"),
            "go2_slopes_g1cmd": (2, "7822394_5", "Unitree-Go2-Slopes-G1Cmd-FwdScan", "tb349cor"),
            "go2_rough_g1cmd": (1, "7822394_7", "Unitree-Go2-Rough-G1Cmd-FwdScan", "yqeydrl0"),
            "go2_waves_g1cmd": (0, "7822394_9", "Unitree-Go2-Waves-G1Cmd-FwdScan", "1216iphs"),
        }
        selected_rows = pending.get("specialists", {})
        selected_status = pending.get("status", {}).get("state") == "selected_pending_action_box"
        if selected_status:
            if set(selected_rows) != set(expected_selected):
                raise ValueError("selected forward manifest must contain the four Chris-fixed experts")
            sizes = []
            for key, (seed, job, task, wandb_run) in expected_selected.items():
                row = selected_rows[key]
                checkpoint = row.get("checkpoint", {})
                source_checkpoint = row.get("source_checkpoint", {})
                inference_bundle = row.get("inference_bundle", {})
                training = row.get("training_run", {})
                if (
                    row.get("seed") != seed
                    or row.get("task_id_as_trained") != task
                    or checkpoint.get("path") != f"{key}/model_5086_actor.pt"
                    or training.get("kit_job") != job
                    or training.get("wandb_run") != wandb_run
                    or not training.get("run_name", "").endswith(f"job{job.replace('_', '-')}")
                    or not re.fullmatch(r"[0-9a-f]{64}", checkpoint.get("sha256", ""))
                    or set(checkpoint) != {"path", "sha256"}
                    or not re.fullmatch(r"[0-9a-f]{64}", source_checkpoint.get("source_checkpoint_sha256", ""))
                    or not source_checkpoint.get("source_checkpoint_path", "").endswith("/model_5086.pt")
                    or inference_bundle.get("retained_state") != "actor MLP weights, actor observation normalizer, and distribution.std_param"
                    or type(inference_bundle.get("size_bytes")) is not int
                ):
                    raise ValueError(f"selected forward manifest identity differs: {key}")
                sizes.append(inference_bundle["size_bytes"])
            if (
                pending.get("loading", {}).get("normalizer_epsilon") != 0.01
                or pending.get("bundle", {}).get("file_count") != 4
                or pending.get("bundle", {}).get("total_size_bytes") != sum(sizes)
                or sum(sizes) > MAX_BUNDLE_BYTES
            ):
                raise ValueError("selected forward bundle admission metadata differs")
        elif selected_rows:
            raise ValueError("forward bundle rows require the selected_pending_action_box state")
        if (
            pending.get("schema_version") != 1
            or pending.get("status", {}).get("state") not in ("pending_selection", "selected_pending_action_box")
            or pending.get("contract") != {
                "actor_observation_dim": 388,
                "critic_observation_dim": 415,
                "action_dim": 12,
                "control_frequency_hz": 50,
            }
            or selected[0] != "configs/action-boxes/go2-standard-scan-v1.json"
        ):
            raise ValueError("forward teachers must remain draft-only until their box is measured")
        for name in recipe_inventory():
            config = load_config_mapping(root / name)
            for key in ("guided_distillation", "action_matching"):
                teacher = (config.get(key) or {}).get("teacher")
                if teacher and (
                    config["contract"]["teacher_kind"] != "fwdscan_actor"
                    or config["contract"]["teacher_observation_dim"] != 388
                    or teacher["observation_dim"] != 388
                    or teacher["action_dim"] != 12
                ):
                    raise ValueError(f"forward teacher contract differs: {name}")
    check_record(root, record)
    return len(expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        count = check_campaign(args.root)
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(1, f"Go2 action-box check FAILED: {error}\n")
    print(
        f"Go2 action-box check OK: {count} recipes; four experts; eight archived measurements"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
